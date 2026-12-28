"""AstraF0 0.1.0 for Studio realtime. Classifier confidence stays in Astra's scale."""
import logging
import threading

import numpy as np
import torch

from tools.studio_runtime.cuda_graph import run_cuda_graph

LOG = logging.getLogger("rvc_studio")
HOP = 160
HISTORY = 16000


def analysis_samples(block, lookahead, available):
    # One second of left context, without extending the Studio lookahead or I/O queue.
    return min(available, HISTORY + block + max(0, lookahead))


def commit_astra_pitch(cache, cache_hz, coarse, hz, span):
    """The centered last estimate is context only. The newest complete hop ends at -2."""
    n = min(int(span), coarse.numel() - 1, cache.numel())
    if n > 0:
        cache[-n:] = coarse[-n-1:-1]
        cache_hz[-n:] = hz[-n-1:-1]


class AstraPitch:
    """One graph owner per device. The CPU backend manages a reusable, locked workspace."""
    def __init__(self, device):
        from tools.engine1227.infer.astraf0 import AstraF0

        src = torch.device(device)
        self.device = src if src.type == "cuda" else torch.device("cpu")
        self.model = AstraF0().eval().requires_grad_(False).to(self.device)
        self.cpu_kernel = None
        self._lock = threading.Lock()
        if self.device.type == "cpu":
            try:
                from tools.engine1227.infer.astraf0_cpu import AstraF0CPU
                self.cpu_kernel = AstraF0CPU(self.model)
            except Exception as exc:
                LOG.info("AstraF0 CPU 使用 PyTorch 路径 (%s)", exc)

    @property
    def backend(self):
        if self.cpu_kernel is not None:
            return "Numba CPU"
        return "PyTorch " + str(self.device)

    def _estimate(self, x):
        return self.model(x, sample_rate=16000, threshold=0.06, period_weight=0.)

    @torch.no_grad()
    def predict(self, x, rms=True, *, capture=False):
        audio = x.detach().reshape(-1).to(device=self.device, dtype=torch.float32).contiguous()
        n = audio.numel() // HOP
        with self._lock:
            result = None
            if self.cpu_kernel is not None:
                try:
                    result = self.cpu_kernel(audio)
                except Exception as exc:
                    self.cpu_kernel = None
                    LOG.warning("AstraF0 CPU 优化不可用，改用 PyTorch (%s)", exc)
            if result is None:
                hz, confidence = run_cuda_graph(
                    self, "studio-astraf0", self._estimate, audio, allow_capture=capture,
                )
            energy = None
            if rms and n >= 4:
                energy = (audio[:n * HOP].view(n, HOP).square().mean(1) + 1e-12).sqrt()
            if result is None:
                result = hz.cpu().numpy(), confidence.cpu().numpy()
            hz, confidence = result
            if hz.shape != (n + 1,) or confidence.shape != hz.shape:
                raise ValueError("AstraF0 输出帧数与 10 ms 时钟不符")
            return hz, confidence, energy.cpu().numpy() if energy is not None else None

    def warm(self, samples, *, capture=False):
        t = torch.arange(samples, dtype=torch.float32, device=self.device)
        self.predict(.05 * torch.sin(t * (2. * np.pi * 220. / 16000.)), capture=capture)


class DenoisedVowelGuard:
    """Restore attenuated high, stable /i/ only when GTCRN kept the waveform.

    The aligned dry input is used only to measure level and correlation.
    It is never mixed into the output. Each instance belongs to one stream.
    """
    def __init__(self, delay):
        from tools.sustained_vowel import SustainedVowel
        self.delay = np.zeros(delay, np.float32)
        self.detector = SustainedVowel()
        self.gain = 1.
        self.high = False
        self.applied = 0

    def process(self, dry, clean, high):
        # Line up the dry reference with GTCRN's existing 32 ms FIFO and STFT delay.
        buf = np.concatenate((self.delay, dry))
        ref = buf[:clean.size]
        self.delay[:] = buf[clean.size:]
        self.detector.observe(ref, 16000)
        if self.detector.seconds <= len(ref) / 16000. + 1.e-7:
            self.high = False
        elif high:
            self.high = True
        if not self.high or self.detector.seconds < .18:
            self.gain = 1.
            return clean

        raw = float(np.dot(ref, ref))
        wet = float(np.dot(clean, clean))
        same = float(np.dot(ref, clean))
        if (raw < .01 ** 2 * clean.size or wet < .00025 ** 2 * clean.size
                or same <= 0 or same * same < .75 ** 2 * raw * wet):
            self.gain = 1.
            return clean
        # Aim for half the reference level. Never amplify a deep null.
        ceiling = max(1., .85 / max(1.e-6, float(np.max(np.abs(clean)))))
        target = min(16., .5 * (raw / wet) ** .5, ceiling)
        if target <= 1. and self.gain == 1.:
            return clean
        target = max(1., target)
        # Reduce gain quickly on a rise in input level. Ramp in across 20 ms.
        start = min(self.gain, target * 1.15, ceiling)
        ramp = min(clean.size, 320)
        result = clean * np.float32(target)
        result[:ramp] = clean[:ramp] * np.linspace(start, target, ramp, dtype=np.float32)
        self.gain = target
        self.applied += 1
        return result
