"""RVC 1227 processing from the pinned realtime_gui.py. No GUI or physical audio device here."""
import sys
from types import SimpleNamespace

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from torchaudio import transforms as tat

from tools.studio_runtime.cuda_graph import run_cuda_graph, cuda_graph_enabled
from tools.sustained_vowel import SustainedVowel
from .torchgate import TorchGate


class Stream1227:
    def __init__(self, rvc, cfg):
        self.rvc = rvc
        self.config = rvc.config
        self.function = "vc"
        self.gui_config = SimpleNamespace(
            samplerate=int(cfg.samplerate), channels=1,
            block_time=cfg.block_time, crossfade_time=max(.01, cfg.crossfade_time),
            extra_time=max(.06, cfg.extra_time), threhold=cfg.threhold,
            rms_mix_rate=cfg.rms_mix_rate,
        )
        self.offset = 0
        self.zc = self.gui_config.samplerate // 100
        self._gate_ramp = np.linspace(0., 1., self.zc // 2, dtype=np.float32)
        self.reset_voice_state()
        self.block_frame = (
            int(
                np.round(
                    self.gui_config.block_time
                    * self.gui_config.samplerate
                    / self.zc
                )
            )
            * self.zc
        )
        self.block_frame_16k = 160 * self.block_frame // self.zc
        self.crossfade_frame = (
            int(
                np.round(
                    self.gui_config.crossfade_time
                    * self.gui_config.samplerate
                    / self.zc
                )
            )
            * self.zc
        )
        self.sola_buffer_frame = min(self.crossfade_frame, 4 * self.zc)
        self.sola_search_frame = self.zc
        self.extra_frame = (
            int(
                np.round(
                    self.gui_config.extra_time
                    * self.gui_config.samplerate
                    / self.zc
                )
            )
            * self.zc
        )
        self.input_wav = torch.zeros(
            self.extra_frame
            + self.crossfade_frame
            + self.sola_search_frame
            + self.block_frame,
            device=self.config.device,
            dtype=torch.float32,
        )
        self.input_wav_denoise = self.input_wav.clone()
        self.input_wav_res = torch.zeros(
            160 * self.input_wav.shape[0] // self.zc,
            device=self.config.device,
            dtype=torch.float32,
        )
        self.rms_buffer = np.zeros(4 * self.zc, dtype="float32")
        self.sola_buffer = torch.zeros(
            self.sola_buffer_frame, device=self.config.device, dtype=torch.float32
        )
        self.sola_den_kernel = torch.ones(
            1,
            1,
            self.sola_buffer_frame,
            device=self.config.device,
            dtype=torch.float32,
        )
        self.nr_buffer = self.sola_buffer.clone()
        self.output_buffer = self.input_wav.clone()
        self.skip_head = self.extra_frame // self.zc
        self.return_length = (
            self.block_frame + self.sola_buffer_frame + self.sola_search_frame
        ) // self.zc
        self.fade_in_window = (
            torch.sin(
                0.5
                * np.pi
                * torch.linspace(
                    0.0,
                    1.0,
                    steps=self.sola_buffer_frame,
                    device=self.config.device,
                    dtype=torch.float32,
                )
            )
            ** 2
        )
        self.fade_out_window = 1 - self.fade_in_window
        self.resampler = tat.Resample(
            orig_freq=self.gui_config.samplerate,
            new_freq=16000,
            dtype=torch.float32,
        ).to(self.config.device)
        if self.rvc.tgt_sr != self.gui_config.samplerate:
            self.resampler2 = tat.Resample(
                orig_freq=self.rvc.tgt_sr,
                new_freq=self.gui_config.samplerate,
                dtype=torch.float32,
            ).to(self.config.device)
        else:
            self.resampler2 = None
        # Bundled torch.istft is not CUDA Graph-capturable, so TorchGate
        # stays eager while resampling and RVC inference still use graphs.
        self.tg = TorchGate(
            sr=self.gui_config.samplerate, n_fft=4 * self.zc, prop_decrease=0.9
        ).to(self.config.device)

    def reset_voice_state(self):
        self._vowel = SustainedVowel()
        self.rvc._protect_high = False
        self._gate_age = 12
        self._gate_gain = 0.

    def _gate(self, audio, levels):
        # RMS windows overlap by two hops between callbacks. Advance state only
        # through the committed hops and recompute the shared suffix next time.
        age, gain = self._gate_age, self._gate_gain
        hop = self.zc
        threshold = self.gui_config.threhold
        for i, db in enumerate(levels):
            if i * hop == self.block_frame:
                self._gate_age, self._gate_gain = age, gain
            age = 0 if db >= threshold else min(12, age + 1)
            # Keep quiet consonants after speech, never open on a quiet floor.
            target = min(1., (12 - age) / 3., max(0., (float(db) - threshold + 14.) / 4.))
            part = audio[i * hop:(i + 1) * hop]
            n = min(len(part), len(self._gate_ramp))
            if target != gain:
                part[:n] *= gain + (target - gain) * self._gate_ramp[:n]
                part[n:] *= target
            elif target != 1.:
                part *= target
            gain = target

    def prewarm_inference(self):
        use_graph = cuda_graph_enabled(self.config.device)
        # Warm CPU pitch JIT before the audio callback, also on DirectML.
        if not use_graph and self.input_wav.device.type not in ("privateuseone", "cpu"):
            return
        mode = self.function
        try:
            # Input monitoring can switch to VC without restarting the stream.
            self.function = "vc"
            # Warm the actual block path before opening the stream, including
            # both gate sizes for live noise reduction changes and SOLA.
            phase = np.arange(self.block_frame, dtype=np.float32)
            tone = 0.05 * np.sin(2 * np.pi * 220.0 * phase / self.gui_config.samplerate)
            probe = np.repeat(tone[:, None], self.gui_config.channels, axis=1)
            output = np.empty_like(probe)
            self.process_block(probe, output, True, True)
            if self.rvc.if_f0 and self.rvc.formant_shift == 0:
                # Prepare the second fixed decoder shape before opening audio.
                self.process_block(probe, output, False, False, warm_high=True)
            if self.input_wav.device.type == "privateuseone":
                # Let DirectML finish its first ungated blocks before streaming.
                for _ in range(2):
                    self.process_block(probe, output, False, False)
            if use_graph:
                torch.cuda.synchronize(self.config.device)
        finally:
            self.function = mode
            self.reset_voice_state()
            self.rms_buffer.fill(0)
            self.input_wav.zero_()
            self.input_wav_denoise.zero_()
            self.input_wav_res.zero_()
            self.output_buffer.zero_()
            self.sola_buffer.zero_()
            self.nr_buffer.zero_()
            self.rvc.cache_pitch.zero_()
            self.rvc.cache_pitchf.zero_()

    def process_block(self, indata, outdata, input_nr, output_nr, *, warm_high=False):
        indata = librosa.to_mono(indata.T)
        sustained_i = False
        if (self.function == "vc" and self.rvc.if_f0 and self.rvc.formant_shift == 0
                and self.gui_config.samplerate >= 16000):
            self._vowel.observe(indata, self.gui_config.samplerate)
            sustained_i = self._vowel.seconds >= max(.06, self.block_frame / self.gui_config.samplerate - 1e-6)
        if self.gui_config.threhold > -60:
            indata = np.append(self.rms_buffer, indata)
            rms = librosa.feature.rms(
                y=indata, frame_length=4 * self.zc, hop_length=self.zc
            )[:, 2:]
            self.rms_buffer[:] = indata[-4 * self.zc :]
            indata = indata[2 * self.zc - self.zc // 2 :]
            self._gate(indata, librosa.amplitude_to_db(rms, ref=1.0)[0])
            indata = indata[self.zc // 2 :]
        else:
            self._gate_age, self._gate_gain = 12, 0.
        self.input_wav[: -self.block_frame] = self.input_wav[
            self.block_frame :
        ].clone()
        self.input_wav[-indata.shape[0] :] = torch.from_numpy(indata).to(
            self.config.device
        )
        self.input_wav_res[: -self.block_frame_16k] = self.input_wav_res[
            self.block_frame_16k :
        ].clone()
        # input noise reduction and resampling
        if input_nr:
            self.input_wav_denoise[: -self.block_frame] = self.input_wav_denoise[
                self.block_frame :
            ].clone()
            input_wav = self.input_wav[-self.sola_buffer_frame - self.block_frame :]
            input_wav = self.tg(
                input_wav.unsqueeze(0), self.input_wav.unsqueeze(0)
            ).squeeze(0)
            input_wav[: self.sola_buffer_frame] *= self.fade_in_window
            input_wav[: self.sola_buffer_frame] += (
                self.nr_buffer * self.fade_out_window
            )
            self.input_wav_denoise[-self.block_frame :] = input_wav[
                : self.block_frame
            ]
            self.nr_buffer[:] = input_wav[self.block_frame :]
            resample_input = self.input_wav_denoise[
                -self.block_frame - 2 * self.zc :
            ]
            self.input_wav_res[-self.block_frame_16k - 160 :] = run_cuda_graph(
                self.resampler,
                "realtime-input-resample",
                lambda audio: self.resampler(audio),
                resample_input,
            )[160:]
        else:
            resample_input = self.input_wav[-indata.shape[0] - 2 * self.zc :]
            self.input_wav_res[-160 * (indata.shape[0] // self.zc + 1) :] = run_cuda_graph(
                self.resampler,
                "realtime-input-resample",
                lambda audio: self.resampler(audio),
                resample_input,
            )[160:]
        # infer
        if self.function == "vc":
            infer_wav = self.rvc.infer(
                self.input_wav_res,
                self.block_frame_16k,
                self.skip_head,
                self.return_length,
                sustained_i=sustained_i,
                warm_high=warm_high,
            )
            if self.resampler2 is not None:
                infer_wav = run_cuda_graph(
                    self.resampler2,
                    "realtime-output-resample",
                    lambda audio: self.resampler2(audio),
                    infer_wav,
                )
        elif input_nr:
            infer_wav = self.input_wav_denoise[self.extra_frame :].clone()
        else:
            infer_wav = self.input_wav[self.extra_frame :].clone()
        # output noise reduction
        if output_nr and self.function == "vc":
            self.output_buffer[: -self.block_frame] = self.output_buffer[
                self.block_frame :
            ].clone()
            self.output_buffer[-self.block_frame :] = infer_wav[-self.block_frame :]
            infer_wav = self.tg(
                infer_wav.unsqueeze(0), self.output_buffer.unsqueeze(0)
            ).squeeze(0)
        # volume envelop mixing
        if self.gui_config.rms_mix_rate < 1 and self.function == "vc":
            if input_nr:
                input_wav = self.input_wav_denoise[self.extra_frame :]
            else:
                input_wav = self.input_wav[self.extra_frame :]
            rms1 = librosa.feature.rms(
                y=input_wav[: infer_wav.shape[0]].cpu().numpy(),
                frame_length=4 * self.zc,
                hop_length=self.zc,
            )
            rms1 = torch.from_numpy(rms1).to(self.config.device)
            rms1 = F.interpolate(
                rms1.unsqueeze(0),
                size=infer_wav.shape[0] + 1,
                mode="linear",
                align_corners=True,
            )[0, 0, :-1]
            rms2 = librosa.feature.rms(
                y=infer_wav[:].cpu().numpy(),
                frame_length=4 * self.zc,
                hop_length=self.zc,
            )
            rms2 = torch.from_numpy(rms2).to(self.config.device)
            rms2 = F.interpolate(
                rms2.unsqueeze(0),
                size=infer_wav.shape[0] + 1,
                mode="linear",
                align_corners=True,
            )[0, 0, :-1]
            rms2 = torch.max(rms2, torch.zeros_like(rms2) + 1e-3)
            infer_wav *= torch.pow(
                rms1 / rms2, 1.0 - self.gui_config.rms_mix_rate
            )
        # SOLA algorithm from https://github.com/yxlllc/DDSP-SVC
        conv_input = infer_wav[
            None, None, : self.sola_buffer_frame + self.sola_search_frame
        ]
        cor_nom = F.conv1d(conv_input, self.sola_buffer[None, None, :])
        cor_den = torch.sqrt(
            F.conv1d(
                conv_input**2,
                self.sola_den_kernel,
            )
            + 1e-8
        )
        if sys.platform == "darwin":
            _, sola_offset = torch.max(cor_nom[0, 0] / cor_den[0, 0])
            sola_offset = sola_offset.item()
        else:
            sola_offset = torch.argmax(cor_nom[0, 0] / cor_den[0, 0])
        self.offset = int(sola_offset)
        infer_wav = infer_wav[sola_offset:]
        infer_wav[: self.sola_buffer_frame] *= self.fade_in_window
        infer_wav[: self.sola_buffer_frame] += (
            self.sola_buffer * self.fade_out_window
        )
        self.sola_buffer[:] = infer_wav[
            self.block_frame : self.block_frame + self.sola_buffer_frame
        ]
        outdata[:] = (
            infer_wav[: self.block_frame]
            .repeat(self.gui_config.channels, 1)
            .t()
            .cpu()
            .numpy()
        )
