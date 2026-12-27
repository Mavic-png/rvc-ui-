import logging
import os
import threading
import time
from collections import OrderedDict

import torch


logger = logging.getLogger(__name__)

ENV_NAME = "RVC_CUDA_GRAPH"
MAX_CACHE_ENV = "RVC_CUDA_GRAPH_MAX_CACHE"
MAX_CAPTURES_ENV = "RVC_CUDA_GRAPH_MAX_CAPTURES"
DEFAULT_MAX_CACHE = 8
DEFAULT_MAX_CAPTURES = 16
_WARMUP_STEPS = 3
_probe_lock = threading.Lock()
_probe_results = {}
_initial_env = os.environ.get(ENV_NAME)
# 抓图与 empty_cache 不能并发：PyTorch 在抓图期间调用 empty_cache 会
# "captures_underway.empty() INTERNAL ASSERT FAILED"。
_capture_lock = threading.RLock()
# 运行期一旦发现 CUDA 错误就彻底关闭 CUDA Graph，避免继续在坏掉的上下文/图上
# 反复提交 kernel（否则会从“一次故障”变成“整条音频链一直报错”）。
_disabled_reason = None


def _device_type(device):
    if isinstance(device, torch.device):
        return device.type
    return str(device).split(":", 1)[0].lower()


def _cuda_device(device):
    parsed = device if isinstance(device, torch.device) else torch.device(device)
    if parsed.index is None:
        parsed = torch.device("cuda", torch.cuda.current_device())
    return parsed


def _clone_output(value):
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(_clone_output(item) for item in value)
    if isinstance(value, list):
        return [_clone_output(item) for item in value]
    if isinstance(value, dict):
        return {key: _clone_output(item) for key, item in value.items()}
    return value


def _error_text(exc):
    return "%s: %s" % (type(exc).__name__, exc)


def _looks_like_cuda_error(exc):
    text = _error_text(exc).lower()
    return any(
        key in text
        for key in (
            "cuda",
            "cudnn",
            "cublas",
            "curand",
            "nvml",
            "device-side",
            "illegal memory",
            "out of memory",
            "graph capture",
            "offset increment",
            "capturing",
        )
    )


def disable_cuda_graphs(reason):
    """运行期永久关闭 CUDA Graph（后续调用全部走 eager）。"""
    global _disabled_reason
    with _probe_lock:
        if _disabled_reason is not None:
            return
        _disabled_reason = str(reason)
        os.environ[ENV_NAME] = "0"
    logger.warning("CUDA Graph disabled at runtime: %s", _disabled_reason)


def cuda_graph_disabled():
    return _disabled_reason is not None


def cuda_graph_disabled_reason():
    return _disabled_reason


def empty_cuda_cache_safely(device=None):
    """空缓存，但避开正在进行的 CUDA Graph 抓图（否则 PyTorch 会 assert）。"""
    with _capture_lock:
        try:
            if not torch.cuda.is_available():
                return True
            if device is not None and _device_type(device) == "cuda":
                with torch.cuda.device(_cuda_device(device)):
                    torch.cuda.empty_cache()
            else:
                torch.cuda.empty_cache()
            return True
        except Exception as exc:
            logger.warning("torch.cuda.empty_cache failed: %s", _error_text(exc))
            return False


def _safe_synchronize(device):
    try:
        torch.cuda.synchronize(device)
        return True
    except Exception:
        logger.warning("torch.cuda.synchronize failed while cleaning up graphs")
        return False


def detect_cuda_graph_support(device):
    if _device_type(device) != "cuda" or not torch.cuda.is_available():
        return False
    if not hasattr(torch.cuda, "CUDAGraph") or not hasattr(torch.cuda, "graph"):
        return False
    cuda_device = _cuda_device(device)
    try:
        with torch.cuda.device(cuda_device):
            current = torch.cuda.current_stream(cuda_device)
            warmup = torch.cuda.Stream(device=cuda_device)
            warmup.wait_stream(current)
            with torch.cuda.stream(warmup):
                probe = torch.arange(32, device=cuda_device, dtype=torch.float32)
                for _ in range(3):
                    expected = probe.square().add_(1)
            current.wait_stream(warmup)
            torch.cuda.synchronize(cuda_device)
            graph = torch.cuda.CUDAGraph()
            cap_stream = torch.cuda.Stream(device=cuda_device)
            with _capture_lock:
                with torch.cuda.graph(graph, stream=cap_stream):
                    captured = probe.square() + 1
            probe.copy_(torch.arange(32, device=cuda_device, dtype=torch.float32))
            graph.replay()
            torch.cuda.synchronize(cuda_device)
            valid = torch.equal(
                captured.cpu(), torch.arange(32, dtype=torch.float32).square() + 1
            )
            del captured, expected, graph, probe
            return bool(valid)
    except Exception:
        logger.exception("CUDA Graph support probe failed on %s", cuda_device)
        return False


_user_pref_enabled = True


def set_cuda_graph_preference(enabled, device=None):
    """由界面开关动态控制是否启用 CUDA Graph（安全模式 RVC_CUDA_GRAPH=0 或运行期 CUDA 故障后强制保持关闭）。"""
    global _user_pref_enabled
    with _probe_lock:
        _user_pref_enabled = bool(enabled)
        if (not _user_pref_enabled) or _initial_env == "0" or _disabled_reason is not None:
            os.environ[ENV_NAME] = "0"
            return False
    if device is not None:
        return configure_cuda_graph(device)
    return True


def configure_cuda_graph(device):
    with _probe_lock:
        if (not _user_pref_enabled) or _initial_env == "0" or _disabled_reason is not None:
            os.environ[ENV_NAME] = "0"
            return False
        if _device_type(device) != "cuda" or not torch.cuda.is_available():
            os.environ[ENV_NAME] = "0"
            return False
        if _initial_env == "1":
            os.environ[ENV_NAME] = "1"
            return True
        key = str(_cuda_device(device))
        if key not in _probe_results:
            _probe_results[key] = detect_cuda_graph_support(device)
        ok = bool(_probe_results[key])
        os.environ[ENV_NAME] = "1" if ok else "0"
        return ok


def cuda_graph_enabled(device):
    return (
        _disabled_reason is None
        and os.environ.get(ENV_NAME) == "1"
        and _device_type(device) == "cuda"
        and torch.cuda.is_available()
    )


def _tensor_signature(tensor):
    return (
        tuple(tensor.shape),
        tuple(tensor.stride()),
        str(tensor.dtype),
        str(tensor.device),
        bool(tensor.requires_grad),
    )


class _DestroyedGraphError(RuntimeError):
    """内部异常：CUDA Graph 在 replay 前已被并发淘汰或清理。"""


_cache_attr_lock = threading.RLock()


class _SharedPoolState:
    __slots__ = ("pool", "lock", "done_event", "last_stream_id")

    def __init__(self, pool, device):
        self.pool = pool
        self.lock = threading.RLock()
        with torch.cuda.device(device):
            self.done_event = torch.cuda.Event(blocking=False)
        self.last_stream_id = None


_capture_streams = {}


def _capture_stream(device):
    """在全局抓图锁内按设备复用非默认流，避免每次切换都新建流和 BLAS 工作区。"""
    stream = _capture_streams.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _capture_streams[device] = stream
    return stream


class _CapturedCall:
    def __init__(self, function, inputs, namespace="", pool_state=None, prewarmed=False):
        started = time.perf_counter()
        self.lock = threading.RLock()
        self._pool_state = pool_state
        self._destroyed = False
        self.namespace = namespace
        self.inputs = tuple(torch.empty_like(value) for value in inputs)
        for static, value in zip(self.inputs, inputs):
            static.copy_(value)
        device = self.inputs[0].device
        with torch.cuda.device(device):
            p_lock = pool_state.lock if pool_state is not None else None
            if p_lock is not None:
                p_lock.acquire()
            try:
                with _capture_lock:
                    current = torch.cuda.current_stream(device)
                    cap_stream = _capture_stream(device)
                    cap_stream.wait_stream(current)
                    with torch.cuda.stream(cap_stream), torch.no_grad():
                        if not prewarmed:
                            for _ in range(_WARMUP_STEPS):
                                function(*self.inputs)
                        # torch.cuda.graph 的入口会强制全堆 GC 和清空显存缓存，
                        # 阻塞音频回调。此处只同步设备，保留默认 global 安全检查。
                        torch.cuda.synchronize(device)
                        self.graph = torch.cuda.CUDAGraph()
                        self.graph.capture_begin(pool=pool_state.pool if pool_state is not None else None)
                        try:
                            self.output = function(*self.inputs)
                        finally:
                            self.graph.capture_end()
            finally:
                if p_lock is not None:
                    p_lock.release()
            self.done_event = torch.cuda.Event(blocking=False) if pool_state is None else None
        self.capture_ms = (time.perf_counter() - started) * 1000.0
        self._last_stream_id = None

    def replay(self, inputs):
        ps = self._pool_state
        if ps is not None:
            ps.lock.acquire()
        try:
            with self.lock:
                if self._destroyed or self.graph is None or not self.inputs:
                    raise _DestroyedGraphError("CUDA graph already destroyed")
                device = self.inputs[0].device
                with torch.cuda.device(device):
                    stream = torch.cuda.current_stream(device)
                    sid = getattr(stream, "cuda_stream", id(stream))
                    if ps is not None:
                        if ps.last_stream_id is not None and ps.last_stream_id != sid:
                            stream.wait_event(ps.done_event)
                    elif self._last_stream_id is not None and self._last_stream_id != sid:
                        stream.wait_event(self.done_event)
                    for static, value in zip(self.inputs, inputs):
                        static.copy_(value, non_blocking=True)
                    self.graph.replay()
                    output = _clone_output(self.output)
                    if ps is not None:
                        ps.done_event.record(stream)
                        ps.last_stream_id = sid
                    else:
                        self.done_event.record(stream)
                        self._last_stream_id = sid
                    return output
        finally:
            if ps is not None:
                ps.lock.release()

    def destroy(self):
        """销毁前按锁序（pool_lock -> entry.lock -> _capture_lock）同步，杜绝共享显存池并发访问。"""
        ps = self._pool_state
        if ps is not None:
            ps.lock.acquire()
        try:
            with self.lock:
                if self._destroyed:
                    return
                self._destroyed = True
                device = None
                if self.inputs:
                    device = self.inputs[0].device
                if device is not None:
                    with _capture_lock:
                        _safe_synchronize(device)
                self.done_event = None
                self._last_stream_id = None
                self.output = None
                self.inputs = ()
                self.graph = None
        finally:
            if ps is not None:
                ps.lock.release()


def _warmup_step(function, inputs):
    """预热一步。结果供下游重采样使用，归还前复制到调用者所在的流。"""
    device = inputs[0].device
    with _capture_lock, torch.cuda.device(device), torch.no_grad():
        current = torch.cuda.current_stream(device)
        side = _capture_stream(device)
        side.wait_stream(current)
        try:
            with torch.cuda.stream(side):
                output = function(*inputs)
        finally:
            current.wait_stream(side)
        try:
            return _clone_output(output)
        finally:
            # 复制完成前不能让侧流的分配器重用 output 的存储。
            side.wait_stream(current)


class _GraphCache:
    def __init__(self, staged=False):
        self._staged = staged
        self._warm_signature = None
        self._warm_count = 0
        self.entries = OrderedDict()
        self.failures = set()
        self.lock = threading.RLock()
        self._pool_lock = threading.RLock()
        self._pools = {}
        self.capture_count = 0
        self.replay_count = 0
        self.fallback_count = 0
        self.eviction_count = 0
        self.capture_ms = 0.0
        self._pending_sig = None
        self._pending_hits = 0
        self._last_capture_t = 0.0

    def _get_pool_state(self, device):
        if not hasattr(torch.cuda, "graph_pool_handle"):
            return None
        dev = _cuda_device(device)
        key = str(dev)
        with self.lock:
            ps = self._pools.get(key)
            if ps is None:
                try:
                    with torch.cuda.device(dev):
                        pool = torch.cuda.graph_pool_handle()
                    ps = _SharedPoolState(pool, dev)
                    self._pools[key] = ps
                except Exception:
                    return None
            return ps

    @property
    def max_entries(self):
        try:
            return max(1, int(os.environ.get(MAX_CACHE_ENV, DEFAULT_MAX_CACHE)))
        except ValueError:
            return DEFAULT_MAX_CACHE

    @property
    def max_captures(self):
        try:
            return max(1, int(os.environ.get(MAX_CAPTURES_ENV, DEFAULT_MAX_CAPTURES)))
        except ValueError:
            return DEFAULT_MAX_CAPTURES

    def _fallback(self, function, inputs):
        with self.lock:
            self.fallback_count += 1
        return function(*inputs)

    def _trim(self):
        limit = self.max_entries
        while len(self.entries) >= limit:
            _signature, entry = self.entries.popitem(last=False)
            entry.destroy()
            self.eviction_count += 1

    def run(self, key, function, inputs, *, allow_capture=True):
        signature = key + tuple(_tensor_signature(value) for value in inputs)
        entry = None
        prewarmed = False
        with self.lock:
            if signature in self.failures:
                self.fallback_count += 1
                return function(*inputs)
            entry = self.entries.get(signature)
            if entry is not None:
                self.entries.move_to_end(signature)
            elif not allow_capture:
                self.fallback_count += 1
            elif self._staged:
                # 仅新热切的模型使用。输入形状或解码参数变化时从头计数。
                if signature != self._warm_signature:
                    self._warm_signature = signature
                    self._warm_count = 0
                if self._warm_count < _WARMUP_STEPS:
                    output = _warmup_step(function, inputs)
                    self._warm_count += 1
                    return output
                self._staged = False
                self._warm_signature = None
                prewarmed = True
            elif self.capture_count >= self.max_captures:
                # 超过常规抓图上限（如连续拖动声线滑杆）时默认走 eager；
                # 但若同一参数稳定命中 >= 4 次且距上次抓图 >= 2s（未超硬上限 3×），允许为稳定形态补抓一张图。
                hard_cap = self.max_captures * 3
                now = time.perf_counter()
                if signature == self._pending_sig:
                    self._pending_hits += 1
                else:
                    self._pending_sig = signature
                    self._pending_hits = 1
                if not (
                    self.capture_count < hard_cap
                    and self._pending_hits >= 4
                    and (now - self._last_capture_t) >= 2.0
                ):
                    self.fallback_count += 1
                    return function(*inputs)
        if entry is None:
            if not allow_capture:
                return function(*inputs)
            try:
                ps = self._get_pool_state(inputs[0].device)
                entry = _CapturedCall(function, inputs, str(key), pool_state=ps, prewarmed=prewarmed)
            except Exception as exc:
                with self.lock:
                    self.failures.add(signature)
                    self.fallback_count += 1
                logger.exception("CUDA Graph capture failed for %s; using eager", key)
                if _looks_like_cuda_error(exc):
                    disable_cuda_graphs("capture failed (%s)" % _error_text(exc))
                return function(*inputs)
            duplicate_entry = None
            with self.lock:
                existing = self.entries.get(signature)
                if existing is not None:
                    duplicate_entry = entry
                    entry = existing
                    self.entries.move_to_end(signature)
                else:
                    self._trim()
                    self.entries[signature] = entry
                    self.capture_count += 1
                    self.capture_ms += entry.capture_ms
                    self._last_capture_t = time.perf_counter()
                    self._pending_sig = None
                    self._pending_hits = 0
            if duplicate_entry is not None:
                duplicate_entry.destroy()
        try:
            output = entry.replay(inputs)
        except _DestroyedGraphError:
            with self.lock:
                self.fallback_count += 1
            return function(*inputs)
        except Exception as exc:
            with self.lock:
                self.failures.add(signature)
                self.fallback_count += 1
            logger.exception("CUDA Graph replay failed for %s; using eager", key)
            if _looks_like_cuda_error(exc):
                disable_cuda_graphs("replay failed (%s)" % _error_text(exc))
            return function(*inputs)
        with self.lock:
            self.replay_count += 1
        return output


def stage_cuda_graph_warmup(*owners):
    """只为尚无缓存的对象分摊首次预热，已有图和普通开流路径不变。"""
    with _cache_attr_lock:
        for owner in owners:
            if owner is not None and getattr(owner, "_rvc_cuda_graph_cache", None) is None:
                owner._rvc_cuda_graph_cache = _GraphCache(staged=True)
    return _WARMUP_STEPS + 1


def cuda_graph_warmup_room(owner, count, device):
    """可选预热不能挤掉已有的常用图，也不占用热切换模型的分步预热。"""
    cache = getattr(owner, "_rvc_cuda_graph_cache", None)
    if cache is None or _disabled_reason is not None:
        return False
    with cache.lock:
        if (cache._staged or cache.failures or len(cache.entries) + count > cache.max_entries
                or cache.capture_count + count > cache.max_captures):
            return False
    # 仅在开流前查询一次。空闲显存不足 256 MiB 或旧运行库无法查询时保留普通解码。
    try:
        return torch.cuda.mem_get_info(device)[0] >= 256 * 1024**2
    except (AttributeError, RuntimeError, TypeError):
        return False


def run_cuda_graph(owner, namespace, function, *inputs, allow_capture=True):
    """allow_capture=False 时仅回放已有图，未命中直接计算，不在音频线程抓图。"""
    if (
        not inputs
        or _disabled_reason is not None
        or not cuda_graph_enabled(inputs[0].device)
    ):
        return function(*inputs)
    with _cache_attr_lock:
        cache = getattr(owner, "_rvc_cuda_graph_cache", None)
        if cache is None and allow_capture:
            cache = _GraphCache()
            setattr(owner, "_rvc_cuda_graph_cache", cache)
    if cache is None:
        return function(*inputs)
    return cache.run((str(namespace),), function, tuple(inputs), allow_capture=allow_capture)


def clear_cuda_graph_cache(owner):
    if owner is None:
        return
    with _cache_attr_lock:
        cache = getattr(owner, "_rvc_cuda_graph_cache", None)
        if cache is not None:
            try:
                delattr(owner, "_rvc_cuda_graph_cache")
            except AttributeError:
                pass
    if cache is not None:
        with cache.lock:
            for entry in cache.entries.values():
                entry.destroy()
            cache.entries.clear()
            cache.failures.clear()


def get_cuda_graph_stats(owner):
    cache = getattr(owner, "_rvc_cuda_graph_cache", None)
    base = {
        "disabled": _disabled_reason is not None,
        "disabled_reason": _disabled_reason or "",
    }
    if cache is None:
        base.update(
            {
                "entries": 0,
                "failures": 0,
                "captures": 0,
                "replays": 0,
                "fallbacks": 0,
                "evictions": 0,
                "capture_ms": 0.0,
            }
        )
        return base
    with cache.lock:
        base.update(
            {
                "entries": len(cache.entries),
                "failures": len(cache.failures),
                "captures": cache.capture_count,
                "replays": cache.replay_count,
                "fallbacks": cache.fallback_count,
                "evictions": cache.eviction_count,
                "capture_ms": cache.capture_ms,
            }
        )
    return base
