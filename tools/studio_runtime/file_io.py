import os
import time
import uuid


def read_text(path, errors="strict", newline=None):
    with open(path, "rb") as file:
        raw = file.read()
    last_error = None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = raw.decode(encoding, errors="strict")
            if newline is None:
                text = text.replace("\r\n", "\n").replace("\r", "\n")
            return text
        except UnicodeDecodeError as error:
            last_error = error
    if errors != "strict":
        text = raw.decode("utf-8-sig", errors=errors)
        if newline is None:
            text = text.replace("\r\n", "\n").replace("\r", "\n")
        return text
    raise last_error


def write_bytes_atomic(path, data, retries=(0.0, 0.08, 0.2, 0.4)):
    """同目录唯一临时文件 + flush + fsync + 带重试 os.replace 原子落盘，异常自动清理临时文件。"""
    dst = os.path.abspath(path)
    parent = os.path.dirname(dst)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = "%s.%s.%s.tmp" % (dst, os.getpid(), uuid.uuid4().hex[:8])
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        last_err = None
        for delay in retries:
            if delay > 0:
                time.sleep(delay)
            try:
                os.replace(tmp, dst)
                return dst
            except OSError as exc:
                last_err = exc
        raise last_err
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


def write_text_atomic(path, text, encoding="utf-8"):
    return write_bytes_atomic(path, str(text).encode(encoding))
