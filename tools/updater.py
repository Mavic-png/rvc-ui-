# -*- coding: utf-8 -*-
"""RVC Studio 内置自动更新、历史版本切换与本地备份回滚引擎（零第三方依赖）。

安全边界：
- 严格白名单覆盖本仓库受控文件，绝不触碰用户设置（rvc_studio_qt_settings.json）、
  声音模型（assets/）、上游推理代码（infer/、configs/、runtime/）与自定义图标。
- 下载后先解压到临时目录并对全部 .py 做 py_compile 语法校验，通过后再自动备份当前版本、
  原子 os.replace 落盘；若中途出错自动从刚创建的备份回滚。
"""
import ast
import datetime
import hashlib
import html
import http.client
import json
import os
import posixpath
import re
import shutil
import ssl
import stat
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

APP_VERSION = "v3.2.9"
GITHUB_OWNER = "Mavic-png"
GITHUB_REPO = "rvc-ui-"
RELEASES_API = "https://api.github.com/repos/%s/%s/releases?per_page=30" % (GITHUB_OWNER, GITHUB_REPO)
RELEASES_ATOM = "https://github.com/%s/%s/releases.atom" % (GITHUB_OWNER, GITHUB_REPO)
RELEASES_WEB_URL = "https://github.com/%s/%s/releases" % (GITHUB_OWNER, GITHUB_REPO)
_AUTO_MIRROR = "https://gh-proxy.com/"
_RETRY_DELAY = 0.75

# 严格受控文件白名单（仅允许更新本仓库文件，禁止触碰 infer/、assets/、runtime/、用户设置等）
MANAGED_FILES = frozenset({
    "rvc_studio_qt.py",
    "rvc_engine.py",
    "audio_diagnostics.py",
    "rvc_studio.ico",
    "run.bat",
    "go-rvc-studio-qt-safe.bat",
    "tools/fast_rtrvc.py",
    "tools/astra_pitch.py",
    "tools/engine1227/LICENSE.txt",
    "tools/engine1227/NOTICE.md",
    "tools/engine1227/__init__.py",
    "tools/engine1227/bridge.py",
    "tools/engine1227/content.py",
    "tools/engine1227/infer/__init__.py",
    "tools/engine1227/infer/astraf0/LICENSE.txt",
    "tools/engine1227/infer/astraf0/__init__.py",
    "tools/engine1227/infer/astraf0/mel.py",
    "tools/engine1227/infer/astraf0/model.py",
    "tools/engine1227/infer/astraf0/network.py",
    "tools/engine1227/infer/astraf0/period.py",
    "tools/engine1227/infer/astraf0_cpu/LICENSE.txt",
    "tools/engine1227/infer/astraf0_cpu/__init__.py",
    "tools/engine1227/infer/astraf0_cpu/frontend.py",
    "tools/engine1227/infer/astraf0_cpu/kernels.py",
    "tools/engine1227/infer/hubert.py",
    "tools/engine1227/infer/module/__init__.py",
    "tools/engine1227/infer/module/attentions.py",
    "tools/engine1227/infer/module/commons.py",
    "tools/engine1227/infer/module/models.py",
    "tools/engine1227/infer/module/modules.py",
    "tools/engine1227/infer/module/transforms.py",
    "tools/engine1227/infer/pitch.py",
    "tools/engine1227/infer/rtrvc.py",
    "tools/engine1227/pitch_weights.json",
    "tools/engine1227/stream.py",
    "tools/engine1227/torchgate/__init__.py",
    "tools/engine1227/torchgate/stft.py",
    "tools/engine1227/torchgate/torchgate.py",
    "tools/engine1227/torchgate/utils.py",
    "tools/engine1227/weights.py",
    "tools/engine_modes.py",
    "tools/rmvpe_compat.py",
    "tools/config_diagnostics.py",
    "tools/sustained_vowel.py",
    "tools/voice_profile.py",
    "tools/quality_ab.py",
    "tools/audio_backend.py",
    "tools/voice_presets.py",
    "tools/fx_rack.py",
    "tools/fx_rack_widget.py",
    "tools/gtcrn_denoiser.py",
    "tools/calibrator.py",
    "tools/calib_dialog.py",
    "tools/offline_dialog.py",
    "tools/launcher.py",
    "tools/updater.py",
    "tools/studio_runtime/__init__.py",
    "tools/studio_runtime/cuda_graph.py",
    "tools/studio_runtime/file_io.py",
    "tools/studio_runtime/torchgate/__init__.py",
    "tools/studio_runtime/torchgate/torchgate.py",
    "tools/studio_runtime/torchgate/utils.py",
    "tools/denoise/gtcrn_simple.onnx",
    "tools/denoise/LICENSE_GTCRN.txt",
})
MANAGED_DIR_PREFIXES = ()
_FORBIDDEN_PREFIXES = ("infer/", "configs/", "assets/", "runtime/", "logs/", "backups/")
_FORBIDDEN_EXACT = frozenset({
    "rvc_studio_qt_settings.json",
    "rvc_studio_qt_settings.json.bak",
    "config.json",
})
REQUIRED_CORE_FILES = ("rvc_studio_qt.py", "rvc_engine.py")
MAX_BACKUPS = 5
_BACKUP_FORMAT = "rvc-studio-updater/v1"
MAX_HTTP_BYTES = 8 * 1024 * 1024
MAX_ZIP_BYTES = 128 * 1024 * 1024
MAX_UNZIP_BYTES = 256 * 1024 * 1024
MAX_SINGLE_FILE_BYTES = 64 * 1024 * 1024
_ALLOWED_REMOTE_EXTS = frozenset({".py", ".bat", ".txt", ".md", ".ico", ".png", ".onnx", ".json"})

_PRE_ORDER = {"a": 1, "alpha": 1, "b": 2, "beta": 2, "rc": 3}


def parse_version(tag):
    """解析语义化主版本号元组（如 v3.1.3-rc1 -> (3, 1, 3)），保持与 (3, 0, 12) 直接比较兼容。"""
    s = str(tag or "").strip()
    core = re.split(r"[-+]", s, maxsplit=1)[0]
    nums = [int(x) for x in re.findall(r"\d+", core)]
    return tuple(nums) if nums else (0,)


def _version_key(tag):
    """完整语义化版本排序键：同主版本号时 正式版 > rc > beta > alpha。"""
    s = str(tag or "").strip()
    s_no_build = s.split("+", 1)[0]
    parts = s_no_build.split("-", 1)
    core = parse_version(parts[0])
    if len(parts) == 1 or not parts[1].strip():
        return (core, 1, 0, ())
    pre = parts[1].strip().lower()
    m = re.match(r"([a-z]+)", pre)
    label = m.group(1) if m else ""
    rank = _PRE_ORDER.get(label, 0)
    pnums = tuple(int(x) for x in re.findall(r"\d+", pre))
    return (core, 0, rank, pnums)


def is_newer(remote_tag, local_tag=APP_VERSION):
    return _version_key(remote_tag) > _version_key(local_tag)


def _is_safe_relpath(rel_posix):
    if not rel_posix or "\x00" in rel_posix:
        return None
    raw = str(rel_posix).replace("\\", "/")
    if raw.startswith("/") or ":" in raw:
        return None
    norm = posixpath.normpath(raw)
    if norm in ("", ".", "..") or norm.startswith("../") or norm.startswith("/") or ":" in norm:
        return None
    # 防御 Windows 路径段末尾点号/空格绕过禁止名单
    segs = norm.split("/")
    for seg in segs:
        if not seg or seg != seg.rstrip(" ."):
            return None
    low = norm.lower()
    if low in _FORBIDDEN_EXACT:
        return None
    for pref in _FORBIDDEN_PREFIXES:
        if low.startswith(pref):
            return None
    return norm


def _safe_join(root_dir, norm_rel):
    """在校验相对路径后用 realpath 做绝对路径边界验证，杜绝盘符与符号链接/联接点逃逸。"""
    root_real = os.path.realpath(os.path.abspath(root_dir))
    dst_raw = os.path.abspath(os.path.join(root_real, *norm_rel.split("/")))
    dst_real = os.path.realpath(dst_raw)
    try:
        if os.path.commonpath([root_real, dst_real]) != root_real or dst_real == root_real:
            raise ValueError("路径越界: %s" % norm_rel)
    except ValueError:
        raise ValueError("路径越界: %s" % norm_rel)
    return dst_real


def _detect_zip_root_prefix(zf):
    """仅当归档内所有文件位于同一外层包装目录且包含核心文件时才剥离该顶层目录，兼容无根压缩包。"""
    names = [
        info.filename.replace("\\", "/")
        for info in zf.infolist()
        if not info.is_dir() and info.filename
    ]
    if not names:
        return ""
    if any("/" not in n for n in names):
        return ""
    tops = {n.split("/", 1)[0] for n in names}
    if len(tops) != 1:
        return ""
    top = next(iter(tops))
    if top.lower() in ("tools", "assets", "docs", "screenshots"):
        return ""
    prefix = top + "/"
    if any(n == prefix + "rvc_studio_qt.py" for n in names):
        return prefix
    return ""


def _parse_managed_from_source(src):
    """从 updater.py 源码静态解析 MANAGED_FILES 与 MANAGED_DIR_PREFIXES（零代码执行）。"""
    extra_files = set()
    extra_prefixes = set()
    try:
        tree = ast.parse(src)
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            target_names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            val = node.value
            if isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id in ("frozenset", "set", "tuple", "list") and val.args:
                val = val.args[0]
            if "MANAGED_FILES" in target_names:
                items = ast.literal_eval(val)
                if isinstance(items, (set, frozenset, list, tuple)):
                    for item in items:
                        norm = _is_safe_relpath(str(item))
                        if norm is not None and os.path.splitext(norm)[1].lower() in _ALLOWED_REMOTE_EXTS:
                            extra_files.add(norm)
            elif "MANAGED_DIR_PREFIXES" in target_names:
                items = ast.literal_eval(val)
                if isinstance(items, (set, frozenset, list, tuple)):
                    for item in items:
                        norm = _is_safe_relpath(str(item).rstrip("/"))
                        if norm is not None:
                            extra_prefixes.add(norm + "/")
    except Exception:
        pass
    return frozenset(extra_files), tuple(sorted(extra_prefixes))


def _parse_remote_managed_spec(zf, root_prefix=""):
    """安全解析下载归档内新版 tools/updater.py 的受控白名单与目录前缀。"""
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = info.filename.replace("\\", "/")
        rel = name[len(root_prefix):] if (root_prefix and name.startswith(root_prefix)) else name
        if rel != "tools/updater.py":
            continue
        try:
            with zf.open(info, "r") as sf:
                raw_src = sf.read(2 * 1024 * 1024 + 1)
            if len(raw_src) > 2 * 1024 * 1024:
                break
            return _parse_managed_from_source(raw_src.decode("utf-8", errors="ignore"))
        except Exception:
            break
    return frozenset(), ()


def _parse_remote_managed_files(zf):
    """兼容旧调用签名：仅返回远端 MANAGED_FILES 集合。"""
    prefix = _detect_zip_root_prefix(zf)
    files, _prefixes = _parse_remote_managed_spec(zf, root_prefix=prefix)
    return files


def is_managed_relpath(rel_posix, extra_files=None, extra_prefixes=None):
    """判断归档内相对路径（POSIX 斜杠）是否位于严格白名单内，杜绝 Zip-Slip 与盘符路径穿越。"""
    norm = _is_safe_relpath(rel_posix)
    if norm is None:
        return False
    if norm in MANAGED_FILES or (extra_files and norm in extra_files):
        return True
    all_prefs = tuple(MANAGED_DIR_PREFIXES) + tuple(extra_prefixes or ())
    for pref in all_prefs:
        if norm.startswith(pref) and norm.endswith(".py"):
            return True
    return False


def _build_url(raw_url, mirror_prefix=""):
    pref = (mirror_prefix or "").strip()
    if not pref:
        return raw_url
    if re.match(r"^http://", pref, flags=re.IGNORECASE):
        host = urllib.parse.urlparse(pref).hostname or ""
        if host.lower() not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("镜像地址必须使用 HTTPS（禁止明文 HTTP 镜像）")
    elif not re.match(r"^https://", pref, flags=re.IGNORECASE):
        pref = "https://" + pref
    if not pref.endswith("/"):
        pref += "/"
    return pref + raw_url


def _http_get_bytes(url, timeout=10.0, accept=None, max_bytes=MAX_HTTP_BYTES):
    headers = {"User-Agent": "RVC-Studio/%s" % APP_VERSION}
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if url.startswith("https://") and not resp.geturl().startswith("https://"):
            raise RuntimeError("拒绝通过非 HTTPS 重定向读取版本信息")
        if url.startswith("https://api.github.com/") and urllib.parse.urlsplit(resp.geturl()).hostname != "api.github.com":
            raise RuntimeError("GitHub API 响应来源不符")
        data = resp.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise RuntimeError("响应体积超过安全上限（%d MB）" % (max_bytes // (1024 * 1024)))
        return data


def archive_url_for_tag(tag):
    clean = urllib.parse.quote(str(tag or "").strip(), safe=".-_+")
    return "https://github.com/%s/%s/archive/refs/tags/%s.zip" % (GITHUB_OWNER, GITHUB_REPO, clean)


def _fetch_releases_atom(mirror_prefix="", timeout=10.0):
    """回退通道：通过 releases.atom 拉取版本列表（无 API 频率限制，兼容常见 GitHub 镜像）。"""
    url = _build_url(RELEASES_ATOM, mirror_prefix)
    raw = _http_get_bytes(url, timeout=timeout, accept="application/atom+xml,text/xml")
    root = ET.fromstring(raw)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    items = []
    for entry in root.findall("a:entry", ns):
        link_el = entry.find("a:link", ns)
        href = link_el.attrib.get("href", "") if link_el is not None else ""
        tag = urllib.parse.unquote(href.rstrip("/").split("/")[-1]) if "/tag/" in href else ""
        if not tag:
            title_el = entry.find("a:title", ns)
            tag = (title_el.text or "").strip() if title_el is not None else ""
        if not tag:
            continue
        title_el = entry.find("a:title", ns)
        upd_el = entry.find("a:updated", ns)
        content_el = entry.find("a:content", ns)
        body = ""
        if content_el is not None and content_el.text:
            body = html.unescape(re.sub(r"<[^>]+>", "", content_el.text)).strip()
        is_pre = bool(re.search(r"-(alpha|beta|rc|pre)\b", tag, flags=re.IGNORECASE))
        items.append({
            "tag": tag,
            "name": (title_el.text or tag).strip() if title_el is not None else tag,
            "published_at": ((upd_el.text or "")[:10]) if upd_el is not None else "",
            "body": body,
            "html_url": href or ("%s/tag/%s" % (RELEASES_WEB_URL, tag)),
            "zip_url": archive_url_for_tag(tag),
            "prerelease": is_pre,
        })
    items.sort(key=lambda r: _version_key(r["tag"]), reverse=True)
    return items


def _fetch_releases_api(timeout=10.0, include_prerelease=False):
    raw = _http_get_bytes(RELEASES_API, timeout=timeout, accept="application/vnd.github+json")
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, list):
        return []
    items = []
    for r in data:
        if r.get("draft"):
            continue
        is_pre = bool(r.get("prerelease", False))
        if is_pre and not include_prerelease:
            continue
        tag = str(r.get("tag_name") or "").strip()
        if not tag:
            continue
        items.append({
            "tag": tag,
            "name": str(r.get("name") or tag).strip(),
            "published_at": str(r.get("published_at") or "")[:10],
            "body": str(r.get("body") or "").strip(),
            "html_url": str(r.get("html_url") or ("%s/tag/%s" % (RELEASES_WEB_URL, tag))),
            "zip_url": archive_url_for_tag(tag),
            "prerelease": is_pre,
        })
    items.sort(key=lambda r: _version_key(r["tag"]), reverse=True)
    return items


def fetch_releases(mirror_prefix="", timeout=10.0, include_prerelease=False):
    """拉取 GitHub 已发布正式版本列表（按语义版本号降序）；配置镜像时优先走镜像并逐级回退直连。"""
    last_err = None
    channels = []
    pref = (mirror_prefix or "").strip()
    if pref:
        channels.append(lambda: _fetch_releases_atom(mirror_prefix=pref, timeout=timeout))
    channels.append(lambda: _fetch_releases_api(timeout=timeout, include_prerelease=include_prerelease))
    channels.append(lambda: _fetch_releases_atom(mirror_prefix="", timeout=timeout))
    for fn in channels:
        try:
            items = fn()
            if not include_prerelease:
                items = [r for r in items if not r.get("prerelease")]
            if items:
                return items
        except Exception as exc:
            last_err = exc
    raise RuntimeError("拉取版本列表失败：%s" % (last_err or "无可用发布记录"))


def _download_file(url, dest_path, timeout=25.0, on_progress=None, cancel_event=None):
    req = urllib.request.Request(url, headers={"User-Agent": "RVC-Studio/%s" % APP_VERSION})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if url.startswith("https://") and not resp.geturl().startswith("https://"):
            raise RuntimeError("拒绝通过非 HTTPS 重定向下载更新包")
        cl_hdr = resp.headers.get("Content-Length")
        try:
            total = int(str(cl_hdr).split(",")[0].strip()) if cl_hdr else 0
        except (TypeError, ValueError):
            total = 0
        if total > MAX_ZIP_BYTES:
            raise RuntimeError("下载归档超过安全上限（%d MB）" % (MAX_ZIP_BYTES // (1024 * 1024)))
        done = 0
        with open(dest_path, "wb") as f:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("已取消下载")
                chunk = resp.read(65536)
                if not chunk:
                    break
                done += len(chunk)
                if done > MAX_ZIP_BYTES:
                    raise RuntimeError("下载归档超过安全上限（%d MB）" % (MAX_ZIP_BYTES // (1024 * 1024)))
                f.write(chunk)
                if on_progress is not None:
                    on_progress(done, total)
        if total > 0 and done != total:
            raise ConnectionError("下载长度不符（收到 %d / %d 字节）" % (done, total))
    return done


def _download_routes(tag, raw_url, mirror_prefix):
    """按需切换。自定义下载地址不发送给内置的第三方镜像。"""
    if (mirror_prefix or "").strip():
        try:
            yield "已设置的镜像", _build_url(raw_url, mirror_prefix), False
        except ValueError:
            pass
    official = raw_url == archive_url_for_tag(tag)
    yield "GitHub" if official else "指定地址", raw_url, False
    if not official or not re.fullmatch(r"v?\d+\.\d+\.\d+(?:-[a-zA-Z0-9.-]+)?", tag):
        return
    yield "GitHub 源码站", (
        "https://codeload.github.com/%s/%s/zip/refs/tags/%s" % (GITHUB_OWNER, GITHUB_REPO, tag)
    ), False
    # Windows 客户端从 3.2.6 起单独发布，可绕过源码归档服务。
    if parse_version(tag) >= (3, 2, 6):
        url = "%s/download/%s/RVCStudio-%s-Windows.zip" % (RELEASES_WEB_URL, tag, tag)
        yield "GitHub 发布包", url, False
        yield "备用镜像", _build_url(url, _AUTO_MIRROR), True


def _windows_digest(tag, timeout):
    """自动使用第三方线路前，只从 GitHub 官方 API 取得对应发布包的 SHA-256。"""
    url = "https://api.github.com/repos/%s/%s/releases/tags/%s" % (GITHUB_OWNER, GITHUB_REPO, tag)
    release = json.loads(_http_get_bytes(
        url, timeout=min(timeout, 8.0), accept="application/vnd.github+json",
    ))
    if isinstance(release, dict) and release.get("tag_name") == tag and not release.get("draft"):
        for asset in release.get("assets") or ():
            if not isinstance(asset, dict) or asset.get("state") != "uploaded":
                continue
            digest = str(asset.get("digest") or "")
            if (asset.get("name") == "RVCStudio-%s-Windows.zip" % tag
                    and re.fullmatch(r"sha256:[0-9a-fA-F]{64}", digest)):
                return digest[7:].lower()
    raise RuntimeError("缺少 GitHub 官方校验值，已跳过备用镜像")


def _retryable(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (408, 500, 502, 503, 504) and not (exc.headers or {}).get("Retry-After")
    if isinstance(getattr(exc, "reason", exc), ssl.SSLCertVerificationError):
        return False
    return isinstance(exc, (urllib.error.URLError, ConnectionError, TimeoutError,
                            http.client.IncompleteRead, http.client.BadStatusLine))


def _check_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("已取消更新")


def _validate_download(dest, stage, digest, tag, cancel_event):
    if digest:
        sha = hashlib.sha256()
        with open(dest, "rb") as src:
            for chunk in iter(lambda: src.read(262144), b""):
                _check_cancelled(cancel_event)
                sha.update(chunk)
        if sha.hexdigest() != digest:
            raise RuntimeError("备用镜像文件与 GitHub 发布包 SHA-256 不一致")
    if not zipfile.is_zipfile(dest):
        raise RuntimeError("下载内容不是有效的 ZIP 归档")
    os.makedirs(stage)
    result = _extract_and_validate_zip(dest, stage)
    # 部分缓存会返回上一次成功的归档。只读版本常量，不导入下载的代码。
    if tag and parse_version(tag) >= (3, 2, 6):
        if "tools/updater.py" not in result[0]:
            raise RuntimeError("更新包缺少 tools/updater.py")
        with open(_safe_join(stage, "tools/updater.py"), "rb") as src:
            tree = ast.parse(src.read())
        version = next((node.value.value for node in tree.body
                        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                        and any(isinstance(t, ast.Name) and t.id == "APP_VERSION" for t in node.targets)), None)
        if version != tag:
            raise RuntimeError("更新包版本与所选版本不符")
    return result


def _download_update(tag, raw_url, mirror_prefix, td, timeout, on_progress, on_stage, cancel_event):
    """仅在临时目录重试下载与校验。备份、安装和回滚不进入重试循环。"""
    failures = []
    routes = _download_routes(tag, raw_url, mirror_prefix)
    expected = tag if raw_url == archive_url_for_tag(tag) else None
    stage = os.path.join(td, "stage")
    for index, (label, url, verify) in enumerate(routes):
        _check_cancelled(cancel_event)
        digest = None
        if verify:
            try:
                digest = _windows_digest(tag, timeout)
            except (OSError, http.client.HTTPException, ValueError, RuntimeError) as exc:
                _check_cancelled(cancel_event)
                failures.append("%s校验信息不可用（%s）" % (label, exc))
                continue
        # 首选线路遇到瞬时断连时再试一次，其余线路各试一次，避免反复等待。
        for attempt in range(2 if index == 0 else 1):
            _check_cancelled(cancel_event)
            if on_stage:
                action = "重试" if attempt else ("切换至" if index else "使用")
                on_stage("正在%s%s下载 %s …" % (action, label, tag))
            _check_cancelled(cancel_event)
            try:
                # 每个失败的尝试立即释放临时文件，只有通过校验的目录进入备份和安装。
                with tempfile.TemporaryDirectory(dir=td) as scratch:
                    dest = os.path.join(scratch, "release.zip")
                    unpacked = os.path.join(scratch, "unpacked")
                    _download_file(url, dest, timeout=timeout, on_progress=on_progress, cancel_event=cancel_event)
                    _check_cancelled(cancel_event)
                    if on_stage:
                        on_stage("正在校验更新包完整性与语法…")
                    _check_cancelled(cancel_event)
                    files, extra, prefixes = _validate_download(dest, unpacked, digest, expected, cancel_event)
                    os.replace(unpacked, stage)
                    return stage, files, extra, prefixes
            except Exception as exc:
                _check_cancelled(cancel_event)
                if index == attempt == 0 and _retryable(exc):
                    if on_stage:
                        on_stage("%s 下载中断，准备重试…" % label)
                    if cancel_event is None:
                        time.sleep(_RETRY_DELAY)
                    else:
                        cancel_event.wait(_RETRY_DELAY)
                    continue
                if (isinstance(exc, OSError) and not isinstance(exc, (urllib.error.URLError, ssl.SSLError))
                        and not _retryable(exc)):
                    raise
                failures.append("%s（%s）" % (label, exc))
                break
    raise RuntimeError("下载或校验更新包失败，未改动当前版本。%s" % "；".join(failures))


def _check_py_syntax(fp):
    """内存中编译校验 .py 语法，绝不向 backups/ 或临时目录写入 __pycache__/*.pyc。"""
    with open(fp, "rb") as f:
        src = f.read()
    compile(src, fp, "exec")


def _extract_and_validate_zip(zip_path, stage_dir):
    """提取本地+远端新版白名单内文件至 stage_dir，校验体积上限、核心文件与全部 .py 语法。"""
    extracted = set()
    total_unzip = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        root_prefix = _detect_zip_root_prefix(zf)
        extra_files, extra_prefixes = _parse_remote_managed_spec(zf, root_prefix=root_prefix)
        for info in zf.infolist():
            if info.is_dir():
                continue
            # 跳过 ZIP 内的符号链接条目，防止以链接目标文本覆写真实源码
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                continue
            name = info.filename.replace("\\", "/")
            rel = name[len(root_prefix):] if (root_prefix and name.startswith(root_prefix)) else name
            if not is_managed_relpath(rel, extra_files=extra_files, extra_prefixes=extra_prefixes):
                continue
            norm = _is_safe_relpath(rel)
            if norm is None:
                continue
            out_path = _safe_join(stage_dir, norm)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            file_written = 0
            with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                while True:
                    buf = src.read(65536)
                    if not buf:
                        break
                    file_written += len(buf)
                    total_unzip += len(buf)
                    if file_written > MAX_SINGLE_FILE_BYTES or total_unzip > MAX_UNZIP_BYTES:
                        raise RuntimeError("更新包解压体积超过安全上限，已中止提取")
                    dst.write(buf)
            extracted.add(norm)
    for req in REQUIRED_CORE_FILES:
        if req not in extracted:
            raise RuntimeError("更新包缺少核心文件：%s" % req)
    for norm in extracted:
        if norm.endswith(".py"):
            _check_py_syntax(_safe_join(stage_dir, norm))
    return sorted(extracted), extra_files, extra_prefixes


def _iter_existing_managed(install_dir, extra_files=None, extra_prefixes=None):
    """列举安装目录中当前已存在的受控白名单文件（相对 POSIX 路径，兼容符号链接/subst 盘符）。"""
    root_real = os.path.realpath(os.path.abspath(install_dir))
    found = []
    all_files = set(MANAGED_FILES) | set(extra_files or ())
    for rel in sorted(all_files):
        norm = _is_safe_relpath(rel)
        if norm is None:
            continue
        fp = _safe_join(root_real, norm)
        if os.path.isfile(fp):
            found.append(norm)
    all_prefs = tuple(MANAGED_DIR_PREFIXES) + tuple(extra_prefixes or ())
    for pref in all_prefs:
        norm_p = _is_safe_relpath(pref.rstrip("/"))
        if norm_p is None:
            continue
        dpath = _safe_join(root_real, norm_p)
        if os.path.isdir(dpath):
            for root, _dirs, files in os.walk(dpath):
                for fn in files:
                    if not fn.endswith(".py"):
                        continue
                    full = os.path.realpath(os.path.join(root, fn))
                    try:
                        rel = os.path.relpath(full, root_real).replace("\\", "/")
                    except ValueError:
                        continue
                    if is_managed_relpath(rel, extra_files=extra_files, extra_prefixes=extra_prefixes):
                        found.append(rel)
    return sorted(set(found))


def _plain_backup_entry(path, *, directory):
    """拒绝符号链接、Windows 联接点及其他重解析点，检查时不跟随链接。"""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return False
    return stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)


def _backup_basename(created, version):
    safe_ver = re.sub(r"[^0-9A-Za-z._-]", "_", str(version or "unknown"))
    return "%s_%s" % (created.strftime("%Y%m%d_%H%M%S"), safe_ver)


def _auto_backup_key(backups_root, name):
    """仅认可新版更新器创建且目录内容仍与清单完全一致的备份。旧备份只供恢复。"""
    if not re.fullmatch(r"[0-9]{8}_[0-9]{6}_[0-9A-Za-z._-]+", name):
        return None
    bdir = os.path.join(backups_root, name)
    meta_path = os.path.join(bdir, "meta.json")
    if not (_plain_backup_entry(bdir, directory=True)
            and _plain_backup_entry(meta_path, directory=False)):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            raw = f.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            return None
        meta = json.loads(raw)
        if (not isinstance(meta, dict) or meta.get("format") != _BACKUP_FORMAT
                or meta.get("name") != name or not isinstance(meta.get("version"), str)
                or not isinstance(meta.get("target_version"), str)):
            return None
        created = datetime.datetime.strptime(meta["created_at"], "%Y-%m-%d %H:%M:%S")
        base = _backup_basename(created, meta["version"])
        match = re.fullmatch(re.escape(base) + r"(?:_([1-9][0-9]*))?", name)
        files = meta.get("files")
        if (not match or not isinstance(files, list)
                or not all(isinstance(rel, str) and _is_safe_relpath(rel) == rel
                           and is_managed_relpath(rel) for rel in files)
                or not set(REQUIRED_CORE_FILES).issubset(files) or len(set(files)) != len(files)):
            return None

        # 只进入清单中列明的父目录。额外的文件、空目录或目录联接均使整份备份免于清理。
        remaining = set(files) | {"meta.json"}
        pending = [""]
        while pending:
            parent = pending.pop()
            path = os.path.join(bdir, *parent.split("/"))
            for child in os.listdir(path):
                rel = posixpath.join(parent, child)
                entry = os.path.join(path, child)
                if rel in remaining and _plain_backup_entry(entry, directory=False):
                    remaining.remove(rel)
                elif (any(p.startswith(rel + "/") for p in remaining)
                      and _plain_backup_entry(entry, directory=True)):
                    pending.append(rel)
                else:
                    return None
        if remaining:
            return None
        return created, int(match.group(1) or 0)
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        return None


def _prune_backups(backups_root, keep=MAX_BACKUPS, protect_name=None):
    """保护本次备份并计入保留数量。无法确认来源或完整性的目录不参与计数和清理。"""
    if keep < 0 or not _plain_backup_entry(backups_root, directory=True):
        return
    try:
        names = os.listdir(backups_root)
    except OSError:
        return
    candidates = []
    for name in names:
        key = _auto_backup_key(backups_root, name)
        if key is not None:
            candidates.append((name == protect_name, key, name))
    candidates.sort(reverse=True)
    for protected, key, name in candidates[keep:]:
        if (not protected and _plain_backup_entry(backups_root, directory=True)
                and _auto_backup_key(backups_root, name) == key):
            shutil.rmtree(os.path.join(backups_root, name), ignore_errors=True)


def create_backup(install_dir, current_version=APP_VERSION, target_version="", extra_files=None, extra_prefixes=None):
    """把当前受控文件备份到 <install_dir>/backups/<ts>_<ver>/ 并自动保留最近 5 份。"""
    backups_root = os.path.join(install_dir, "backups")
    os.makedirs(backups_root, exist_ok=True)
    if not _plain_backup_entry(backups_root, directory=True):
        raise RuntimeError("备份目录不是普通目录，已取消备份")
    created = datetime.datetime.now()
    base_name = _backup_basename(created, current_version)
    name = base_name
    suffix = 1
    while True:
        bdir = os.path.join(backups_root, name)
        try:
            os.mkdir(bdir)
            break
        except FileExistsError:
            name = "%s_%d" % (base_name, suffix)
            suffix += 1
    files = _iter_existing_managed(install_dir, extra_files=extra_files, extra_prefixes=extra_prefixes)
    for rel in files:
        src = os.path.join(install_dir, *rel.split("/"))
        dst = os.path.join(bdir, *rel.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    meta = {
        "format": _BACKUP_FORMAT,
        "name": name,
        "version": str(current_version or ""),
        "target_version": str(target_version or ""),
        "created_at": created.strftime("%Y-%m-%d %H:%M:%S"),
        "files": files,
    }
    meta_path = os.path.join(bdir, "meta.json")
    meta_tmp = meta_path + ".tmp"
    try:
        with open(meta_tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        _replace_with_retry(meta_tmp, meta_path)
    except Exception:
        try:
            if os.path.exists(meta_tmp):
                os.remove(meta_tmp)
        except OSError:
            pass
        raise
    _prune_backups(backups_root, protect_name=name)
    return bdir, meta


def list_backups(install_dir):
    """列出本地可用备份（按时间降序），供断网一键回滚。"""
    backups_root = os.path.join(install_dir, "backups")
    if not os.path.isdir(backups_root):
        return []
    out = []
    for name in sorted(os.listdir(backups_root), reverse=True):
        bdir = os.path.join(backups_root, name)
        if not os.path.isdir(bdir):
            continue
        meta_path = os.path.join(bdir, "meta.json")
        if not os.path.isfile(meta_path):
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, dict) and meta.get("files"):
                meta["name"] = name
                meta["path"] = bdir
                out.append(meta)
        except Exception:
            continue
    return out


def _replace_with_retry(tmp, dst):
    last_err = None
    for delay in (0.0, 0.1, 0.25, 0.5, 0.8):
        if delay > 0:
            time.sleep(delay)
        try:
            os.replace(tmp, dst)
            return
        except OSError as exc:
            last_err = exc
    raise last_err


def _apply_tree_atomically(src_root, rel_files, install_dir, extra_files=None, extra_prefixes=None):
    """按白名单逐文件原子替换（写 .upd_tmp + fsync 后带重试 os.replace），出错清理残留临时文件。"""
    applied = []
    for rel in rel_files:
        if not is_managed_relpath(rel, extra_files=extra_files, extra_prefixes=extra_prefixes):
            continue
        norm = _is_safe_relpath(rel)
        if norm is None:
            continue
        src = _safe_join(src_root, norm)
        if not os.path.isfile(src):
            continue
        dst = _safe_join(install_dir, norm)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".upd_tmp"
        try:
            shutil.copy2(src, tmp)
            try:
                with open(tmp, "rb+") as tf:
                    os.fsync(tf.fileno())
            except OSError:
                pass
            _replace_with_retry(tmp, dst)
        except Exception:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            raise
        applied.append(norm)
    return applied


def _cleanup_new_files(install_dir, new_rels):
    for rel in new_rels:
        norm = _is_safe_relpath(rel)
        if norm is None:
            continue
        try:
            fp = _safe_join(install_dir, norm)
            if os.path.isfile(fp):
                os.remove(fp)
        except Exception:
            pass


def install_release(
    tag, install_dir, current_version=APP_VERSION, mirror_prefix="",
    zip_url=None, timeout=25.0, on_progress=None, on_stage=None, cancel_event=None,
):
    """下载指定版本归档、校验语法、自动备份当前版并原子覆盖安装；出错自动回滚并如实汇报状态。"""
    raw_url = zip_url or archive_url_for_tag(tag)
    with tempfile.TemporaryDirectory(prefix="rvc_upd_") as td:
        stage_dir, rel_files, extra_files, extra_prefixes = _download_update(
            tag, raw_url, mirror_prefix, td, timeout, on_progress, on_stage, cancel_event,
        )
        _check_cancelled(cancel_event)
        if on_stage:
            on_stage("正在备份当前版本并应用更新…")
        _check_cancelled(cancel_event)
        existed_before = {
            rel for rel in rel_files
            if _is_safe_relpath(rel) and os.path.isfile(_safe_join(install_dir, _is_safe_relpath(rel)))
        }
        bdir, bmeta = create_backup(
            install_dir, current_version=current_version, target_version=tag,
            extra_files=extra_files, extra_prefixes=extra_prefixes,
        )
        try:
            applied = _apply_tree_atomically(
                stage_dir, rel_files, install_dir,
                extra_files=extra_files, extra_prefixes=extra_prefixes,
            )
        except Exception as exc:
            rb_err = None
            try:
                _apply_tree_atomically(
                    bdir, bmeta.get("files", []), install_dir,
                    extra_files=extra_files, extra_prefixes=extra_prefixes,
                )
                _cleanup_new_files(install_dir, [r for r in rel_files if r not in existed_before])
            except Exception as r_exc:
                rb_err = r_exc
            if rb_err is not None:
                raise RuntimeError(
                    "应用更新失败（%s），且自动回滚也出错（%s）；请从 backups/%s 手动覆盖恢复"
                    % (exc, rb_err, bmeta["name"])
                )
            raise RuntimeError("应用更新失败（已自动回滚至备份）：%s" % exc)
    return {"tag": tag, "applied": applied, "backup_name": bmeta["name"]}


def restore_backup(install_dir, backup_name, current_version=APP_VERSION):
    """从本地 backups/<backup_name> 校验并原子恢复指定历史备份（兼容高版本新增模块并带失败回滚）。"""
    bname = str(backup_name or "").strip()
    if not bname or bname in (".", "..") or any(ch in bname for ch in ("/", "\\", ":", "\x00")):
        raise RuntimeError("非法备份名称：%s" % backup_name)
    backups_root = os.path.join(install_dir, "backups")
    bdir = _safe_join(backups_root, bname)
    meta_path = os.path.join(bdir, "meta.json")
    if not os.path.isfile(meta_path):
        raise RuntimeError("未找到备份元数据：%s" % bname)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    extra_files, extra_prefixes = frozenset(), ()
    bak_updater = os.path.join(bdir, "tools", "updater.py")
    if os.path.isfile(bak_updater):
        try:
            with open(bak_updater, "r", encoding="utf-8", errors="ignore") as uf:
                extra_files, extra_prefixes = _parse_managed_from_source(uf.read())
        except Exception:
            pass
    files = [
        rel for rel in (meta.get("files") or [])
        if is_managed_relpath(rel, extra_files=extra_files, extra_prefixes=extra_prefixes)
    ]
    for req in REQUIRED_CORE_FILES:
        if req not in files or not os.path.isfile(_safe_join(bdir, req)):
            raise RuntimeError("备份缺少核心文件：%s" % req)
    for rel in files:
        if rel.endswith(".py"):
            _check_py_syntax(_safe_join(bdir, rel))
    existed_before = {
        rel for rel in files
        if _is_safe_relpath(rel) and os.path.isfile(_safe_join(install_dir, _is_safe_relpath(rel)))
    }
    with tempfile.TemporaryDirectory(prefix="rvc_rb_") as td:
        cur_files = _iter_existing_managed(install_dir, extra_files=extra_files, extra_prefixes=extra_prefixes)
        for rel in cur_files:
            src = _safe_join(install_dir, rel)
            dst = _safe_join(td, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
        try:
            applied = _apply_tree_atomically(
                bdir, files, install_dir,
                extra_files=extra_files, extra_prefixes=extra_prefixes,
            )
        except Exception as exc:
            rb_err = None
            try:
                _apply_tree_atomically(td, cur_files, install_dir, extra_files=extra_files, extra_prefixes=extra_prefixes)
                _cleanup_new_files(install_dir, [r for r in files if r not in existed_before])
            except Exception as r_exc:
                rb_err = r_exc
            if rb_err is not None:
                raise RuntimeError("恢复备份失败（%s），且还原当前版本也出错（%s）" % (exc, rb_err))
            raise RuntimeError("恢复备份失败（已自动还原至恢复前状态）：%s" % exc)
    return {"version": meta.get("version", ""), "applied": applied, "backup_name": bname}
