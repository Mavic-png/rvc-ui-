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
import json
import os
import posixpath
import py_compile
import re
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

APP_VERSION = "v3.1.3"
GITHUB_OWNER = "Mavic-png"
GITHUB_REPO = "rvc-ui-"
RELEASES_API = "https://api.github.com/repos/%s/%s/releases?per_page=30" % (GITHUB_OWNER, GITHUB_REPO)
RELEASES_ATOM = "https://github.com/%s/%s/releases.atom" % (GITHUB_OWNER, GITHUB_REPO)
RELEASES_WEB_URL = "https://github.com/%s/%s/releases" % (GITHUB_OWNER, GITHUB_REPO)

# 严格受控文件白名单（仅允许更新本仓库文件，禁止触碰 infer/、assets/、runtime/、用户设置等）
MANAGED_FILES = frozenset({
    "rvc_studio_qt.py",
    "rvc_engine.py",
    "rvc_studio.ico",
    "run.bat",
    "go-rvc-studio-qt-safe.bat",
    "tools/fast_rtrvc.py",
    "tools/fx_rack.py",
    "tools/fx_rack_widget.py",
    "tools/gtcrn_denoiser.py",
    "tools/cuda_graph.py",
    "tools/file_io.py",
    "tools/calibrator.py",
    "tools/calib_dialog.py",
    "tools/offline_dialog.py",
    "tools/launcher.py",
    "tools/updater.py",
    "tools/denoise/gtcrn_simple.onnx",
    "tools/denoise/LICENSE_GTCRN.txt",
})
MANAGED_DIR_PREFIXES = ("tools/torchgate/",)
_FORBIDDEN_PREFIXES = ("infer/", "configs/", "assets/", "runtime/", "logs/", "backups/")
REQUIRED_CORE_FILES = ("rvc_studio_qt.py", "rvc_engine.py")
MAX_BACKUPS = 5


def parse_version(tag):
    """解析语义化版本标签（如 v3.0.12 -> (3, 0, 12)），确保 v3.0.10 > v3.0.9。"""
    nums = [int(x) for x in re.findall(r"\d+", str(tag or ""))]
    return tuple(nums) if nums else (0,)


def is_newer(remote_tag, local_tag=APP_VERSION):
    return parse_version(remote_tag) > parse_version(local_tag)


def _is_safe_relpath(rel_posix):
    if not rel_posix or rel_posix.startswith("/") or rel_posix.startswith("\\"):
        return None
    norm = posixpath.normpath(rel_posix.replace("\\", "/"))
    if norm in (".", "..") or norm.startswith("../") or norm.startswith("/"):
        return None
    low = norm.lower()
    for pref in _FORBIDDEN_PREFIXES:
        if low.startswith(pref):
            return None
    return norm


def _parse_remote_managed_files(zf):
    """安全解析下载归档内新版 tools/updater.py 的 MANAGED_FILES，解决老版更新器漏拷新版新增模块的鸡生蛋问题。"""
    extra = set()
    for info in zf.infolist():
        if info.is_dir():
            continue
        parts = info.filename.replace("\\", "/").split("/", 1)
        rel = parts[1] if len(parts) == 2 else parts[0]
        if rel != "tools/updater.py":
            continue
        try:
            src = zf.read(info).decode("utf-8", errors="ignore")
            tree = ast.parse(src)
            for node in tree.body:
                if not isinstance(node, ast.Assign):
                    continue
                if not any(isinstance(t, ast.Name) and t.id == "MANAGED_FILES" for t in node.targets):
                    continue
                val = node.value
                if isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id in ("frozenset", "set") and val.args:
                    val = val.args[0]
                items = ast.literal_eval(val)
                if isinstance(items, (set, frozenset, list, tuple)):
                    for item in items:
                        norm = _is_safe_relpath(str(item))
                        if norm is not None:
                            extra.add(norm)
        except Exception:
            pass
        break
    return frozenset(extra)


def is_managed_relpath(rel_posix, extra_files=None):
    """判断归档内相对路径（POSIX 斜杠）是否位于严格白名单内，杜绝 Zip-Slip 路径穿越。"""
    norm = _is_safe_relpath(rel_posix)
    if norm is None:
        return False
    if norm in MANAGED_FILES or (extra_files and norm in extra_files):
        return True
    for pref in MANAGED_DIR_PREFIXES:
        if norm.startswith(pref) and norm.endswith(".py"):
            return True
    return False


def _build_url(raw_url, mirror_prefix=""):
    pref = (mirror_prefix or "").strip()
    if not pref:
        return raw_url
    if not pref.endswith("/"):
        pref += "/"
    return pref + raw_url


def _http_get_bytes(url, timeout=10.0, accept=None):
    headers = {"User-Agent": "RVC-Studio/%s" % APP_VERSION}
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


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
        tag = href.rstrip("/").split("/")[-1] if "/tag/" in href else ""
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
            body = re.sub(r"<[^>]+>", "", content_el.text).strip()
        items.append({
            "tag": tag,
            "name": (title_el.text or tag).strip() if title_el is not None else tag,
            "published_at": ((upd_el.text or "")[:10]) if upd_el is not None else "",
            "body": body,
            "html_url": href or ("%s/tag/%s" % (RELEASES_WEB_URL, tag)),
            "zip_url": archive_url_for_tag(tag),
            "prerelease": False,
        })
    items.sort(key=lambda r: parse_version(r["tag"]), reverse=True)
    return items


def fetch_releases(mirror_prefix="", timeout=10.0):
    """拉取 GitHub 已发布版本列表（按语义版本号降序）；优先 API，失败自动回退 Atom Feed。"""
    last_err = None
    try:
        raw = _http_get_bytes(RELEASES_API, timeout=timeout, accept="application/vnd.github+json")
        data = json.loads(raw.decode("utf-8"))
        if isinstance(data, list):
            items = []
            for r in data:
                if r.get("draft"):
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
                    "prerelease": bool(r.get("prerelease", False)),
                })
            items.sort(key=lambda r: parse_version(r["tag"]), reverse=True)
            if items:
                return items
    except Exception as exc:
        last_err = exc
    try:
        items = _fetch_releases_atom(mirror_prefix=mirror_prefix, timeout=timeout)
        if items:
            return items
    except Exception as exc:
        last_err = exc
    raise RuntimeError("拉取版本列表失败：%s" % (last_err or "无可用发布记录"))


def _download_file(url, dest_path, timeout=25.0, on_progress=None):
    req = urllib.request.Request(url, headers={"User-Agent": "RVC-Studio/%s" % APP_VERSION})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        with open(dest_path, "wb") as f:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if on_progress is not None:
                    on_progress(done, total)
    return done


def _extract_and_validate_zip(zip_path, stage_dir):
    """提取本地+远端新版白名单内文件至 stage_dir，校验核心文件并对所有 .py 做语法预编译检查。"""
    extracted = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        extra_files = _parse_remote_managed_files(zf)
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = info.filename.replace("\\", "/").split("/", 1)
            rel = parts[1] if len(parts) == 2 else parts[0]
            if not is_managed_relpath(rel, extra_files=extra_files):
                continue
            norm = posixpath.normpath(rel.replace("\\", "/"))
            out_path = os.path.join(stage_dir, *norm.split("/"))
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(norm)
    for req in REQUIRED_CORE_FILES:
        if req not in extracted:
            raise RuntimeError("更新包缺少核心文件：%s" % req)
    for norm in extracted:
        if norm.endswith(".py"):
            fp = os.path.join(stage_dir, *norm.split("/"))
            py_compile.compile(fp, doraise=True)
    return sorted(extracted), extra_files


def _iter_existing_managed(install_dir):
    """列举安装目录中当前已存在的受控白名单文件（相对 POSIX 路径）。"""
    found = []
    for rel in sorted(MANAGED_FILES):
        fp = os.path.join(install_dir, *rel.split("/"))
        if os.path.isfile(fp):
            found.append(rel)
    for pref in MANAGED_DIR_PREFIXES:
        dpath = os.path.join(install_dir, *pref.rstrip("/").split("/"))
        if os.path.isdir(dpath):
            for root, _dirs, files in os.walk(dpath):
                for fn in files:
                    if not fn.endswith(".py"):
                        continue
                    full = os.path.join(root, fn)
                    rel = os.path.relpath(full, install_dir).replace("\\", "/")
                    if is_managed_relpath(rel):
                        found.append(rel)
    return sorted(set(found))


def _prune_backups(backups_root, keep=MAX_BACKUPS):
    if not os.path.isdir(backups_root):
        return
    dirs = [
        d for d in os.listdir(backups_root)
        if os.path.isdir(os.path.join(backups_root, d))
    ]
    dirs.sort(reverse=True)
    for old in dirs[keep:]:
        shutil.rmtree(os.path.join(backups_root, old), ignore_errors=True)


def create_backup(install_dir, current_version=APP_VERSION, target_version=""):
    """把当前受控文件备份到 <install_dir>/backups/<ts>_<ver>/ 并自动保留最近 5 份。"""
    backups_root = os.path.join(install_dir, "backups")
    os.makedirs(backups_root, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_ver = re.sub(r"[^0-9A-Za-z._-]", "_", str(current_version or "unknown"))
    name = "%s_%s" % (ts, safe_ver)
    bdir = os.path.join(backups_root, name)
    os.makedirs(bdir, exist_ok=True)
    files = _iter_existing_managed(install_dir)
    for rel in files:
        src = os.path.join(install_dir, *rel.split("/"))
        dst = os.path.join(bdir, *rel.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    meta = {
        "name": name,
        "version": str(current_version or ""),
        "target_version": str(target_version or ""),
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "files": files,
    }
    with open(os.path.join(bdir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    _prune_backups(backups_root)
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


def _apply_tree_atomically(src_root, rel_files, install_dir, extra_files=None):
    """按白名单逐文件原子替换（写 .upd_tmp 后 os.replace），避免半写损坏。"""
    applied = []
    for rel in rel_files:
        if not is_managed_relpath(rel, extra_files=extra_files):
            continue
        src = os.path.join(src_root, *rel.split("/"))
        if not os.path.isfile(src):
            continue
        dst = os.path.join(install_dir, *rel.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".upd_tmp"
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        applied.append(rel)
    return applied


def install_release(
    tag, install_dir, current_version=APP_VERSION, mirror_prefix="",
    zip_url=None, timeout=25.0, on_progress=None, on_stage=None,
):
    """下载指定版本归档、校验语法、自动备份当前版并原子覆盖安装；出错自动回滚。"""
    raw_url = zip_url or archive_url_for_tag(tag)
    urls = []
    if (mirror_prefix or "").strip():
        urls.append(_build_url(raw_url, mirror_prefix))
    urls.append(raw_url)
    with tempfile.TemporaryDirectory(prefix="rvc_upd_") as td:
        zip_path = os.path.join(td, "release.zip")
        stage_dir = os.path.join(td, "stage")
        os.makedirs(stage_dir, exist_ok=True)
        if on_stage:
            on_stage("正在下载 %s …" % tag)
        last_err = None
        for u in urls:
            try:
                _download_file(u, zip_path, timeout=timeout, on_progress=on_progress)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise RuntimeError("下载更新包失败：%s" % last_err)
        if on_stage:
            on_stage("正在校验更新包完整性与语法…")
        rel_files, extra_files = _extract_and_validate_zip(zip_path, stage_dir)
        if on_stage:
            on_stage("正在备份当前版本并应用更新…")
        bdir, bmeta = create_backup(install_dir, current_version=current_version, target_version=tag)
        try:
            applied = _apply_tree_atomically(stage_dir, rel_files, install_dir, extra_files=extra_files)
        except Exception as exc:
            try:
                _apply_tree_atomically(bdir, bmeta.get("files", []), install_dir, extra_files=extra_files)
            except Exception:
                pass
            raise RuntimeError("应用更新失败（已自动回滚至备份）：%s" % exc)
    return {"tag": tag, "applied": applied, "backup_name": bmeta["name"]}


def restore_backup(install_dir, backup_name, current_version=APP_VERSION):
    """从本地 backups/<backup_name> 校验并原子恢复指定历史备份。"""
    bdir = os.path.join(install_dir, "backups", str(backup_name or ""))
    meta_path = os.path.join(bdir, "meta.json")
    if not os.path.isfile(meta_path):
        raise RuntimeError("未找到备份元数据：%s" % backup_name)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    files = [rel for rel in (meta.get("files") or []) if is_managed_relpath(rel)]
    for req in REQUIRED_CORE_FILES:
        if req not in files or not os.path.isfile(os.path.join(bdir, *req.split("/"))):
            raise RuntimeError("备份缺少核心文件：%s" % req)
    for rel in files:
        if rel.endswith(".py"):
            py_compile.compile(os.path.join(bdir, *rel.split("/")), doraise=True)
    applied = _apply_tree_atomically(bdir, files, install_dir)
    return {"version": meta.get("version", ""), "applied": applied, "backup_name": backup_name}
