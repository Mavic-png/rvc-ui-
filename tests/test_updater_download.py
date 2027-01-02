"""Updater transport tests. No desktop, audio, network or third-party packages required."""
import hashlib
import http.client
import io
import json
from pathlib import Path
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch
import urllib.error
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import updater

TAG = "v3.2.7"
DIRECT = updater.archive_url_for_tag(TAG)
CODELOAD = "https://codeload.github.com/Mavic-png/rvc-ui-/zip/refs/tags/v3.2.7"
ASSET = "RVCStudio-v3.2.7-Windows.zip"
WINDOWS = updater.RELEASES_WEB_URL + "/download/" + TAG + "/" + ASSET
MIRROR = "https://gh-proxy.com/" + WINDOWS


def package(code="voice = 2", tag=TAG, extra=False):
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as z:
        z.writestr("rvc_studio_qt.py", "window = 2")
        z.writestr("rvc_engine.py", code)
        z.writestr("tools/updater.py", "APP_VERSION = %r" % tag)
        z.writestr("assets/weights/test.pth", "must be ignored")
        if extra:
            z.writestr("audio_diagnostics.py", "partial = True")
    return raw.getvalue()


class Response(io.BytesIO):
    def __init__(self, body, length=None, url=DIRECT):
        super().__init__(body)
        self.url = url
        self.headers = {"Content-Length": str(len(body) if length is None else length)}

    def geturl(self):
        return self.url


class TestDownload(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "rvc_studio_qt.py").write_bytes(b"window = 1")
        self.engine = self.root / "rvc_engine.py"
        self.engine.write_text("voice = 1", encoding="utf8")
        self.model = self.root / "assets/weights/test.pth"
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(b"original")
        self.stages = []
        self.good = package()
        self.open = self.mock(updater.urllib.request, "urlopen")
        self.sleep = self.mock(updater.time, "sleep")

    def mock(self, obj, name, **options):
        patcher = patch.object(obj, name, **options)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def install(self, **kwargs):
        return updater.install_release(TAG, str(self.root), on_stage=self.stages.append, **kwargs)

    def urls(self):
        return [call.args[0].full_url for call in self.open.call_args_list]

    def metadata(self, data, tag=TAG):
        data = json.dumps({"tag_name": tag, "assets": [{
            "state": "uploaded", "name": ASSET, "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
        }]}).encode()
        return Response(data, url="https://api.github.com/repos/Mavic-png/rvc-ui-/releases/tags/" + TAG)

    def unchanged(self):
        self.assertEqual(self.engine.read_bytes(), b"voice = 1")
        self.assertEqual(self.model.read_bytes(), b"original")
        self.assertFalse((self.root / "backups").exists())

    def test_no_failure_no_extra_requests(self):
        self.open.return_value = Response(self.good)
        result = self.install()
        self.assertEqual(self.urls(), [DIRECT])
        self.sleep.assert_not_called()
        self.assertEqual(self.model.read_bytes(), b"original")
        self.assertEqual(self.engine.read_bytes(), b"voice = 2")
        updater.restore_backup(self.root, result["backup_name"])
        self.assertEqual(self.engine.read_bytes(), b"voice = 1")

    def test_remote_disconnect_retries_once_then_codeload(self):
        error = http.client.RemoteDisconnected("Remote end closed connection without response")
        self.open.side_effect = [error, error, Response(self.good)]
        self.install(zip_url=DIRECT)
        self.assertEqual(self.urls(), [DIRECT, DIRECT, CODELOAD])
        self.sleep.assert_called_once()
        self.assertTrue(any("重试" in s for s in self.stages))
        self.assertTrue(any("切换" in s for s in self.stages))
        self.assertEqual(len(list((self.root / "backups").iterdir())), 1)

    def test_truncated_then_complete_and_progress(self):
        self.open.side_effect = [Response(self.good[:44], len(self.good)), Response(self.good)]
        progress = []
        self.install(on_progress=lambda n, total: progress.append((n, total)))
        self.assertEqual(self.urls(), [DIRECT, DIRECT])
        self.assertEqual(progress[-1], (len(self.good), len(self.good)))

    def test_configured_mirror_then_github_no_leftover_files(self):
        self.open.side_effect = [Response(package("if :", extra=True)), Response(self.good)]
        self.install(mirror_prefix="my-mirror.example")
        self.assertEqual(self.urls(), ["https://my-mirror.example/" + DIRECT, DIRECT])
        self.assertFalse((self.root / "audio_diagnostics.py").exists())
        self.sleep.assert_not_called()

    def test_timeout_then_bad_page_then_windows_asset(self):
        self.open.side_effect = [TimeoutError(), TimeoutError(), Response(b"<html>oops"), Response(self.good)]
        self.install()
        self.assertEqual(self.urls(), [DIRECT, DIRECT, CODELOAD, WINDOWS])

    def test_no_repeated_404_and_no_overwrite_until_mirror_matches(self):
        error = urllib.error.HTTPError(DIRECT, 404, "Not found", {}, None)
        self.open.side_effect = [error, error, error, self.metadata(self.good), Response(self.good)]
        self.install()
        self.sleep.assert_not_called()
        self.assertEqual(self.urls()[:3], [DIRECT, CODELOAD, WINDOWS])
        self.assertEqual(self.urls()[3], "https://api.github.com/repos/Mavic-png/rvc-ui-/releases/tags/" + TAG)
        self.assertEqual(self.urls()[-1], MIRROR)
        self.assertEqual(self.model.read_bytes(), b"original")

    def test_wrong_digest_rejected_before_extraction(self):
        missing = urllib.error.HTTPError(DIRECT, 404, "Not found", {}, None)
        self.open.side_effect = [missing] * 3 + [self.metadata(self.good), Response(package("voice = 3"))]
        extract = self.mock(updater, "_extract_and_validate_zip")
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            self.install()
        extract.assert_not_called()
        self.unchanged()

    def test_no_third_party_download_if_metadata_missing_or_wrong_release(self):
        self.open.side_effect = [Response(b"bad") for _ in range(3)] + [self.metadata(self.good, "v3.2.6")]
        with self.assertRaisesRegex(RuntimeError, "校验"):
            self.install()
        self.assertNotIn(MIRROR, self.urls())
        self.unchanged()

    def test_cancel_during_delay(self):
        cancel = Event()
        self.open.side_effect = TimeoutError("timeout")
        with patch.object(cancel, "wait", side_effect=lambda _: cancel.set()) as wait:
            with self.assertRaisesRegex(RuntimeError, "取消"):
                self.install(cancel_event=cancel)
            wait.assert_called_once()
        self.assertEqual(self.urls(), [DIRECT])
        self.unchanged()

    def test_cancel_mid_stream(self):
        self.open.return_value = Response(self.good)
        cancel = Event()
        with self.assertRaisesRegex(RuntimeError, "取消"):
            self.install(cancel_event=cancel, on_progress=lambda *_: cancel.set())
        self.assertEqual(self.urls(), [DIRECT])
        self.unchanged()

    def test_cache_cannot_install_different_version(self):
        self.open.side_effect = [Response(package("voice = 3", "v3.2.6")), Response(self.good)]
        self.install(mirror_prefix="my-mirror.example")
        self.assertEqual(self.urls(), ["https://my-mirror.example/" + DIRECT, DIRECT])
        self.assertEqual(self.engine.read_bytes(), b"voice = 2")

    def test_transient_http_status_then_success(self):
        self.open.side_effect = [urllib.error.HTTPError(DIRECT, 503, "busy", None, None), Response(self.good)]
        self.install()
        self.assertEqual(self.urls(), [DIRECT, DIRECT])

    def test_cancel_before_backup(self):
        self.open.return_value = Response(self.good)
        cancel = Event()
        with self.assertRaisesRegex(RuntimeError, "取消"):
            updater.install_release(TAG, self.root, cancel_event=cancel,
                                    on_stage=lambda msg: cancel.set() if "正在备份" in msg else None)
        self.unchanged()

    def test_explicit_other_url_never_sent_to_auto_mirror(self):
        custom = "https://downloads.example/client.zip?test=1"
        self.open.side_effect = ConnectionResetError("closed")
        with self.assertRaisesRegex(RuntimeError, "下载或校验更新包失败"):
            self.install(zip_url=custom)
        self.assertEqual(self.urls(), [custom, custom])
        self.unchanged()

    def test_permanent_failure_bounded_and_installation_untouched(self):
        self.open.side_effect = urllib.error.URLError("disconnected")
        with self.assertRaisesRegex(RuntimeError, "未改动当前版本"):
            self.install(mirror_prefix="http://invalid.example")
        self.assertEqual(self.urls()[:4], [DIRECT, DIRECT, CODELOAD, WINDOWS])
        self.assertEqual(len(self.urls()), 5)
        self.unchanged()

    def test_local_write_error_does_not_redownload(self):
        self.open.return_value = Response(self.good)
        self.mock(updater, "_extract_and_validate_zip", side_effect=PermissionError("read only"))
        with self.assertRaises(PermissionError):
            self.install()
        self.assertEqual(self.urls(), [DIRECT])
        self.unchanged()

    def test_refuse_http_redirect_and_oversized_zip(self):
        self.open.side_effect = [Response(self.good, url="http://example.invalid/"),
                                 Response(self.good, updater.MAX_ZIP_BYTES + 1), Response(self.good)]
        self.install()
        self.assertEqual(self.urls(), [DIRECT, CODELOAD, WINDOWS])


if __name__ == "__main__":
    unittest.main()
