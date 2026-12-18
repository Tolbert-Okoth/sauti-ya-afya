"""model_store: weights are found locally or downloaded from a private store and checked against models.json."""
import hashlib
import http.server
import json
import os
import sys
import threading

import pytest

ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENGINE_DIR)

import model_store  # noqa: E402

PAYLOAD = b"fake weights " * 1000
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()
TOKEN = "secret-token"


class _Handler(http.server.BaseHTTPRequestHandler):
    seen = []  # (path, Authorization header) per request

    def log_message(self, *args):
        pass

    def do_GET(self):
        auth = self.headers.get("Authorization")
        _Handler.seen.append((self.path, auth))
        if self.path.startswith("/cdn/"):  # a signed URL on "another host": must not receive the token
            self._send(200, PAYLOAD)
        elif self.path.startswith("/repo/redirect/"):
            if auth != f"Bearer {TOKEN}":
                return self._send(401, b"no")
            other = f"http://localhost:{self.server.server_port}/cdn/x"
            self.send_response(302)
            self.send_header("Location", other)
            self.end_headers()
        elif self.path.startswith("/repo/"):
            if auth != f"Bearer {TOKEN}":
                return self._send(401, b"no")
            name = self.path.rsplit("/", 1)[-1]
            self._send(200, b"wrong bytes" if name == "bad.pth" else PAYLOAD)
        else:
            self._send(404, b"missing")

    def _send(self, code, body):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    _Handler.seen = []
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture
def store(tmp_path, monkeypatch):
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps({"files": {n: {"sha256": PAYLOAD_SHA, "bytes": len(PAYLOAD)}
                                              for n in ("good.pth", "bad.pth", "x.pth")}}))
    monkeypatch.setattr(model_store, "MANIFEST_PATH", str(manifest))
    models = tmp_path / "models"
    monkeypatch.setenv("SAUTI_MODEL_DIR", str(models))
    monkeypatch.delenv("SAUTI_MODEL_URL", raising=False)
    monkeypatch.delenv("SAUTI_MODEL_TOKEN", raising=False)
    monkeypatch.setattr(model_store.time, "sleep", lambda s: None)
    return models


def test_local_file_is_used_without_any_download(store):
    store.mkdir()
    (store / "good.pth").write_bytes(b"local")
    assert model_store.fetch("good.pth") == str(store / "good.pth")


def test_missing_file_without_store_fails_loudly(store):
    with pytest.raises(model_store.ModelFileMissing, match="not in the git repository"):
        model_store.fetch("good.pth")


def test_download_with_token_is_checked_and_kept(store, server, monkeypatch):
    monkeypatch.setenv("SAUTI_MODEL_URL", server + "/repo/")
    monkeypatch.setenv("SAUTI_MODEL_TOKEN", TOKEN)
    path = model_store.fetch("good.pth")
    assert open(path, "rb").read() == PAYLOAD
    assert _Handler.seen == [("/repo/good.pth", f"Bearer {TOKEN}")]
    model_store.fetch("good.pth")  # second start: already on disk, no new request
    assert len(_Handler.seen) == 1


def test_wrong_bytes_are_rejected_and_not_kept(store, server, monkeypatch):
    monkeypatch.setenv("SAUTI_MODEL_URL", server + "/repo")
    monkeypatch.setenv("SAUTI_MODEL_TOKEN", TOKEN)
    with pytest.raises(model_store.ModelFileMissing):
        model_store.fetch("bad.pth")
    assert not (store / "bad.pth").exists()
    assert [f for f in os.listdir(store) if f.startswith(".download-")] == []


def test_bad_token_says_so(store, server, monkeypatch):
    monkeypatch.setenv("SAUTI_MODEL_URL", server + "/repo")
    monkeypatch.setenv("SAUTI_MODEL_TOKEN", "wrong")
    with pytest.raises(model_store.ModelFileMissing, match="SAUTI_MODEL_TOKEN"):
        model_store.fetch("good.pth")
    assert len(_Handler.seen) == 1  # 401 is not retried


def test_token_is_not_sent_to_another_host_after_a_redirect(store, server, monkeypatch):
    monkeypatch.setenv("SAUTI_MODEL_URL", server + "/repo/redirect")
    monkeypatch.setenv("SAUTI_MODEL_TOKEN", TOKEN)
    model_store.fetch("x.pth")
    assert _Handler.seen == [("/repo/redirect/x.pth", f"Bearer {TOKEN}"), ("/cdn/x", None)]


def test_unlisted_file_is_not_downloaded(store, server, monkeypatch):
    monkeypatch.setenv("SAUTI_MODEL_URL", server + "/repo")
    with pytest.raises(model_store.ModelFileMissing, match="not listed in models.json"):
        model_store.fetch("other.pth")
    assert _Handler.seen == []


def test_names_with_paths_are_refused(store):
    with pytest.raises(ValueError):
        model_store.fetch("../secrets.pth")


def test_manifest_matches_the_calibrations():
    files = model_store.manifest()
    for cal_file, model in (("sauti_mobilenet_v8.calibration.json", "sauti_mobilenet_v8.pth"),
                            ("sauti_mobilenet_v7.calibration.json", "sauti_mobilenet_v7.pth")):
        with open(os.path.join(ENGINE_DIR, cal_file), encoding="utf-8") as fh:
            assert json.load(fh)["model_sha256"] == files[model]["sha256"]
    assert "sauti_cough_v1.pth" in files
