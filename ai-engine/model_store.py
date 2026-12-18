"""Finds the engine's model weight files at startup.

The trained weights (.pth files) are not kept in the git repository. For each file the engine needs it looks:

1. in the model folder: SAUTI_MODEL_DIR if set (a local folder, e.g. for development or a mounted disk),
   otherwise the engine folder itself (ai-engine/), where a developer can simply drop the files;
2. if the file is not there and SAUTI_MODEL_URL is set, it downloads
   SAUTI_MODEL_URL + "/" + <file name> into the model folder, sending "Authorization: Bearer $SAUTI_MODEL_TOKEN"
   when a token is set, and checks the download's SHA-256 against models.json before keeping it.

A private Hugging Face model repository works directly:
    SAUTI_MODEL_URL=https://huggingface.co/<user>/<repo>/resolve/main
    SAUTI_MODEL_TOKEN=<a read-only Hugging Face access token>
Any private storage that serves the files at <base URL>/<file name> (with or without a bearer token) works too.

A missing file is an error at startup, never a silent fallback: the engine must not answer without its model.
"""
import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(ENGINE_DIR, "models.json")


class ModelFileMissing(RuntimeError):
    pass


def model_dir():
    return os.environ.get("SAUTI_MODEL_DIR") or ENGINE_DIR


def manifest():
    """{file name: {"sha256": ..., "bytes": ...}} for the shipped weight files."""
    with open(MANIFEST_PATH, encoding="utf-8") as fh:
        return json.load(fh)["files"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _DropAuthOnHostChange(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but never send the access token to another host (e.g. a storage CDN's signed URL)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


def _download(url, token, dest, expected_sha256, attempts=3, timeout=60):
    opener = urllib.request.build_opener(_DropAuthOnHostChange)
    folder = os.path.dirname(dest)
    os.makedirs(folder, exist_ok=True)
    last_error = None
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(url, headers={"User-Agent": "sauti-ai-engine"})
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        fd, tmp = tempfile.mkstemp(prefix=".download-", dir=folder)
        try:
            with os.fdopen(fd, "wb") as out, opener.open(req, timeout=timeout) as resp:
                for chunk in iter(lambda: resp.read(1 << 20), b""):
                    out.write(chunk)
            got = sha256(tmp)
            if expected_sha256 and got != expected_sha256:
                raise ModelFileMissing(f"Downloaded {os.path.basename(dest)} does not match models.json "
                                       f"(sha256 {got[:12]}... expected {expected_sha256[:12]}...).")
            os.chmod(tmp, 0o644)  # mkstemp makes it owner-only; other local users of the engine may read it
            os.replace(tmp, dest)
            return dest
        except urllib.error.HTTPError as e:
            last_error = e
            if e.code in (401, 403, 404):  # wrong token, no access or wrong address: retrying will not help
                break
        except (urllib.error.URLError, OSError) as e:
            last_error = e
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        if attempt < attempts:
            time.sleep(2 * attempt)
    if isinstance(last_error, urllib.error.HTTPError) and last_error.code in (401, 403):
        hint = "check SAUTI_MODEL_TOKEN (it must be able to read the private model store)"
    elif isinstance(last_error, urllib.error.HTTPError) and last_error.code == 404:
        hint = "check SAUTI_MODEL_URL and that the file was uploaded under this exact name"
    else:
        hint = "check the network and SAUTI_MODEL_URL"
    raise ModelFileMissing(f"Could not download {os.path.basename(dest)} from the model store ({last_error}); {hint}.")


def fetch(name):
    """Local path of model file `name`, downloading it from the private model store if needed."""
    if os.path.basename(name) != name or name in ("", ".", ".."):
        raise ValueError(f"Model file name must be a plain file name, got {name!r}")
    path = os.path.join(model_dir(), name)
    if os.path.exists(path):
        return path
    base = os.environ.get("SAUTI_MODEL_URL", "").strip()
    if not base:
        raise ModelFileMissing(
            f"Model file {name} not found in {model_dir()}. The weights are not in the git repository: put the "
            f"file there (or point SAUTI_MODEL_DIR at a folder that has it), or set SAUTI_MODEL_URL "
            f"(and SAUTI_MODEL_TOKEN) to download it from the private model store.")
    expected = manifest().get(name, {}).get("sha256")
    if not expected:
        raise ModelFileMissing(f"{name} is not listed in models.json, so a download cannot be checked. Add its "
                               f"sha256 to models.json or put the file in {model_dir()}.")
    url = base.rstrip("/") + "/" + urllib.parse.quote(name)
    print(f"⬇️  Downloading {name} from the model store...")
    return _download(url, os.environ.get("SAUTI_MODEL_TOKEN", "").strip(), path, expected)
