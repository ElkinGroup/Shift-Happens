"""scripts/setup_nmrnet.py keeps each NMRNet checkpoint without its optimizer state, the two thirds of its bytes that
prediction never reads, and fetches those trimmed files from the release of the repository of updates when it can."""
import argparse
import hashlib
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "setup_nmrnet.py"


def setup_module_by_path():
    spec = importlib.util.spec_from_file_location("setup_nmrnet_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_model_only_file_keeps_args_and_every_model_tensor_and_drops_the_optimizer(tmp_path):
    torch = pytest.importorskip("torch")
    setup = setup_module_by_path()
    weights = {"encoder.weight": torch.randn(8, 4), "head.bias": torch.randn(3)}
    full = {"args": argparse.Namespace(selected_atom="H", arch="unimat"), "model": weights,
            "last_optimizer_state": {"state": {0: {"exp_avg": torch.randn(8, 4), "exp_avg_sq": torch.randn(8, 4)}}},
            "extra_state": {"val_loss": 0.1}}
    checkpoint, model = tmp_path / "H-checkpoint_best.pt", tmp_path / "H-model.pt"
    torch.save(full, checkpoint)
    assert setup.model_only(checkpoint, model)
    kept = torch.load(model, map_location="cpu", weights_only=False)
    assert set(kept) == {"args", "model"} and vars(kept["args"]) == vars(full["args"])
    assert list(kept["model"]) == list(weights) and all(torch.equal(kept["model"][k], weights[k]) for k in weights)
    assert model.stat().st_size < checkpoint.stat().st_size and not (tmp_path / "H-model.pt.new").exists()


@pytest.fixture
def release(monkeypatch):
    """A stand-in for the release's API: the tag lists two assets, each redirects to a download that honours byte
    ranges; what each request carried is kept."""
    files = {"H-model.pt": b"H" * 3000, "mol_dict.txt": b"[PAD]\n[CLS]\n"}
    seen = []

    class Stand(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            base = f"http://127.0.0.1:{self.server.server_port}"
            seen.append((self.path, dict(self.headers)))
            if self.path.endswith(f"/releases/tags/{setup.MODELS_TAG}"):
                body = json.dumps({"assets": [{"name": n, "url": f"{base}/repos/o/r/releases/assets/{i}", "size": len(d)}
                                              for i, (n, d) in enumerate(files.items())]}).encode()
                self.send_response(200)
            elif "/releases/assets/" in self.path:
                self.send_response(302)
                self.send_header("Location", f"{base}/signed/{self.path.rsplit('/', 1)[1]}")
                self.end_headers()
                return
            else:
                data = list(files.values())[int(self.path.rsplit("/", 1)[1])]
                start = int(self.headers.get("Range", "bytes=0-")[6:].split("-")[0])
                body = data[start:]
                self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    setup = setup_module_by_path()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stand)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(setup, "RELEASES", f"http://127.0.0.1:{server.server_port}/repos/o/r/releases")
    monkeypatch.setattr(setup, "RELEASE_SHA256", {n: hashlib.sha256(d).hexdigest() for n, d in files.items()})
    yield setup, files, seen
    server.shutdown()


def test_the_trimmed_models_come_from_the_release_resumed_checked_and_without_the_token_on_the_redirect(release, tmp_path):
    setup, files, seen = release
    scratch = tmp_path / "downloads"
    scratch.mkdir()
    (scratch / "H-model.pt.release-download").write_bytes(files["H-model.pt"][:1000])    # a run broken off earlier
    targets = {name: tmp_path / name for name in files}
    assert setup.fetch_release_models("github_pat_" + "x" * 30, targets, scratch)
    assert all(targets[name].read_bytes() == data for name, data in files.items())
    resumed = [headers for path, headers in seen if path == "/signed/0"]
    assert resumed[0].get("Range") == "bytes=1000-"
    assert all("Authorization" not in headers for path, headers in seen if path.startswith("/signed/"))
    assert all(headers.get("Authorization", "").startswith("Bearer ") for path, headers in seen if "/releases/" in path)


def test_a_file_that_differs_from_its_pin_is_not_kept_and_zenodo_remains_the_route(release, tmp_path, monkeypatch):
    setup, files, seen = release
    monkeypatch.setitem(setup.RELEASE_SHA256, "H-model.pt", "0" * 64)
    targets = {name: tmp_path / name for name in files}
    assert not setup.fetch_release_models("github_pat_" + "x" * 30, targets, tmp_path / "downloads")
    assert not targets["H-model.pt"].exists()
