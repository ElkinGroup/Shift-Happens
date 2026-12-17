"""The nmrshiftdb2 bridge ships compiled (scripts/bridge/<set>/), pinned with the source it was compiled from, so the
kits fetch a Java runtime alone instead of a JDK used only to compile one class."""
import hashlib
import importlib.util
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def setup_module():
    spec = importlib.util.spec_from_file_location("setup_shiftdb_under_test", SCRIPTS / "setup_shiftdb.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_shipped_classes_are_the_pinned_ones_compiled_from_the_current_source():
    """A changed ShiftdbBridge.java needs its classes compiled again with each JDK and their pins updated (the setup
    script would otherwise fetch a JDK and compile, which works but downloads 107 MB on Windows, 186 MB on a Mac)."""
    setup = setup_module()
    source = (SCRIPTS / "ShiftdbBridge.java").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(source).hexdigest() == setup.BRIDGE_SOURCE
    shipped = {path.relative_to(SCRIPTS / "bridge").as_posix() for path in (SCRIPTS / "bridge").rglob("*.class")}
    assert shipped == {f"{group}/{name}" for group, classes in setup.BRIDGE_CLASSES.items() for name in classes}
    for group, classes in setup.BRIDGE_CLASSES.items():
        for name, checksum in classes.items():
            assert hashlib.sha256((SCRIPTS / "bridge" / group / name).read_bytes()).hexdigest() == checksum
    assert {java["classes"] for java in setup.JAVA.values()} == set(setup.BRIDGE_CLASSES)
    assert all("jre" in java or isinstance(java["runtime"], tuple) for java in setup.JAVA.values())   # a runtime alone


def test_a_broken_download_goes_on_from_where_it_stopped_and_a_wrong_file_is_fetched_again(tmp_path, monkeypatch):
    """Download rules: setup_csp5.py and setup_shiftdb.py fetch alike (resume by byte range,
    waits that grow, the pinned hash checked)."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    data = bytes(range(256)) * 400
    ranges = []

    class Stand(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            start = int(self.headers.get("Range", "bytes=0-")[6:].split("-")[0])
            ranges.append(start)
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            # The first answer breaks off half-way, as a dropped connection does.
            self.wfile.write(data[start:len(data) // 2] if len(ranges) == 1 else data[start:])

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stand)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for name in ("setup_shiftdb.py", "setup_csp5.py"):
            spec = importlib.util.spec_from_file_location(f"{name}_fetch", SCRIPTS / name)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            monkeypatch.setattr(module, "WAITS", (0, 0, 0, 0, 0))
            ranges.clear()
            target = tmp_path / name / "file.bin"
            module.fetch(f"http://127.0.0.1:{server.server_port}/file.bin", target, hashlib.sha256(data).hexdigest())
            assert target.read_bytes() == data and ranges == [0, len(data) // 2]
            assert not target.with_name("file.bin.download").exists()
            target.unlink()
            target.with_name("file.bin.download").write_bytes(b"x" * 10)     # a partial file with other bytes
            ranges.clear()
            module.fetch(f"http://127.0.0.1:{server.server_port}/file.bin", target, hashlib.sha256(data).hexdigest())
            assert target.read_bytes() == data and ranges[-1] == 0
    finally:
        server.shutdown()
