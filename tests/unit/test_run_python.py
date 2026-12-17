"""run_python, the Analysis's own Python on copies of the spectra (consult_tools.run_python): what the code is given,
what comes back, and what stops it. Each call starts a real child interpreter."""
import time

import pytest

from reactionnmr import consult, consult_tools
from reactionnmr.example import unpack_example
from reactionnmr.store import Store


@pytest.fixture(scope="module")
def tarragon(tmp_path_factory):
    with Store(unpack_example(tmp_path_factory.mktemp("code") / "tarragon.rnmr", "tarragon")) as store:
        yield store


def run(store, code):
    return consult_tools.answer(store.path, "run_python", {"code": code}, consult_tools.MOST_DETAILED)


def test_the_code_reads_each_spectrum_with_the_noise_and_labels_the_other_tools_use(tarragon):
    data = consult.packet(tarragon)
    first = consult_tools._spectrum(data, "S1")
    x, y, noise, _ = consult_tools._trace(tarragon, first)
    maps = [spectrum for spectrum in data["spectra"] if len(spectrum["isotopes"]) == 2]
    said, failed = run(tarragon, "import json, numpy as np\n"
                                 "index = {s['label']: s for s in json.load(open('spectra.json'))['spectra']}\n"
                                 "print(repr(index['S1']['noise']), repr(float(np.load('S1.npy').max())), np.load('S1.x.npy')[0] < np.load('S1.x.npy')[-1])\n"
                                 "for s in index.values():\n"
                                 "    if len(s['isotopes']) == 2:\n"
                                 "        print(s['label'], np.load(s['label'] + '.npy').shape == (len(np.load(s['label'] + '.y.npy')), len(np.load(s['label'] + '.x.npy'))))\n")
    assert not failed, said
    lines = said.splitlines()
    assert lines[0].startswith("The code ran in ") and lines[1] == f"{noise!r} {float(y.max())!r} True"
    assert maps and lines[2:] == [f"{spectrum['label']} True" for spectrum in maps]   # data[y, x], y the F1 axis


def test_a_saved_figure_comes_back_as_a_picture(tarragon):
    consult_tools.take_picture()
    said, failed = run(tarragon, "import numpy as np, matplotlib.pyplot as plt\n"
                                 "plt.plot(np.load('S1.x.npy'), np.load('S1.npy'))\nplt.savefig('figure.png', dpi=60)\n")
    assert not failed and said.endswith("The picture saved as figure.png follows.") and consult_tools.take_picture()[:4] == b"\x89PNG"
    said, failed = run(tarragon, "print('no figure')")
    assert not failed and consult_tools.take_picture() is None and said.endswith("no figure")
    # a large figure is sent scaled down to MOST_SENT_PIXELS: it is read by every later request
    said, failed = run(tarragon, "import matplotlib.pyplot as plt\nplt.figure(figsize=(16, 18))\nplt.savefig('figure.png', dpi=70)\n")
    import io

    from PIL import Image
    width, height = Image.open(io.BytesIO(consult_tools.take_picture())).size
    assert not failed and width * height <= consult_tools.MOST_SENT_PIXELS and abs(width / height - 16 / 18) < .01
    assert consult_tools.fit_picture(b"not a picture") == b"not a picture"


def test_the_workspace_files_print_short_and_stay_whole(tmp_path, monkeypatch):
    """A printed signal table came to 63,000 characters on a crowded crude: printed, a row leaves out its empty fields
    and rounds its floats; read, it is the file's."""
    import json

    from reactionnmr import analysis_helper
    row = {"id": "H1", "c": 193.08109797641728, "h": 9.583655604138393, "cosy": [], "twin": None, "lines": [{"ppm": 7.123456789, "owner": None}]}
    (tmp_path / "ch_table.json").write_text(json.dumps({"rows": [row]}), encoding="utf-8")
    monkeypatch.setattr(analysis_helper, "FOLDER", tmp_path)
    analysis_helper._json.cache_clear()   # the files are read once per workspace's Python
    read = analysis_helper.ch_table()
    analysis_helper._json.cache_clear()
    assert str(read) == "{rows: [{id: H1, c: 193.0811, h: 9.5837, lines: [{ppm: 7.1235}]}]}"
    assert read["rows"][0] == row and json.loads(json.dumps(read)) == {"rows": [row]}


def test_a_loop_that_never_ends_is_stopped_at_the_limit(tarragon, monkeypatch):
    monkeypatch.setattr(consult_tools, "CODE_SECONDS", 3.)
    started = time.monotonic()
    said, failed = run(tarragon, "print('started', flush=True)\nwhile True:\n    pass\n")
    assert failed and said.startswith("run_python failed: the code was stopped at the limit of 3 s. Its variables are lost: the next call "
                                      "starts a fresh Python. Its last output:\nstarted")
    assert time.monotonic() - started < 30


def test_an_exception_s_traceback_is_the_error_and_the_key_is_not_in_the_child_s_environment(tarragon, monkeypatch):
    said, failed = run(tarragon, "x = 1\nprint('before')\n1 / 0\n")
    assert failed and said.startswith("run_python failed: the code ended with an error (exit code 1)")
    assert "before\nTraceback (most recent call last):" in said and said.rstrip().endswith("ZeroDivisionError: division by zero")
    assert "sh-code-" not in said   # the temporary folder, under the user's own, is not sent
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test:1")
    said, failed = run(tarragon, "import os\nprint(os.environ.get('ANTHROPIC_API_KEY'), os.environ.get('HTTPS_PROXY'), os.path.isfile('spectra.json'))")
    assert not failed and said.splitlines()[-1] == "None None True"
    assert run(tarragon, "  ")[0] == "run_python failed: Give the Python source as code."


def test_one_python_runs_every_call_of_a_folder_and_a_stopped_call_starts_a_fresh_one(tmp_path, monkeypatch):
    """The audit's runs re-read the same arrays every call; variables now stay. An error keeps them; a timeout does not."""
    assert consult_tools.run_code(tmp_path, "x = 41\nprint('set')").endswith("set")
    assert consult_tools.run_code(tmp_path, "x += 1\nprint(x)").endswith("42")
    with pytest.raises(ValueError, match=r"exit code 1"):
        consult_tools.run_code(tmp_path, "y = x\n1 / 0")
    assert consult_tools.run_code(tmp_path, "print(x, y)").endswith("42 42")   # an error keeps the namespace
    monkeypatch.setattr(consult_tools, "CODE_SECONDS", 2.)
    with pytest.raises(ValueError, match="Its variables are lost"):
        consult_tools.run_code(tmp_path, "while True:\n    pass\n")
    monkeypatch.setattr(consult_tools, "CODE_SECONDS", 60.)
    assert consult_tools.run_code(tmp_path, "print('x' in globals())").endswith("False")
    with pytest.raises(ValueError, match="Python running the code ended"):
        consult_tools.run_code(tmp_path, "import os\nos._exit(3)")
    assert consult_tools.run_code(tmp_path, "print('again')").endswith("again")
    child = consult_tools._CHILDREN[str(tmp_path)]["process"]
    (tmp_path / "code.py").unlink()   # the run deleted its workspace: the child ends itself
    child.wait(timeout=10)
    consult_tools.stop_code(tmp_path)
    assert str(tmp_path) not in consult_tools._CHILDREN
