"""No child process may open a window. The installed program has no console; on Windows a console program it starts
(python.exe, java.exe) without CREATE_NO_WINDOW flashes a console window on the desktop, and a GUI program started
without a hidden STARTUPINFO shows its own. Each process start in the package must say how it stays hidden."""
from pathlib import Path
import re

SOURCE = Path(__file__).resolve().parents[2] / "src" / "reactionnmr"
STARTS = re.compile(r"subprocess\.(Popen|run|call|check_call|check_output)\(|os\.(system|startfile|popen|spawn\w*)\(|QProcess\b"
                    r"|multiprocessing|ProcessPoolExecutor")
HIDDEN = ("CREATE_NO_WINDOW", "wShowWindow = 0")
MEANT_TO_SHOW = {("ui/workbench/experiments_menu.py", "reveal")}   # Explorer opened on the experiment: a window on purpose
NOT_WINDOWS = {"machine.py": "darwin"}   # macOS's own tools, asked of macOS only


def _function(lines, index):
    """The lines of the function (or the module's top level) holding line ``index``, and its name."""
    start = next((i for i in range(index, -1, -1) if re.match(r"\s*def ", lines[i])), None)
    if start is None:
        return lines, "<module>"
    indent = len(lines[start]) - len(lines[start].lstrip())
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip()
                and len(lines[i]) - len(lines[i].lstrip()) <= indent), len(lines))
    return lines[start:end], re.match(r"\s*def (\w+)", lines[start]).group(1)


def test_no_child_process_is_started_detached():
    """Windows ignores CREATE_NO_WINDOW beside DETACHED_PROCESS: the child has no console at all, and what it starts
    (an environment's python.exe starts the real Python) gets a console window of its own on the desktop."""
    flag = "subprocess.DETACHED" + "_PROCESS"
    assert not [path.name for path in sorted(SOURCE.rglob("*.py")) if flag in path.read_text(encoding="utf-8")]


def test_every_child_process_is_started_without_a_window():
    unhidden = []
    for path in sorted(SOURCE.rglob("*.py")):
        relative = path.relative_to(SOURCE).as_posix()
        lines = path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if not STARTS.search(line) or line.lstrip().startswith(("#", "import", "from")):
                continue
            body, name = _function(lines, index)
            if (relative, name) in MEANT_TO_SHOW or NOT_WINDOWS.get(relative, "\0") in "".join(lines[max(index - 15, 0):index]):
                continue
            if not any(word in "\n".join(body) for word in HIDDEN):
                unhidden.append(f"{relative}:{index + 1} in {name}: {line.strip()}")
    assert not unhidden, "started without CREATE_NO_WINDOW or a hidden STARTUPINFO:\n" + "\n".join(unhidden)
