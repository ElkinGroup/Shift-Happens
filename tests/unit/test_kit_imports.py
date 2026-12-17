"""Every third-party import in the app comes from a package the install kits pin.

The dev environment can hold packages the kits do not (0.4.0 imported plain ``httpx``, present here through another
tool but absent from every kit, and Full analysis failed on each kit install while all tests passed)."""
import ast
import re
import sys
from importlib.metadata import packages_distributions
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PIN_FILES = ["packaging/windows/requirements-windows-x64.txt", "packaging/macos/requirements-macos-arm64.txt"]
# The predictors' own code, which the kits' setup scripts install into the prediction folder, not the app's env.
MODEL_RUNTIMES = {"csp5", "unicore", "uninmr"}


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _third_party_imports() -> dict[str, str]:
    """Top-level module -> one place it is imported, for every non-stdlib, non-app module imported under src/."""
    found = {}
    for path in sorted((ROOT / "src").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                if top not in sys.stdlib_module_names and top != "reactionnmr" and top not in MODEL_RUNTIMES:
                    found.setdefault(top, f"{path.relative_to(ROOT)}:{node.lineno}")
    return found


@pytest.mark.parametrize("pin_file", PIN_FILES)
def test_every_third_party_import_is_pinned_in_the_kit(pin_file):
    pinned = {_normal(re.split(r"[=<>~!;\s\[]", line)[0])
              for line in (ROOT / pin_file).read_text(encoding="utf-8").splitlines() if re.match(r"[A-Za-z0-9]", line)}
    distributions = packages_distributions()
    missing = {module: where for module, where in _third_party_imports().items()
               if not any(_normal(d) in pinned for d in distributions.get(module, []))}
    assert not missing, f"imported but not in {pin_file}: {missing}"
