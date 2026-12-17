# Developer Guide (Source, Headless CLI & Tests)

## Running from Source

Requires Python 3.11–3.13 (recommended via [`uv`](https://docs.astral.sh/uv/)).

```bash
git clone https://github.com/ElkinGroup/Shift-Happens.git
cd Shift-Happens
uv sync --extra dev --extra predict
uv run python scripts/setup_csp5.py
uv run python scripts/setup_nmrnet.py
uv run python scripts/setup_shiftdb.py
uv run reactionnmr
```

## Headless CLI

The same command works without a window. An experiment is a folder (by convention `name.rnmr`); it is the first argument.

```bash
reactionnmr --example demo.rnmr                              # unpack the Mitsunobu example into a new folder
reactionnmr run.rnmr --add scheme.cdxml nmr_folder lcms.D    # add a scheme, spectra or LC-MS runs (creates run.rnmr)
reactionnmr run.rnmr --analyze                               # list compounds, predict them, compare with the spectra
reactionnmr run.rnmr --export report                         # write the report into the folder report
reactionnmr run.rnmr --add scheme.cdxml nmr_folder --analyze --export report   # all three in one call
reactionnmr --diagnostics                                    # print what is installed; no network request
```

## Running Tests

```bash
uv run pytest -p no:cacheprovider
```

## Building Installer Kits

See [`packaging/README.md`](../packaging/README.md) for building the Windows (`packaging/windows/make_kit.py`) and macOS (`packaging/macos/make_kit.py`) kits.
