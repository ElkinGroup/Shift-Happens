"""Shift Happens: what is in a crude NMR, from the reaction scheme and the spectra."""
import os as _os

# numpy's and scipy's linear algebra (OpenBLAS) on one thread, in this process and in every process it starts. Each
# of the two libraries sets aside 32 MB per thread after the first as it is loaded, used or not: with 8 threads,
# 0.45 GB reserved by every process that imports both, and Windows counts what is reserved against memory plus page
# file (one analysis reserved 11.5 GB with 22 threads, 5.7 GB with 8, 2.7 GB with 1; 2026-12-12).
# The line fit, the app's heaviest arithmetic, is no slower on one thread, each of its processes having had threads
# of its own, and its lines no longer differ with the computer's number of threads. Set before numpy is first
# loaded; a value already set (a cluster job's) stays.
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

APP_NAME = "Shift Happens"   # the working name; windows, settings and the per-user data folder all read it
# The GitHub repository whose releases hold the app's updates (ui.workbench.release reads them,
# packaging/release/make_update.py publishes them). Public releases are read directly from GitHub's
# release download URLs without a token or API rate limit; private releases use GitHub's API when
# an update-token file is present.
UPDATE_REPOSITORY = "ElkinGroup/Shift-Happens"
# The version is the package's metadata (pyproject.toml), read by ui.workbench.release.version().
