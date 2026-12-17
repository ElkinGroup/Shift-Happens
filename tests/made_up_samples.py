"""Made-up Bruker sample folders and a reaction scheme, for tests of how data gets into an experiment."""
import subprocess
import tarfile
import zipfile
import zlib
from pathlib import Path

import numpy as np

WITTIG = "O=Cc1ccccc1.COC(=O)C=P(c1ccccc1)(c1ccccc1)c1ccccc1>>COC(=O)/C=C/c1ccccc1"   # reaction SMILES, as a .smi file holds it
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".7z")   # what ``pack`` writes


def pack(archive: Path, *sources: Path) -> Path:
    """Pack folders and files, each under its own name, as ``archive`` in the format its ending names: zip and tar
    with the standard library, 7z with the operating system's tar (the test is skipped where that reads no 7z)."""
    import pytest

    from reactionnmr.adapters.archives import _system_tar
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive, "w") as packed:
            for source in sources:
                for item in [source, *sorted(source.rglob("*"))]:
                    if item.is_file():
                        packed.write(item, item.relative_to(source.parent).as_posix())
    elif name.endswith(".7z"):
        if _system_tar() is None:
            pytest.skip("no tar on this computer that reads 7z")
        named = [word for source in sources for word in ("-C", str(source.parent), source.name)]
        subprocess.run([_system_tar(), "--format=7zip", "-cf", str(archive), *named], check=True, capture_output=True)
    else:
        with tarfile.open(archive, "w:" + {"gz": "gz", "tgz": "gz", "bz2": "bz2", "tbz2": "bz2", "xz": "xz", "txz": "xz"}.get(
                name.rsplit(".", 1)[-1], "")) as packed:
            for source in sources:
                packed.add(source, source.name)
    return archive


def _parameters(path: Path, **values):
    lines = ["##TITLE= Parameter file", "##JCAMPDX= 5.0", "##DATATYPE= Parameter Values"]
    lines += [f"##${key}= {f'<{value}>' if isinstance(value, str) else value}" for key, value in values.items()]
    path.write_text("\n".join([*lines, "##END=", ""]), encoding="utf-8")


def bruker_experiment(experiment: Path, nucleus="1H", peaks=(7.26, 3.8, 1.2), points=4096, scale=1., date=None):
    """One processed 1D TopSpin experiment folder (``<sample>/<number>``) with Gaussian peaks at ``peaks`` ppm;
    ``date`` (seconds since 1970) is written as the acquisition's DATE."""
    first, width, frequency = (12.0, 16.0, 400.13) if nucleus == "1H" else (220.0, 240.0, 100.6)
    (experiment / "pdata" / "1").mkdir(parents=True)
    _parameters(experiment / "acqus", NUC1=nucleus, SOLVENT="CDCl3", PULPROG="zg30" if nucleus == "1H" else "zgpg30",
                EXP="TEST", BYTORDA=0, **({"DATE": int(date)} if date else {}))
    (experiment / "fid").write_bytes(b"\0" * 64)
    axis = first - np.arange(points) * width / points
    signal = sum(np.exp(-((axis - ppm) / (width / 400)) ** 2) for ppm in peaks)
    _parameters(experiment / "pdata" / "1" / "procs", BYTORDP=0, DTYPP=0, NC_proc=-3, OFFSET=first, SW_p=width * frequency,
                SF=frequency, SI=points, XDIM=points, AXNUC=nucleus)
    (signal * 8000 * scale).astype("<i4").tofile(experiment / "pdata" / "1" / "1r")


def bruker_sample(sample: Path, nuclei=("1H",), peaks=(7.26, 3.8, 1.2), date=None) -> Path:
    """A sample folder with one numbered experiment per nucleus (acquired at ``date``, seconds since 1970); returns it."""
    for number, nucleus in enumerate(nuclei, 1):
        # Separate acquisitions are never identical (the app skips a spectrum read twice): each folder and number
        # gets its own intensity, the same every time it is written.
        scale = 1 + zlib.crc32(f"{sample.name}/{number}".encode()) % 97 / 1000
        bruker_experiment(sample / str(number), nucleus, peaks if nucleus == "1H" else (128.5, 77.2, 52.0), scale=scale, date=date)
    return sample


TWO_D = {      # kind: pulse program, carbon or proton second axis (first ppm, width ppm, frequency, nucleus)
    "HSQC": ("hsqcedetgpsisp2.3", (160.0, 160.0, 100.61, "13C")),
    "HMBC": ("hmbcgplpndqf", (220.0, 220.0, 100.61, "13C")),
    "COSY": ("cosygpppqf", (10.0, 10.0, 400.13, "1H")),
    "15N HMBC": ("hmbcgpndqf", (300.0, 300.0, 40.55, "15N")),
}


def bruker_2d(experiment: Path, kind="HSQC", cross_peaks=((7.4, 128.5), (3.8, 52.0), (1.2, 14.1)), size=(1024, 512)):
    """One processed 2D TopSpin experiment (``pdata/1/2rr``, untiled) of ``size`` (proton points, second-axis points)."""
    program, (first2, width2, frequency2, nucleus2) = TWO_D[kind]
    columns, rows = size
    (experiment / "pdata" / "1").mkdir(parents=True)
    _parameters(experiment / "acqus", NUC1="1H", SOLVENT="CDCl3", PULPROG=program, EXP=program.upper(), BYTORDA=0)
    (experiment / "ser").write_bytes(b"\0" * 64)
    _parameters(experiment / "pdata" / "1" / "procs", BYTORDP=0, DTYPP=0, NC_proc=-3, OFFSET=10.0, SW_p=10.0 * 400.13,
                SF=400.13, SI=columns, XDIM=columns, AXNUC="1H")
    _parameters(experiment / "pdata" / "1" / "proc2s", BYTORDP=0, DTYPP=0, NC_proc=-3, OFFSET=first2, SW_p=width2 * frequency2,
                SF=frequency2, SI=rows, XDIM=rows, AXNUC=nucleus2)
    proton = 10.0 - np.arange(columns) * 10.0 / columns
    second = first2 - np.arange(rows) * width2 / rows
    if kind == "COSY":
        cross_peaks = [(a, b) for a, _ in cross_peaks for b, _ in cross_peaks]
    data = sum(np.exp(-((proton[None, :] - h) / .03) ** 2 - ((second[:, None] - c) / (width2 / 300)) ** 2)
               for h, c in cross_peaks)
    noise = np.random.default_rng(len(kind)).normal(0, .002, data.shape)
    ((data + noise) * 80000).astype("<i4").tofile(experiment / "pdata" / "1" / "2rr")


SMILES_19 = ("O=Cc1ccccc1", "COC(=O)C=P(c1ccccc1)(c1ccccc1)c1ccccc1", "COC(=O)/C=C/c1ccccc1", "COC(=O)/C=C\\c1ccccc1",
             "O=P(c1ccccc1)(c1ccccc1)c1ccccc1", "CCOC(C)=O", "O=C(O)/C=C/c1ccccc1", "OCc1ccccc1", "O=C(O)c1ccccc1",
             "CC(=O)c1ccccc1", "Cc1ccccc1", "CCO", "CO", "ClCCl", "CC(C)=O", "c1ccc2ccccc2c1", "CCN(CC)CC",
             "O=C1CCCC1", "COc1ccccc1")


def big_experiment(folder: Path) -> Path:
    """A made-up experiment the size of a chemist's: the tarragon example with a sample of 1H, 13C, HSQC, HMBC and COSY
    (maps of 1024 x 512 points), an LC-MS run and 19 compounds. Returns its folder."""
    import time

    from made_up_result_set import write as write_run
    from reactionnmr.example import example_path
    from reactionnmr.ui.workbench.session import Session
    path = example_path(Path(folder) / "examples", "tarragon")
    sample = Path(folder) / "AB-12-034 crude after workup"
    bruker_experiment(sample / "1", "1H")
    bruker_experiment(sample / "2", "13C", points=16384)
    for number, kind in enumerate(("HSQC", "HMBC", "COSY"), 3):
        bruker_2d(sample / str(number), kind)
    run = write_run(Path(folder), "AB-12-034 crude", compounds=[
        {"rt": 1.2 + .4 * index, "uv": 30 + 5 * index, "ions": {"+": {150 + 20 * index: 4e4}, "-": {}}} for index in range(8)])
    from PySide6.QtCore import QCoreApplication
    session = Session(path)
    read = []
    session.imported.connect(read.append)
    session.import_paths([sample, run], session.timepoints()[0]["id"])
    deadline = time.monotonic() + 120
    while not read and time.monotonic() < deadline:       # the files are read on the session's worker thread
        QCoreApplication.processEvents()
        time.sleep(.05)
    assert read and not read[0]["errors"], read
    listed = {item["smiles"] for item in session.structures()}
    for smiles in SMILES_19:
        if smiles not in listed and len(session.structures()) < 19:
            session.add_structure(smiles)
    session.close()
    return path


def lc_peak(minutes, share, *ions):
    uv = {"retention_time_min": minutes, "on": "DAD1A", "channels": {"DAD1A": {"start_min": minutes - .05, "end_min": minutes + .05,
                                                                               "area": share, "height": share}}}
    return {"retention_time_min": minutes, "ion_time_min": minutes, "area_fraction": share, "zone": None, "uv": uv, "spectra": {},
            "ions": [{"mz": mz, "height": 1e5, "polarity": "+"} for mz in ions]}


def lcms_only_store(tmp_path):
    """An experiment with an LC-MS run and no NMR spectrum: the two cinnamates share a mass (one peak, 60% of the UV),
    triphenylphosphine oxide has a peak of its own, benzaldehyde is not in the run."""
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.providers import load_settings
    from reactionnmr.store import Store
    store = Store(tmp_path / "lc.rnmr")
    controller = AnalysisController(store)
    for smiles, name in (("COC(=O)/C=C/c1ccccc1", "Methyl (E)-cinnamate"), (r"COC(=O)/C=C\c1ccccc1", "Methyl (Z)-cinnamate"),
                         ("O=P(c1ccccc1)(c1ccccc1)c1ccccc1", "Triphenylphosphine oxide"), ("O=Cc1ccccc1", "Benzaldehyde")):
        controller.add_structure(smiles, name)
    store.put("settings", dict(load_settings(store), ms_polarity="+", lcms_trace="254 nm", lcms_source="made-up run",
                               lcms_peaks=[lc_peak(2.10, .6, 163.08, 185.06), lc_peak(3.40, .3, 279.09)]))
    return store, controller
