"""mzML files are written here from the format rules (PSI mzML 1.1), then read back."""
import base64
import zlib

import numpy as np
import pytest

from reactionnmr.adapters.mzml import read_ions
from reactionnmr.models import BridgeError
from reactionnmr.reaction_candidates import mass_matches


def cv(accession, **more):
    return f'<cvParam cvRef="MS" accession="{accession}" name=""' + "".join(f' {key}="{value}"' for key, value in more.items()) + "/>"


def array(values, kind, dtype="<f8", compress=True, compression=None):
    raw = np.asarray(values, dtype=dtype).tobytes()
    text = base64.b64encode(zlib.compress(raw) if compress else raw).decode()
    return ("<binaryDataArray>" + cv({"<f8": "MS:1000523", "<f4": "MS:1000521"}[dtype])
            + cv(compression or ("MS:1000574" if compress else "MS:1000576"))
            + cv("MS:1000514" if kind == "mz" else "MS:1000515") + f"<binary>{text}</binary></binaryDataArray>")


def scan(mz, intensity, *, level=1, minutes=1.0, polarity="MS:1000130", seconds=False, by_reference=False, **arrays):
    level_text = '<referenceableParamGroupRef ref="ms1"/>' if by_reference else cv("MS:1000511", value=level) + cv(polarity)
    time = cv("MS:1000016", value=minutes * (60 if seconds else 1), unitAccession="UO:0000010" if seconds else "UO:0000031")
    return (f'<spectrum index="0" id="scan" defaultArrayLength="{len(mz)}">{level_text}<scanList><scan>{time}</scan></scanList>'
            f'<binaryDataArrayList>{array(mz, "mz", **arrays)}{array(intensity, "intensity", dtype="<f4", compress=False)}'
            "</binaryDataArrayList></spectrum>")


def mzml(path, *scans):
    groups = ('<referenceableParamGroupList><referenceableParamGroup id="ms1">' + cv("MS:1000511", value=1) + cv("MS:1000130")
              + "</referenceableParamGroup></referenceableParamGroupList>")
    path.write_text('<?xml version="1.0" encoding="utf-8"?><indexedmzML xmlns="http://psi.hupo.org/ms/mzml">'
                    f'<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">{groups}<run id="run"><spectrumList>'
                    + "".join(scans) + "</spectrumList></run></mzML></indexedmzML>", encoding="utf-8")
    return path


def test_the_strongest_ms1_ions_are_read_with_retention_times_and_isotope_peaks_left_out(tmp_path):
    path = mzml(tmp_path / "run.mzML",
                scan([100.05, 163.0754, 164.0788, 185.0573], [5, 900, 95, 300], minutes=2.5),
                scan([163.0753, 185.0574, 301.1410], [100, 50, 400], minutes=4, seconds=True, by_reference=True),
                scan([120.0, 163.0], [5000, 5000], level=2),                                   # a fragment scan is not read
                scan([221.0], [700], polarity="MS:1000129", minutes=3.0, dtype="<f4"))    # a negative-mode scan
    result = read_ions(path)
    assert (result["source"], result["ms1_scans"]) == ("run.mzML", 3)
    ions = [(round(ion["mz"], 3), ion["polarity"], ion["retention_time_min"]) for ion in result["ions"]]
    assert ions == [(163.075, "+", 2.5), (221.0, "-", 3.0), (301.141, "+", 4.0), (185.057, "+", 2.5)]   # 164.08 is the 13C peak of 163.08
    assert [round(ion["relative_intensity"], 2) for ion in result["ions"]] == [1.0, 1.0, .4, .35]
    # Methyl cinnamate, C10H10O2: [M+H]+ 163.0754 and [M+Na]+ 185.0573.
    fits = mass_matches("COC(=O)/C=C/c1ccccc1", [ion["mz"] for ion in result["ions"]], tolerance_da=.005)
    assert sorted(match["adduct"] for match in fits) == ["[M+H]+", "[M+Na]+"]
    assert len(read_ions(path, most=1)["ions"]) == 2   # one per polarity


def test_an_ion_one_unit_above_a_taller_one_stays_when_it_is_too_tall_for_a_carbon_isotope_peak(tmp_path):
    path = mzml(tmp_path / "pair.mzML", scan([122.0600, 123.0441, 124.0480], [1000, 600, 40], minutes=1.))
    assert [round(ion["mz"], 2) for ion in read_ions(path)["ions"]] == [122.06, 123.04]   # 124.05 is the 13C peak of 123.04


def test_unreadable_compression_missing_scans_and_broken_files_are_refused_with_the_reason(tmp_path):
    with pytest.raises(BridgeError, match="compression this app does not read"):
        read_ions(mzml(tmp_path / "numpress.mzML", scan([100.0], [1], compression="MS:1002312")))
    with pytest.raises(BridgeError, match="holds no MS1 scans"):
        read_ions(mzml(tmp_path / "fragments.mzML", scan([100.0], [1], level=2)))
    (tmp_path / "broken.mzML").write_text("<mzML><run>", encoding="utf-8")
    with pytest.raises(BridgeError, match="could not be read as an mzML file"):
        read_ions(tmp_path / "broken.mzML")


def test_a_dropped_mzml_file_saves_its_ions_and_replaces_the_peaks_of_an_earlier_run(tmp_path):
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.providers import load_settings
    from reactionnmr.store import Store
    path = mzml(tmp_path / "run.mzML", scan([163.0754, 185.0573], [900, 300], minutes=2.5))
    with Store(tmp_path / "project.rnmr") as store:
        controller = AnalysisController(store)
        store.put("settings", dict(load_settings(store), lcms_source="old.D", lcms_trace="UV", lcms_peaks=[{"ions": []}]))
        result = controller.import_path(path)
        assert result["lcms"] == {"source": "run.mzML", "peaks": 0, "ions": 2, "polarity": None}
        assert "background ions are not removed from run.mzML" in result["notes"][0]
        saved = load_settings(store)
        assert saved["observed_mz"] == [163.0754, 185.0573] and "lcms_peaks" not in saved and "lcms_source" not in saved
