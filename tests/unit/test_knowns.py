"""Explaining the knowns first: referencing on compounds known to be in the tube, and the signals they account for.

A made-up crude in CDCl3 with N,N-dimethylacetamide (DMA) left in and mesitylene as internal standard; every solute
reads 0.05 ppm low in 1H and 0.15 ppm low in 13C, as a solvent-rich crude does."""
import pytest

from reactionnmr import knowns
from reactionnmr.store import Store

LOW_H, LOW_C = 0.05, 0.15
DMA, MESITYLENE, BENZENE = "CC(=O)N(C)C", "Cc1cc(C)cc(C)c1", "c1ccccc1"


def peak(ppm, height, name):
    return {"id": name, "ppm": ppm, "prominence": height, "prominence_snr": height, "intensity": height}


def cross(h, c, height, name):
    return {"id": name, "positions": [h, c], "intensity": height, "magnitude": height}


def tube(tmp_path, h_peaks, c_peaks=(), hsqc=(), cosy=(), standard=MESITYLENE, more=(), hmbc=()):
    store = Store(tmp_path / "tube.rnmr")
    experiments = [("h", "1H", ["1H"], 1, 400.0, h_peaks), ("c", "13C", ["13C"], 1, 100.6, c_peaks),
                   ("hsqc", "HSQC", ["1H", "13C"], 2, 400.0, hsqc), ("cosy", "COSY", ["1H", "1H"], 2, 400.0, cosy),
                   ("hmbc", "HMBC", ["1H", "13C"], 2, 400.0, hmbc)]
    scans = []
    for identifier, kind, isotopes, dimension, mhz, peaks in experiments:
        store.put("experiment", {"id": identifier, "kind": kind, "isotopes": isotopes, "dimension": dimension, "solvent": "CDCl3",
                                 "sample_id": "s", "axes": [{"isotope": isotopes[0], "frequency_mhz": mhz}]})
        scans.append({"experiment_id": identifier, "kind": kind if dimension == 2 else None, "peaks": list(peaks)})
    store.put("spectral-screen", {"id": "screen", "scans": scans, "results": []})
    for name, smiles in (("DMA", DMA), ("mesitylene", standard), *more):
        store.put("candidate", {"id": name, "name": name, "smiles": smiles})
    store.put("reaction", {"id": "r", "solvents": [DMA], "reagents": [DMA]})
    return store


def dma_and_standard(height=1e5):
    """1H lines of DMA (2.09, 3.02, 2.94), mesitylene (6.78, 2.26) and CHCl3 (7.26), all read 0.05 ppm low."""
    return [peak(2.09 - LOW_H, height, "dma-co"), peak(3.02 - LOW_H, height, "dma-n1"), peak(2.94 - LOW_H, height, "dma-n2"),
            peak(6.78 - LOW_H, height / 50, "mes-ar"), peak(2.26 - LOW_H, height / 20, "mes-me"), peak(7.26 - LOW_H, height / 100, "chcl3")]


def test_the_knowns_lines_solvent_water_satellites_and_wings_are_explained_and_a_real_doublet_is_not(tmp_path):
    tall, mhz = 3e5, 400.0
    satellite = 65.0 / mhz   # half of a 130 Hz one-bond coupling
    extra = [
        peak(3.02 - LOW_H + satellite, tall * .0055, "sat-up"), peak(3.02 - LOW_H - satellite, tall * .0055, "sat-down"),
        peak(2.09 - LOW_H + 30 / mhz, tall * .004, "wing"),
        peak(1.56 - LOW_H + .05, 2e3, "water"),
        # A real para-substituted doublet that stands at one satellite place of a large singlet, without a partner.
        peak(7.80, 3e5, "big"), peak(7.80 + 88 / mhz, 3e5 * .006, "real-doublet"),
        peak(5.70, 4e3, "product"),
    ]
    carbons = [peak(77.16 + offset, 5e3, f"cdcl3{index}") for index, offset in enumerate((-32 / 100.6, 0, 32 / 100.6))]
    carbons += [peak(ppm - LOW_C, 2e4, f"dma-c{index}") for index, ppm in enumerate((21.53, 35.28, 38.13))]   # a DMA-rich tube shows its carbons
    with tube(tmp_path, dma_and_standard(tall) + extra, carbons) as store:
        owners = {item["peak_id"]: item["owner"] for item in knowns.explained(store, "s")}
    assert owners["dma-co"] == owners["dma-n1"] == owners["dma-n2"] == "DMA"
    assert owners["mes-ar"] == owners["mes-me"] == "mesitylene"
    assert owners["chcl3"] == knowns.NMR_SOLVENT and owners["water"] == knowns.WATER
    assert owners["sat-up"] == owners["sat-down"] == "satellite of DMA" and owners["wing"] == "wing of DMA"
    assert all(owners[f"cdcl3{index}"] == knowns.NMR_SOLVENT for index in range(3))
    assert "real-doublet" not in owners and "product" not in owners and "big" not in owners


def test_a_2d_artifact_of_a_knowns_cross_peak_is_explained_as_its_artifact(tmp_path, monkeypatch):
    from reactionnmr import map_artifacts
    hsqc = [cross(3.02, 38.13, 9e5, "n1"), cross(2.94, 35.28, 8e5, "n2"), cross(2.09, 21.53, 9e5, "co"),
            cross(3.52, 38.13, 2e4, "copy"), cross(3.30, 60.0, 9e3, "lone")]
    monkeypatch.setattr(map_artifacts, "map_artifacts_of", lambda store, experiment_id, newest=None: [
        {"peak_id": "copy", "position": [3.52, 38.13], "owner_peak_id": "n1", "owner_position": [3.02, 38.13], "kind": "F2 copy",
         "why": "A copy 0.50 ppm along F2 of a cross-peak 45 times stronger."}] if experiment_id == "hsqc" else [])
    with tube(tmp_path, dma_and_standard(), hsqc=hsqc) as store:
        owners = {item["peak_id"]: item["owner"] for item in knowns.explained(store, "s") if item["experiment_id"] == "hsqc"}
    assert owners["copy"] == "artifact of DMA" and "lone" not in owners


def test_a_small_doublet_beside_a_tall_singlet_stays_open_and_a_line_with_a_cosy_partner_is_never_a_wing(tmp_path):
    # A 0.6 % doublet (J 8.4 Hz) 0.07 ppm from a tall singlet of a compound no table holds, its partner doublet
    # elsewhere; and a small line 30 Hz from DMA's singlet with a COSY cross-peak of its own.
    tall, mhz = 3e5, 400.0
    singlet = 7.77
    lines = [peak(singlet, tall, "singlet"), peak(singlet - .07, tall * .006, "d1"), peak(singlet - .07 - 8.4 / mhz, tall * .006, "d2"),
             peak(8.00, tall * .005, "partner"), peak(3.02 - LOW_H + 30 / mhz, 3e3, "coupled")]
    cosy = [cross(3.02 - LOW_H + 30 / mhz, 1.5, 9e2, "c1"), cross(1.5, 3.02 - LOW_H + 30 / mhz, 9e2, "c2")]
    with tube(tmp_path, dma_and_standard(tall) + lines, cosy=cosy) as store:
        owners = {item["peak_id"]: item["owner"] for item in knowns.explained(store, "s")}
    assert not {"singlet", "d1", "d2", "partner", "coupled"} & set(owners)


def test_a_weak_cross_peak_at_the_reaction_solvents_carbon_is_its_artifact_unless_predicted(tmp_path):
    hsqc = [cross(3.02, 38.13, 9e5, "n1"), cross(2.94, 35.28, 8e5, "n2"), cross(2.09, 21.53, 9e5, "co"),
            cross(3.40, 38.3, 2e4, "side"), cross(3.33, 35.2, 2e4, "predicted"), cross(4.10, 61.0, 2e4, "other")]
    with tube(tmp_path, dma_and_standard(), hsqc=hsqc) as store:
        screen = store.list("spectral-screen")[-1]
        screen["results"] = [{"candidate_id": "x", "patterns": {"hsqc": {"kind": "HSQC", "assignments": [], "missing": [[3.33, 35.2]]}}}]
        store.put("spectral-screen", screen)
        owners = {item["peak_id"]: item["owner"] for item in knowns.explained(store, "s") if item["experiment_id"] == "hsqc"}
    assert owners["side"] == "artifact of DMA" and "predicted" not in owners and "other" not in owners


def test_a_small_molecule_beside_the_solvent_is_named_when_its_hmbc_row_confirms_it(tmp_path):
    # acetic acid at 2.03 in this medium (2.10 in the table), its carbonyl at 172.5 (176.0): read 0.05 ppm low like the rest
    line, other = peak(2.03 - LOW_H, 400., "acid"), peak(2.16 - LOW_H, 300., "lone")   # the second has no cross-peak
    with tube(tmp_path, dma_and_standard() + [line, other], hmbc=[cross(2.03 - LOW_H, 172.5, 50., "acid-co")]) as store:
        explained = {item["peak_id"]: item for item in knowns.explained(store, "s")}
    assert explained["acid"]["owner"] == "acetic acid" and "HMBC cross-peak" in explained["acid"]["why"]
    assert explained["acid-co"]["owner"] == "acetic acid"
    assert explained.get("lone", {}).get("owner") != "acetone"   # near acetone's place with no 2D support: not named acetone


def test_a_subtracted_medium_lines_satellites_and_foot_are_explained(tmp_path):
    # the conditioning took DMA's 2.89 line away with its satellites; the scan records them under "medium"
    with tube(tmp_path, dma_and_standard()) as store:
        screen = store.get("spectral-screen", "screen")
        screen["scans"][0]["medium"] = [{"ppm": 2.89, "height": 1e5, "owner": "dimethylacetamide", "environment": "NCH3",
                                         "width_hz": 1., "satellites_ppm": [2.717, 3.063]}]
        store.put("spectral-screen", screen)
        explained = knowns.explained(store, "s")
    owners = {round(item["position"][0], 3): item["owner"] for item in explained if item["experiment_id"] == "h"}
    assert owners[2.717] == owners[3.063] == "satellite of dimethylacetamide"
    feet = [ppm for ppm, owner in owners.items() if owner == "foot of dimethylacetamide"]
    assert min(feet) < 2.89 - .04 and max(feet) > 2.89 + .04 and all(abs(ppm - 2.89) <= .046 for ppm in feet)   # 18 Hz at 400 MHz


def test_a_known_s_move_beyond_what_solvent_referencing_could_miss_is_refused(monkeypatch):
    from reactionnmr import knowns, processed_spectra
    monkeypatch.setattr(knowns, "reference", lambda store, sample, screen: {
        "far": {"seen": ["1H"], "anchors": {"1H": "mesitylene"}, "offset_ppm": {"1H": .145}},
        "near": {"seen": ["1H"], "anchors": {"1H": "mesitylene"}, "offset_ppm": {"1H": .031}}})
    monkeypatch.setattr(processed_spectra, "current_processing", lambda store, eid: {
        "alignment_status": "reviewed", "provenance": {"alignment": {"observed_ppm": 7.2535}}})
    moves = knowns.shifts(None, {})
    assert moves["near"]["ppm"] == [.031] and "refused" not in moves["near"]
    assert moves["far"]["ppm"] == [0.] and "+0.14 ppm" in moves["far"]["refused"]


def test_a_small_molecule_is_named_by_a_methyl_singlet_with_a_positive_cross_peak_once():
    """Methanol (3.49 / 50.4 in CDCl3) took the four lines of two NCH2 triplets 0.14 to 0.20 ppm away and their
    negative (CH2) cross-peaks in an edited HSQC; a methyl singlet with a positive cross-peak is still methanol's."""
    from reactionnmr.knowns import _small_molecules
    proton = {"id": "h", "dimension": 1, "isotopes": ["1H"], "axes": [{"frequency_mhz": 400.}]}
    hsqc = {"id": "c", "dimension": 2, "isotopes": ["1H", "13C"], "kind": "HSQC", "axes": [{"frequency_mhz": 400.}, {}]}
    triplet = [3.311, 3.330, 3.349]   # 7.5 Hz apart at 400 MHz, 1 : 2 : 1
    scans = {"h": {"peaks": [{"id": f"t{i}", "ppm": ppm, "prominence": height} for i, (ppm, height) in enumerate(zip(triplet, (1., 2., 1.)))]},
             "c": {"peaks": [{"id": "x", "positions": [3.33, 52.2], "magnitude": -5.}, {"id": "y", "positions": [7.26, 77.2], "magnitude": 3.}]}}
    offsets = {"h": {"offset_ppm": {}}, "c": {"offset_ppm": {}}}
    assert _small_molecules([proton, hsqc], scans, "chloroform", offsets, set()) == []
    scans["h"]["peaks"] += [{"id": "s", "ppm": 3.47, "prominence": .5}, {"id": "s2", "ppm": 3.45, "prominence": .02}]
    scans["c"]["peaks"].append({"id": "z", "positions": [3.47, 50.5], "magnitude": 2.})
    named = _small_molecules([proton, hsqc], scans, "chloroform", offsets, set())
    assert [(item["owner"], item["peak_id"]) for item in named] == [("methanol", "s"), ("methanol", "z")]


def test_water_moved_by_an_amide_medium_is_a_broad_singlet_with_no_carbon_and_not_a_methyl_or_a_satellite(monkeypatch):
    """In CDCl3 with much DMA, water was a broad singlet at 2.39 to 2.58 ppm (1.56 in the table): the tallest line
    there 8 to 60 Hz wide with no HSQC cross-peak is water. A sharp singlet (a methyl, 6 Hz at most), one with its
    cross-peak, a 13C satellite of DMA's acetyl (67 Hz below it at 400 MHz) and a tube without an acceptor are not."""
    import numpy as np
    from reactionnmr import knowns
    x = np.linspace(4., 1., 30001)   # 0.0001 ppm a point, 0.04 Hz at 400 MHz
    lines = {"water": (2.51, 20., 50.), "methyl": (2.44, 2., 80.), "lone": (2.30, 2., 60.), "satellite": (2.064 - 67. / 400, 9., 30.)}
    y = sum(height / (1 + ((x - ppm) * 400 / (width / 2)) ** 2) for ppm, width, height in lines.values()) + 1000 / (1 + ((x - 2.064) * 400) ** 2)

    class Store:
        def read_array(self, key):
            return {"x": x, "y": y}[key]

    proton = {"id": "h", "dimension": 1, "isotopes": ["1H"], "axes": [{"frequency_mhz": 400., "values_hash": "x"}], "data_hash": "y"}
    hsqc = {"id": "c", "dimension": 2, "isotopes": ["1H", "13C"], "kind": "HSQC", "axes": [{}, {}]}
    index = {name: int(np.argmin(np.abs(x - ppm))) for name, (ppm, _, _) in lines.items()}
    peaks = [{"id": name, "ppm": lines[name][0], "prominence": lines[name][2], "prominence_snr": 100 * lines[name][2], "source_index": index[name]}
             for name in lines] + [{"id": "dma", "ppm": 2.064, "subtracted": True, "owner": "dimethylacetamide"}]
    scans = {"h": {"peaks": peaks}, "c": {"peaks": [{"id": "x1", "positions": [2.44, 21.0], "magnitude": 5.}]}}
    offsets = {"h": {"offset_ppm": {}}, "c": {"offset_ppm": {}}}
    water = {"1H": [(1.56, "H2O", True)]}
    monkeypatch.setattr(knowns, "medium", lambda store, sample, solvent: [{"name": "dimethylacetamide", "smiles": "CC(=O)N(C)C", "role": "solvent"}])
    named = knowns._shifted_water(Store(), "s", [proton, hsqc], scans, offsets, "chloroform", water, set())
    assert [(item["peak_id"], item["owner"]) for item in named] == [("water", "water")] and "(20 Hz)" in named[0]["why"]
    peaks[0]["prominence"] = 1.   # the water now shorter than everything: still the only one that is all of it
    assert [item["peak_id"] for item in knowns._shifted_water(Store(), "s", [proton, hsqc], scans, offsets, "chloroform", water, set())] == ["water"]
    monkeypatch.setattr(knowns, "medium", lambda store, sample, solvent: [{"name": "toluene", "smiles": "Cc1ccccc1", "role": "solvent"}])
    assert knowns._shifted_water(Store(), "s", [proton, hsqc], scans, offsets, "chloroform", water, set()) == []


def test_isopropanol_is_named_by_its_tallest_methyl_doublet_with_its_ch_septet_and_both_cross_peaks():
    """Isopropanol (1.22 / 25.1 and 4.04 / 64.5 in CDCl3) in a crude: its CH3 doublet at 1.18 (6.2 Hz) and CH septet at
    3.99, each with its HSQC cross-peak; two lines of 1 % of the doublet, nearer the table, are not it, nor is ethyl
    acetate's taller quartet at 4.09 (7.1 Hz, within a hertz of the doublet's J), whose carbon is at 60.2. Without the
    CH's cross-peak, or with the septet's centre alone picked, it is not named."""
    from reactionnmr.knowns import _small_molecules
    mhz, j = 600., 6.2 / 600.
    proton = {"id": "h", "dimension": 1, "isotopes": ["1H"], "axes": [{"frequency_mhz": mhz}]}
    hsqc = {"id": "c", "dimension": 2, "isotopes": ["1H", "13C"], "kind": "HSQC", "axes": [{"frequency_mhz": mhz}, {}]}
    lines = [("d1", 1.177 - j / 2, 100.), ("d2", 1.177 + j / 2, 100.), ("e1", 1.197 - j / 2, 1.), ("e2", 1.197 + j / 2, 1.)]
    lines += [(f"m{step}", 3.988 + step * j, height) for step, height in zip(range(-2, 3), (2., 5., 7., 5., 2.))]
    lines += [(f"q{step}", 4.0935 + step * 7.1 / mhz, height) for step, height in zip((-1.5, -.5, .5, 1.5), (3., 9., 8.9, 3.))]
    scans = {"h": {"peaks": [{"id": name, "ppm": ppm, "prominence": height} for name, ppm, height in lines]},
             "c": {"peaks": [{"id": "x", "positions": [1.175, 25.2], "magnitude": 9.}, {"id": "y", "positions": [3.989, 64.1], "magnitude": 1.},
                             {"id": "w", "positions": [4.094, 60.2], "magnitude": 2.}]}}
    offsets = {"h": {"offset_ppm": {}}, "c": {"offset_ppm": {}}}
    named = _small_molecules([proton, hsqc], scans, "chloroform", offsets, set())
    assert [item["peak_id"] for item in named] == ["d1", "d2", "x", "m-2", "m-1", "m0", "m1", "m2", "y"]
    assert {item["owner"] for item in named} == {"isopropanol"} and "J = 6.2 Hz" in named[0]["why"]
    scans["h"]["peaks"] = [peak for peak in scans["h"]["peaks"] if peak["id"] not in ("m-2", "m-1", "m1")]   # the centre alone
    assert _small_molecules([proton, hsqc], scans, "chloroform", offsets, set()) == []
    scans["h"]["peaks"] = [{"id": name, "ppm": ppm, "prominence": height} for name, ppm, height in lines]
    scans["c"]["peaks"] = [peak for peak in scans["c"]["peaks"] if peak["id"] != "y"]   # the CH's cross-peak missing
    assert _small_molecules([proton, hsqc], scans, "chloroform", offsets, set()) == []


def test_a_one_line_compound_is_named_by_a_narrow_tall_singlet_with_its_satellites_in_a_plain_1d_only_tube(monkeypatch):
    """Acetone in a crude with a 1H spectrum alone (CDCl3, no standard, plain medium) was a singlet at 2.168, 0.4 Hz wide,
    26000 times the noise, with 13C satellites 127 Hz apart, and nothing named it. Such a singlet at a one-line
    compound's shift is named, to be listed and compared; without its satellites, wider than 2 Hz, with a 2D map in the
    sample (the cross-peak rule decides there) or in a mixed medium it is not."""
    import numpy as np
    from reactionnmr import conditioning, knowns
    mhz = 500.
    x = np.linspace(3., 1., 40001)   # 0.00005 ppm a point, 0.025 Hz at 500 MHz

    def spectrum(width_hz, satellites=True):
        lines = [(2.168, width_hz, 1e4)] + ([(2.168 - 63.5 / mhz, width_hz, 55.), (2.168 + 63.5 / mhz, width_hz, 55.)] if satellites else [])
        return sum(height / (1 + ((x - ppm) * mhz / (width / 2)) ** 2) for ppm, width, height in lines)

    class Store:
        def __init__(self, y):
            self.y = y

        def read_array(self, key):
            return {"x": x, "y": self.y}[key]

    def peaks(satellites=True):
        found = [{"id": "a", "ppm": 2.168, "prominence": 1e4, "prominence_snr": 26000., "source_index": int(np.argmin(np.abs(x - 2.168)))}]
        if satellites:
            found += [{"id": f"s{side}", "ppm": 2.168 + side * 63.5 / mhz, "prominence": 55., "prominence_snr": 143.} for side in (-1, 1)]
        return found

    proton = {"id": "h", "dimension": 1, "isotopes": ["1H"], "axes": [{"frequency_mhz": mhz, "values_hash": "x"}], "data_hash": "y"}
    offsets = {"h": {"offset_ppm": {}}, "c": {"offset_ppm": {}}}
    monkeypatch.setattr(conditioning, "inputs", lambda store, experiment: {})
    monkeypatch.setattr(conditioning, "mixed_medium", lambda store, experiments, conditions: False)
    named = knowns._one_line(Store(spectrum(.4)), [proton], {"h": {"peaks": peaks()}}, offsets, "chloroform", set())
    assert [(item["owner"], item["peak_id"], item["basis"]) for item in named] == [("acetone", "a", "one line")]
    assert "no second signal exists to confirm it" in named[0]["why"] and "127 Hz apart" in named[0]["why"]
    assert knowns._one_line(Store(spectrum(.4, False)), [proton], {"h": {"peaks": peaks(False)}}, offsets, "chloroform", set()) == []
    covered = peaks()
    covered[1]["prominence"] = 150.   # the lower satellite's place under a taller line (1.5 %): covered, not empty
    assert [item["peak_id"] for item in knowns._one_line(Store(spectrum(.4)), [proton], {"h": {"peaks": covered}}, offsets, "chloroform", set())] == ["a"]
    assert knowns._one_line(Store(spectrum(4.)), [proton], {"h": {"peaks": peaks()}}, offsets, "chloroform", set()) == []
    hsqc = {"id": "c", "dimension": 2, "isotopes": ["1H", "13C"], "kind": "HSQC", "axes": [{}, {}]}
    assert knowns._one_line(Store(spectrum(.4)), [proton, hsqc], {"h": {"peaks": peaks()}, "c": {"peaks": []}}, offsets, "chloroform", set()) == []
    monkeypatch.setattr(conditioning, "mixed_medium", lambda store, experiments, conditions: True)
    assert knowns._one_line(Store(spectrum(.4)), [proton], {"h": {"peaks": peaks()}}, offsets, "chloroform", set()) == []


def test_the_tubes_background_is_marked_on_its_records_and_the_reactions_own_compounds_are_not():
    """The structure bank's chip and the story, the unit and the pool read one field: the standard, a reaction solvent,
    a residue (the residue table's or the checklist's work-up residue) and a row the knowns added keep theirs."""
    from reactionnmr import knowns
    in_tube = {"standards": ["Cc1cc(C)cc(C)c1"], "solvents": ["CC(=O)N(C)C"], "residues": [], "scheme": []}
    records = {"standard": {"smiles": "Cc1cc(C)cc(C)c1", "source": "Reaction checklist · Internal standard"},
               "reaction solvent": {"smiles": "CN(C)C(C)=O", "source": "Reaction checklist · Reaction solvent"},
               "residue": {"smiles": "CCOC(C)=O", "source": "Residue table · Solvent or workup residue"},
               "workup": {"smiles": "CCOC(C)=O", "source": "Reaction checklist · Possible workup residue"},
               "water": {"smiles": "O", "source": "Knowns", "background": "water"},
               "product": {"smiles": "CC(=O)Nc1ccccc1", "source": "Reaction checklist · Intended product"}}
    marked = {key: knowns.background(record, in_tube) for key, record in records.items()}
    assert marked == {"standard": "standard", "reaction solvent": "reaction solvent", "residue": "residue", "workup": "residue",
                      "water": "water", "product": None}


def test_grease_is_named_by_a_broad_ch2_envelope_with_its_methyl_and_a_sharp_singlet_there_is_not():
    """Grease in two crudes: a 1.24 envelope 4.3-4.8 Hz wide (400 MHz), seven times the 0.87 multiplet. A sharp singlet at
    1.25 with a 0.86 multiplet (diacetone alcohol's gem-dimethyl in a crude) is no grease and stays open."""
    import numpy as np
    from reactionnmr import knowns
    mhz = 400.
    x = np.linspace(2., 0., 40001)

    def spectrum(width_hz):
        lines = [(1.25, width_hz, 100.)] + [(.86 + step * 7. / mhz, 1.5, 6.) for step in (-1, 0, 1)]
        return sum(height / (1 + ((x - ppm) * mhz / (width / 2)) ** 2) for ppm, width, height in lines)

    class Store:
        def __init__(self, y):
            self.y = y

        def read_array(self, key):
            return {"x": x, "y": self.y}[key]

    peaks = [{"id": "ch2", "ppm": 1.25, "prominence": 100., "prominence_snr": 500., "source_index": int(np.argmin(np.abs(x - 1.25)))}]
    peaks += [{"id": f"m{step}", "ppm": .86 + step * 7. / mhz, "prominence": 6., "prominence_snr": 30.,
               "source_index": int(np.argmin(np.abs(x - .86 - step * 7. / mhz)))} for step in (-1, 0, 1)]
    proton = {"id": "h", "dimension": 1, "isotopes": ["1H"], "axes": [{"frequency_mhz": mhz, "values_hash": "x"}], "data_hash": "y"}
    offsets = {"h": {"offset_ppm": {}}}
    named = knowns._grease(Store(spectrum(4.5)), [proton], {"h": {"peaks": peaks}}, offsets, "chloroform", set())
    assert {item["owner"] for item in named} == {"H grease"} and {item["peak_id"] for item in named} == {"ch2", "m-1", "m0", "m1"}
    assert "a sharp singlet there would be a small compound's gem-dimethyl" in named[0]["why"]
    assert knowns._grease(Store(spectrum(1.)), [proton], {"h": {"peaks": peaks}}, offsets, "chloroform", set()) == []


def test_a_singlet_at_silicone_greases_place_is_left_to_a_listed_silyl_compound_and_with_an_hsqc_to_its_carbon():
    """Hexamethyldisiloxane, an internal standard, and silicone grease both stand at 0.07 ppm in chloroform; their carbons
    are 1.97 and 1.19 ppm. One standard was named grease."""
    import numpy as np
    from reactionnmr import knowns
    x = np.linspace(2., -1., 60001)
    y = 100. / (1 + ((x - .07) * 400. / .5) ** 2)

    class Store:
        def __init__(self, listed=()):
            self.listed = [{"id": str(number), "smiles": smiles} for number, smiles in enumerate(listed)]

        def read_array(self, key):
            return {"x": x, "y": y}[key]

        def list(self, kind):
            return self.listed

    peaks = [{"id": "si", "ppm": .07, "prominence": 100., "prominence_snr": 500., "source_index": int(np.argmin(np.abs(x - .07)))}]
    proton = {"id": "h", "dimension": 1, "isotopes": ["1H"], "axes": [{"frequency_mhz": 400., "values_hash": "x"}], "data_hash": "y"}
    hsqc = {"id": "q", "dimension": 2, "isotopes": ["1H", "13C"], "kind": "HSQC"}
    offsets = {"h": {"offset_ppm": {}}, "q": {"offset_ppm": {}}}

    def named(store, carbon=None):
        scans = {"h": {"peaks": peaks}, "q": {"peaks": [{"id": "x", "positions": [.07, carbon], "magnitude": 1.}]}}
        return knowns._grease(store, [proton] + ([hsqc] if carbon else []), scans, offsets, "chloroform", set())

    alone = named(Store())
    assert [item["owner"] for item in alone] == ["silicone grease"] and "if it was added as the internal standard" in alone[0]["why"]
    assert named(Store(["C[Si](C)(C)O[Si](C)(C)C"])) == [] and named(Store(["CC(C)(C)[Si](C)(C)OCc1ccccc1"])) == []   # the standard, a silyl ether
    assert named(Store(["CCO"])) != []
    assert [item["owner"] for item in named(Store(), 1.3)] == ["silicone grease"] and named(Store(), 1.9) == []   # the carbon decides


def test_the_residual_solvent_anchors_on_the_line_conditioning_fitted_not_on_a_neighbour(tmp_path):
    # CDCl3's residual line sits in an exclusion window, so its picked peak is set aside; conditioning fitted it at 7.26.
    # A made-up compound's singlet 0.06 ppm below must not be taken for it (that moved every known +0.06 ppm)
    with tube(tmp_path, [peak(7.199, 500., "thiol"), peak(1.62, 2e4, "water")], standard=BENZENE) as store:
        screen = store.list("spectral-screen")[-1]
        screen["scans"][0]["medium"] = [{"ppm": 7.26, "height": 1e6, "owner": knowns._residual("chloroform")["name"]}]
        store.put("spectral-screen", screen)
        found = knowns.reference(store, "s")["h"]
        assert found["offset_ppm"]["1H"] == pytest.approx(0., abs=1e-9) and found["anchor"] == knowns._residual("chloroform")["name"]


def test_a_spectrum_processing_referenced_on_its_residual_solvent_has_that_line_at_its_table_shift(tmp_path):
    # in a mixed medium conditioning's residual line moves (7.31 here); the spectrum was referenced on the residual when
    # it was processed, so the residual sets no offset
    with tube(tmp_path, [peak(7.199, 500., "thiol")], standard=BENZENE) as store:
        screen = store.list("spectral-screen")[-1]
        screen["scans"][0]["medium"] = [{"ppm": 7.31, "height": 1e6, "owner": knowns._residual("chloroform")["name"]}]
        store.put("spectral-screen", screen)
        store.put("spectrum-processing", {"id": "p", "experiment_id": "h", "alignment_status": "aligned", "alignment_ppm": -.02})
        assert knowns.reference(store, "s")["h"]["offset_ppm"]["1H"] == pytest.approx(0., abs=1e-12)


def test_water_is_one_line_the_tallest_within_its_reach(tmp_path):
    # a ring's CH2 multiplets fill 1.42-1.60 beside water at 1.62: only the tallest line there is water's
    lines = [peak(1.42 + .02 * step, 300., f"ch2-{step}") for step in range(10)] + [peak(1.62, 2e5, "water")]
    with tube(tmp_path, lines, standard=BENZENE) as store:
        named = [item["peak_id"] for item in knowns.explained(store, "s") if item["owner"] == knowns.WATER]
        assert named == ["water"]


THF = "C1CCOC1"


def thf_tube(tmp_path, hsqc=(), c_peaks=(), h_peaks=()):
    """An evaporated crude in CDCl3 whose scheme names THF (3.76 / 67.97, 1.85 / 25.62, both CH2) as the reaction solvent."""
    store = tube(tmp_path, list(h_peaks), list(c_peaks), hsqc=list(hsqc), standard=BENZENE)
    store.put("reaction", {"id": "r", "solvents": [THF], "reagents": [THF]})
    store.put("candidate", {"id": "THF", "name": "THF", "smiles": THF})
    return store


def test_a_reaction_solvent_the_edited_hsqc_does_not_show_anchors_nothing_and_explains_nothing(tmp_path):
    # the left-over alcohol's CH-OH (positive: a CH) sits 1 ppm from THF's O-CH2 carbon, and a CH2 near its other pair:
    # THF's O-CH2 has no negative cross-peak, so THF is absent and the 13C lines near its shifts are not moved onto it
    hsqc = [cross(7.20, 128.4, 5e4, "ar"), cross(3.77, 67.0, 8e3, "alcohol-ch"), cross(1.92, 25.35, -4e4, "ch2")]
    carbons = [peak(68.6, 300., "c68"), peak(25.3, 3e3, "c25"), *(peak(77.16 + offset, 5e3, f"cd{index}") for index, offset in
                                                                 enumerate((-32 / 100.6, 0, 32 / 100.6)))]
    with thf_tube(tmp_path, hsqc, carbons) as store:
        screen = store.list("spectral-screen")[-1]
        scans = {scan["experiment_id"]: scan for scan in screen["scans"]}
        state = knowns.solvent_states(store.list("experiment"), scans, "chloroform", [THF])[THF]
        assert state["state"] == "absent" and state["by"] == "HSQC" and len(state["missing"]) == 2
        found = knowns.reference(store, "s")
        assert "tetrahydrofuran" not in found["c"]["anchor"] and found["c"]["offset_ppm"]["13C"] == pytest.approx(0., abs=1e-9)
        assert not [item for item in knowns.explained(store, "s") if item["owner"] == "THF"]


def test_a_reaction_solvent_with_its_ch2_cross_peaks_at_one_offset_is_verified_and_anchors(tmp_path):
    hsqc = [cross(7.20, 128.4, 5e4, "ar"), cross(3.76 - .03, 67.97 - .2, -9e5, "o-ch2"), cross(1.85 - .03, 25.62 - .2, -9e5, "ch2")]
    with thf_tube(tmp_path, hsqc) as store:
        found = knowns.reference(store, "s")["hsqc"]
        assert found["anchors"]["13C"] == "tetrahydrofuran" and found["offset_ppm"]["13C"] == pytest.approx(.2, abs=1e-6)


def test_a_reaction_solvent_seen_in_a_1h_spectrum_alone_is_not_verified_and_sets_no_offset(tmp_path):
    # two lines at THF's places, read 0.05 low, are matched by position only: another compound's lines could fill them
    with thf_tube(tmp_path, h_peaks=[peak(3.76 - LOW_H, 1e4, "a"), peak(1.85 - LOW_H, 1e4, "b"), peak(7.26, 500., "chcl3")]) as store:
        screen = store.list("spectral-screen")[-1]
        screen["scans"] = [scan for scan in screen["scans"] if scan["experiment_id"] == "h"]
        store.put("spectral-screen", screen)
        state = knowns.solvent_states(store.list("experiment"), {"h": screen["scans"][0]}, "chloroform", [THF])[THF]
        assert state["state"] == "unverified"
        assert knowns.reference(store, "s")["h"]["anchor"] != "tetrahydrofuran"


def test_a_listed_silyl_methyl_keeps_a_line_at_zero_from_being_taken_for_tms():
    from types import SimpleNamespace
    listed = lambda *smiles: SimpleNamespace(list=lambda kind: [{"smiles": s} for s in smiles] if kind == "candidate" else [])   # noqa: E731
    assert knowns._silyl_listed(listed("CC(C)(C)[Si](C)(C)OCc1ccccc1"))   # a TBS ether: its SiMe2 near 0.05
    assert not knowns._silyl_listed(listed("C[Si](C)(C)C", "C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C", "CCO"))   # TMS, grease
