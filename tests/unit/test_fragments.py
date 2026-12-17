"""Fragments are built from synthetic HSQC, COSY and multiplet data with known structure, then checked against compounds."""
from reactionnmr.analysis import AnalysisController
from reactionnmr.fragments import candidate_text, explain, j_classes, observe
from reactionnmr.multispectral import _expanded
from reactionnmr.store import Store

E_CINNAMATE, Z_CINNAMATE = "COC(=O)/C=C/c1ccccc1", r"COC(=O)/C=C\c1ccccc1"


def hsqc(*peaks):   # (H, C, sign): an edited HSQC with CH2 negative
    return {"kind": "HSQC", "peaks": [{"positions": [h, c], "intensity": sign} for h, c, sign in peaks]}


def multiplet(ppm, category, couplings, resolved=True):
    return {"ppm": ppm, "category": category, "couplings_hz": couplings, "support_eligible": resolved}


def ethyl_spectra():
    """Ethyl acetate's CH2 (4.12) and CH3 (1.26) coupled; an acetyl CH3; a lone trans-alkene doublet; a stray 7 Hz triplet."""
    scans = [hsqc((4.12, 60.5, -1.), (1.26, 14.2, 1.), (2.04, 21.0, 1.), (7.30, 128.5, 1.)),   # the aromatic CH fixes the sign
             {"kind": "COSY", "peaks": [{"positions": [4.12, 1.26]}, {"positions": [1.26, 4.12]}]},
             {"kind": "HMBC", "peaks": [{"positions": [2.04, 171.0]}]}]
    multiplets = [multiplet(4.12, "q", [7.1, 7.1, 7.1]), multiplet(1.26, "t", [7.1, 7.1]), multiplet(6.44, "d", [16.0]),
                  multiplet(.90, "t", [7.0, 7.0]), multiplet(3.50, "m", [], resolved=False)]
    return observe(scans, multiplets)


def test_a_coupling_places_its_hydrogen_only_where_its_size_allows():
    assert j_classes(16.0, 6.44) == {"trans CH=CH"}
    assert j_classes(12.6, 5.95) == {"cis CH=CH", "trans CH=CH"}   # methyl (Z)-cinnamate's own coupling
    assert j_classes(7.5, 7.30) == {"cis CH=CH", "aromatic ortho"}
    assert j_classes(2.0, 7.10) == {"aromatic meta"}
    assert j_classes(7.1, 1.26) == set()   # an sp3 coupling says nothing about position here


def compound(store, smiles, name, shifts):
    """A listed compound with a prediction giving each carbon (by atom index) its (H, C) shift."""
    controller = AnalysisController(store)
    candidate = controller.add_structure(smiles, name)
    molecule = store.get("molecule", candidate["molecule_id"])
    expanded, lookup = _expanded(molecule)
    ids = {index: identifier for identifier, index in lookup.items()}
    proton, carbon = [], []
    for index, (h, c) in shifts.items():
        hydrogens = [ids[n.GetIdx()] for n in expanded.GetAtomWithIdx(index).GetNeighbors() if n.GetAtomicNum() == 1]
        proton.append({"shift_ppm": h, "atom_ids": hydrogens})
        carbon.append({"shift_ppm": c, "atom_ids": [ids[index]]})
    source = {"bundle": {"resonances": {"1H": proton, "13C": carbon}}}
    return candidate, molecule, source


def test_compounds_hold_a_fragment_only_when_shifts_geometry_and_bonds_all_fit(tmp_path):
    observed = ethyl_spectra()
    with Store(tmp_path / "fragments.rnmr") as store:
        ethyl = compound(store, "CCOC(C)=O", "Ethyl acetate", {1: (4.10, 61.0), 0: (1.25, 14.1), 4: (2.03, 21.0)})
        # Butyl acetate: OCH2 and CH3 at the right shifts, but three bonds apart, too far for their COSY peak.
        butyl = compound(store, "CCCCOC(C)=O", "Butyl acetate", {3: (4.10, 61.0), 0: (1.26, 14.0), 1: (1.4, 19.2),
                                                                  2: (1.6, 30.7), 6: (2.03, 21.0)})
        trans = compound(store, E_CINNAMATE, "E", {4: (6.44, 117.8), 5: (7.69, 144.9)})
        cis = compound(store, Z_CINNAMATE, "Z", {4: (6.44, 119.0), 5: (6.94, 143.0)})   # Z given the E shifts on purpose
        unpredicted, _, _ = compound(store, "CCO", "Ethanol", {})
        entries = [ethyl, butyl, trans, cis]
        result = explain(observed, [entry[0] for entry in entries] + [unpredicted],
                         {entry[0]["id"]: entry[2] for entry in entries}, {entry[1]["id"]: entry[1] for entry in entries})
        assert result["by_fragment"] == {"F1": [trans[0]["id"]], "F2": [ethyl[0]["id"]]}   # geometry rules the Z isomer out
        assert result["unexplained"] == [] and result["unchecked"] == [unpredicted["id"]]
        assert candidate_text({**observed, **result}, ethyl[0]["id"]) == "Holds F2 of the 2 fragments the spectra establish."
        assert "another compound may hold them" in candidate_text({**observed, **result}, butyl[0]["id"])


def test_the_edited_hsqc_sign_is_read_from_aromatic_peaks_and_a_proton_links_to_its_clearly_nearest_peak():
    from reactionnmr.fragments import _unique

    flipped = observe([hsqc((7.30, 128.5, -1.), (4.12, 60.5, 1.), (1.26, 14.2, -1.))], [])   # phased the other way round
    assert [node["hydrogens"] for node in flipped["nodes"]] == ["CH or CH3", "CH2", "CH or CH3"]
    for peaks in ([(4.12, 60.5, 1.), (1.26, 14.2, -1.)], [(7.30, 128.5, 1.), (1.26, 14.2, 1.)]):   # no aromatic peak; one sign only
        assert all(node["hydrogens"] is None for node in observe([hsqc(*peaks)], [])["nodes"])
    nodes = [{"h": 7.644}, {"h": 7.674}]
    assert _unique(nodes, 7.650, .03) is nodes[0]   # 0.006 against 0.024 ppm away
    assert _unique(nodes, 7.659, .03) is None and _unique(nodes, 7.9, .03) is None   # equally near; out of reach


def test_an_aromatic_peak_of_the_minority_sign_is_never_called_a_ch2():
    # Three aromatic CH set the sign; a fourth aromatic peak of the other sign (noise, or a folded signal) stays unlabelled.
    nodes = observe([hsqc((7.30, 128.5, 1.), (7.60, 130.0, 1.), (8.10, 133.0, 1.), (8.22, 141.5, -1.), (4.12, 60.5, -1.))], [])["nodes"]
    labels = {node["h"]: node["hydrogens"] for node in nodes}
    assert labels[8.22] is None and labels[4.12] == "CH2" and labels[7.30] == "CH or CH3"
