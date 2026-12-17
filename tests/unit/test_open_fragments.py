"""Open signals read as fragments: made-up multiplet tables of textbook molecules, integrals in hydrogens."""
from reactionnmr.fragments import read, signals, spin_systems
from reactionnmr.multiplets import read as read_lines


def row(ppm, category, couplings, integral, **more):
    return {"ppm": ppm, "range_ppm": [ppm - .02, ppm + .02], "category": category, "couplings_hz": couplings, "integral": integral, **more}


def hsqc(*peaks):   # (H, C, sign): an edited HSQC with CH2 negative; an aromatic peak fixes the sign
    return {"kind": "HSQC", "experiment_id": "hsqc", "peaks": [{"positions": [h, c], "intensity": sign} for h, c, sign in peaks]}


def hmbc(*peaks):
    return {"kind": "HMBC", "experiment_id": "hmbc", "ranges_ppm": [[0., 10.], [0., 220.]],
            "peaks": [{"positions": [h, c], "intensity": 1.} for h, c in peaks]}


def cosy(*peaks):
    return {"kind": "COSY", "experiment_id": "cosy", "peaks": [{"positions": [a, b]} for a, b in peaks]}


def test_ethyl_acetate_from_a_1h_spectrum_alone_gives_an_ethyl_group_on_a_heteroatom_and_no_fragment_for_the_lone_singlet():
    found = read([row(4.12, "q", [7.1] * 3, 2.0), row(2.05, "s", [], 3.0), row(1.26, "t", [7.1] * 2, 3.0)])
    assert [fragment["name"] for fragment in found] == ["ethyl"]
    ethyl = found[0]
    assert ethyl["smiles"] == "*CC" and ethyl["smarts"] == "[CH2][CH3]" and ethyl["hydrogens"] == 5 and ethyl["unit"] == 1.0
    assert "the carbon at 4.12 ppm is on oxygen, nitrogen or a halogen" in ethyl["text"]
    assert {signal["ppm"] for signal in ethyl["signals"]} == {4.12, 1.26} and ethyl["id"] == "S1"


def test_two_triplets_of_equal_coupling_whose_integrals_are_in_no_whole_number_ratio_are_not_one_system():
    propyl = [row(1.00, "t", [7.4] * 2, 3.0), row(1.68, "q", [7.5] * 3, 2.0, sextet_inner=True), row(2.88, "t", [7.5] * 2, 2.1)]
    found = read(propyl + [row(3.65, "t", [7.4] * 2, 1.4)])   # the stray triplet is 1.4 H: neither one nor two
    assert [fragment["name"] for fragment in found] == ["n-propyl"]
    text = found[0]["text"]
    assert found[0]["smiles"] == "*CCC" and "the inner lines of a sextet" in text
    assert "the carbon at 2.88 ppm is on a hydrogen-free electron-poor carbon (C=O, C=N or aromatic)" in text
    assert "No aromatic signal of its amount" in text
    nodes = signals(propyl, [])
    system = spin_systems(nodes)[0]
    assert system["counts"] == {0: 3, 1: 2, 2: 2} and sorted(link[:2] for link in system["links"]) == [[0, 1], [1, 2]]
    # the same three multiplets with the middle one twice too large are not forced into a chain
    assert read([row(1.00, "t", [7.4] * 2, 3.0), row(1.68, "q", [7.5] * 3, 4.9), row(2.88, "t", [7.5] * 2, 2.1)]) == []


def test_4_methoxybenzaldehyde_gives_a_para_ring_an_aldehyde_and_a_methyl_group_on_oxygen_tied_by_hmbc():
    scans = [hsqc((7.84, 131.9, 1.), (7.00, 114.3, 1.), (3.88, 55.6, 1.), (9.88, 190.7, 1.), (4.50, 70., -1.)), cosy((7.84, 7.00)),
             hmbc((3.88, 164.6), (9.88, 131.9), (9.88, 129.9), (7.84, 190.7), (7.84, 164.6), (7.00, 129.9), (7.00, 164.6))]
    found = read([row(9.88, "s", [], 1.0), row(7.84, "d", [8.8], 2.0), row(7.00, "d", [8.8], 2.0), row(3.88, "s", [], 3.0)], scans)
    by_name = {fragment["name"]: fragment for fragment in found}
    assert set(by_name) == {"para-disubstituted benzene ring", "aldehyde", "methyl", "CH2 group"}   # the CH2 only fixes the map's sign
    ring, aldehyde, methyl = (by_name[name] for name in ("para-disubstituted benzene ring", "aldehyde", "methyl"))
    assert ring["smiles"] == "*c1ccc(*)cc1" and ring["hydrogens"] == 4
    assert aldehyde["smiles"] == "*C=O" and aldehyde["ties"] == [ring["id"]]
    assert "the carbon at 3.88 ppm is on oxygen" in methyl["text"] and "an sp2 carbon at 164.6 ppm" in methyl["text"]
    assert {item["c"] for item in ring["reaches"]} == {164.6, 129.9} and ring["ties"] == [aldehyde["id"]]


def test_styrene_gives_a_vinyl_group_and_a_monosubstituted_phenyl_from_couplings_alone():
    found = read([row(7.41, "d", [7.5], 2.0), row(7.32, "t", [7.5] * 2, 2.0), row(7.25, "t", [7.3] * 2, 1.0),
                  row(6.72, "dd", [17.6, 10.9], 1.0), row(5.75, "d", [17.6], 1.0), row(5.24, "d", [10.9], 1.0)])
    by_name = {fragment["name"]: fragment for fragment in found}
    assert set(by_name) == {"vinyl", "monosubstituted phenyl"}
    assert by_name["vinyl"]["smiles"] == "*C=C" and by_name["monosubstituted phenyl"]["smiles"] == "*c1ccccc1"
    assert "No aromatic signal" not in by_name["vinyl"]["text"]   # the ring's hydrogens are there in its amount


def test_isopropylbenzene_gives_an_isopropyl_group_of_six_and_one_hydrogens():
    found = read([row(7.25, "m", [], 5.0), row(2.90, "sept", [6.9] * 6, 1.0), row(1.25, "d", [6.9], 6.0)])
    assert [fragment["name"] for fragment in found] == ["isopropyl"]   # an unresolved aromatic multiplet alone names no ring
    assert found[0]["smiles"] == "*C(C)C" and found[0]["hydrogens"] == 7
    assert "the carbon at 2.90 ppm is on a hydrogen-free electron-poor carbon" in found[0]["text"]


def test_a_1_2_4_ring_from_cosy_and_a_one_hydrogen_ch_that_is_never_called_methyl():
    maps = [hsqc((7.70, 138.0, 1.), (7.50, 136.0, 1.), (6.90, 124.0, 1.), (6.80, 46.5, -1.)), cosy((7.70, 7.50), (7.50, 6.90))]
    rows = [row(7.70, "d", [2.2], 1.0), row(7.50, "dd", [8.5, 2.2], 1.0), row(6.90, "d", [8.5], 1.0), row(6.80, "s", [], .95),
            row(6.78, "m", [], .05)]   # a small multiplet beside the singlet: the cross-peak stands for the singlet
    found = read(rows, maps)
    ring = next(fragment for fragment in found if "ring" in fragment["name"])
    assert ring["name"] == "1,2,4-trisubstituted benzene ring" and ring["smiles"] == "*c1ccc(*)c(*)c1"
    lone = next(fragment for fragment in found if fragment is not ring)
    # a CH2 sign above 6 ppm is not believed and nothing counts the hydrogen: the plain observation, no name, no structure
    assert lone["name"] == "C–H at 6.80 / 46.5 ppm, hydrogen count open" and lone["smiles"] is None and lone["hydrogens"] is None
    tied = read(rows, maps + [hmbc((6.90, 46.5), (6.80, 124.0))])   # HMBC ties it to the ring: still an observation, with what the integral says
    lone = next(fragment for fragment in tied if "ring" not in fragment["name"])
    assert lone["name"] == "C–H at 6.80 / 46.5 ppm, hydrogen count open" and lone["smiles"] is None and lone["ties"] == [ring["id"]]
    assert "1 H by its integral if it belongs with the fragments the HMBC ties it to" in lone["text"]
    assert not any("methyl" in fragment["name"] for fragment in found + tied)


def test_ring_hydrogens_whose_couplings_do_not_decide_the_pattern_are_given_as_observed_and_a_ch_far_downfield_is_no_methyl():
    maps = [hsqc((7.90, 131.0, 1.), (7.45, 126.0, 1.), (4.70, 56.0, 1.), (3.40, 38.0, -1.)), cosy((7.90, 7.45), (4.70, 3.40))]
    found = read([row(7.90, "m", [], 2.0), row(7.45, "m", [], 2.1), row(4.70, "m", [], 1.0), row(3.40, "m", [], 2.0)], maps)
    ring = next(fragment for fragment in found if "aromatic" in fragment["name"])
    assert ring["name"] == "aromatic hydrogens coupled to each other, ring pattern open" and ring["smiles"] is None
    chain = next(fragment for fragment in found if fragment is not ring)
    assert chain["smiles"] == "*CC(*)*" and chain["hydrogens"] == 3   # the CH at 4.70 / 56.0 is one hydrogen, never a methyl group


def test_a_triplet_in_a_crowded_stretch_and_a_triplet_with_a_shoulder_are_still_triplets():
    def line(hz, height, width=1.3):
        return {"ppm": hz / 400., "height": height, "area": height * width, "width_ppm": width / 400.}

    crowded = [line(356., 60.), line(362.8, 130.), line(369.6, 60.), line(381., 12.), line(388., 12.),   # a 6.8 Hz triplet, weak lines,
               line(394.8, 136.), line(402.2, 300.), line(409.6, 150.),                                  # then a 7.4 Hz triplet
               line(1145.7, 87.), line(1151.9, 37.), line(1153.2, 83.), line(1154.4, 44.), line(1160.8, 82.),   # centre line fitted as three
               line(659., 40.), line(666.5, 76.), line(674., 75.), line(681.5, 38.)]                     # four inner lines of a sextet
    rows = {round(found["ppm"], 2): found for found in read_lines(crowded, 400., .4, 1.4)}
    assert rows[1.01]["category"] == "t" and abs(rows[1.01]["couplings_hz"][0] - 7.4) < .1
    assert rows[0.91]["category"] == "t" and abs(rows[0.91]["couplings_hz"][0] - 6.8) < .1
    assert rows[2.88]["category"] == "t" and abs(rows[2.88]["couplings_hz"][0] - 7.55) < .1
    assert rows[1.68]["category"] == "q" and rows[1.68]["sextet_inner"]


def test_the_entry_point_reads_the_tarragon_example_and_keeps_its_line_fit_with_the_experiment(tmp_path, monkeypatch):
    from reactionnmr import deconvolution, example, fragments
    from reactionnmr.store import Store

    store = Store(example.unpack_example(tmp_path / "tarragon.rnmr", "tarragon"))
    kept = len(store.list("line-fit"))   # the example carries its fit (an older method's may stand beside it)
    found = fragments.open_fragments(store)
    assert found and all({"id", "text", "per_standard", "signals", "name", "smiles", "smarts"} <= set(fragment) for fragment in found)
    proton = next(record["id"] for record in store.list("experiment") if record["isotopes"] == ["1H"])
    # the listed ethers' O-CH3 at 3.74 is assigned, so it is no open fragment; the methyl on oxygen at 3.82 is one
    assert not any(fragment["smiles"] == "*C" and abs(signal["ppm"] - 3.74) < .02 for fragment in found for signal in fragment["signals"])
    methyl = next(fragment for fragment in found if fragment["smiles"] == "*C" and round(fragment["signals"][0]["ppm"], 2) == 3.83)
    assert methyl["name"] == "methyl" and [signal["ppm2"] for signal in methyl["signals"] if signal["experiment_id"] == proton] == [None]
    assert {round(signal["ppm2"], 1) for signal in methyl["signals"] if signal["experiment_id"] != proton} == {55.2, 166.2}   # its HSQC and HMBC peaks
    assert methyl["per_standard"] is None   # the example has no internal standard
    assert len(store.list("line-fit")) == kept   # the shipped fit was read, not made again
    fragments._LINES.clear()   # as in another process: the saved fit is read, nothing is fitted again
    monkeypatch.setattr(deconvolution, "fit_lines", lambda *args, **kwargs: 1 / 0)
    again = fragments.open_fragments(store, screen=None)
    assert [fragment["text"] for fragment in again] == [fragment["text"] for fragment in found]
