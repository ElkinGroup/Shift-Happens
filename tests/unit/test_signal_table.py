"""The typed signal table and the unclaimed groups with their lookups: on the tarragon example (a published extract
fraction) and on made-up shifts. No private data."""

from reactionnmr import signal_table


def test_three_aromatic_multiplets_2_1_2_downfield_of_8_2_are_looked_up_as_nitrobenzene_in_the_shift_index():
    hits = signal_table._index_hits([7.549, 7.699, 8.232], [2, 1, 2])
    assert hits[0]["smiles"] == "O=[N+]([O-])c1ccccc1" and hits[0]["agrees"]["ratio"] is True
    assert all(hit["smiles"] != "O=[N+]([O-])c1ccccc1" for hit in signal_table._index_hits([7.549, 7.699, 8.232], [1, 1, 1]))   # in its ratio only


def test_the_shipped_example_gets_a_typed_table_and_groups_and_a_hit_is_proposed_once(tmp_path, monkeypatch):
    from reactionnmr import example, fragments
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.screening_workflow import saved_screen
    from reactionnmr.store import Store

    monkeypatch.setattr(fragments, "_LINES", {})   # this test's line fits are its own
    store = Store(example.unpack_example(tmp_path / "tarragon.rnmr", "tarragon"))
    own = store.list("analysis")[-1]["sample_id"]
    record = signal_table.build_table(store, own)
    items = record["spectra"][0]["items"]
    assert signal_table.table(store, own) == record and record["unit"]["by"] is None   # no internal standard in the example
    methanol = next(item for item in items if item["range_ppm"][0] - .01 <= 3.31 <= item["range_ppm"][1] + .01)
    assert methanol["owner"]["kind"] == "residual solvent"
    assert all({"id", "ppm", "range_ppm", "multiplicity", "couplings_hz", "area", "hydrogens", "relative", "owner"} <= set(item) for item in items)
    assert any(item["owner"] and item["owner"]["kind"] == "known" and item["owner"]["name"] == "H grease" for item in items)
    # every multiplet whose tallest line stands 5 times the noise is an item, none cut by another's size
    assert min(item["snr"] for item in items) >= 5. and any(item["snr"] < 10. for item in items)
    found = signal_table.build_groups(store, own, saved_screen(store, own))
    assert found["groups"] and signal_table.groups(store, own) == found
    owned = {item["id"] for item in items if item["owner"]}
    assert not any(set(group["items"]) & owned for group in found["groups"])   # no group holds a line a known accounts for
    lone = next(group for group in found["groups"] if len(group["items"]) == 1)
    lone["lookup"] = signal_table._residue_hits([2.164], ["s"], "chloroform")   # made-up: a lone line's hit is kept, never listed
    group = found["groups"][0] if len(found["groups"][0]["items"]) > 1 else dict(found["groups"][0], items=["M1", "M2"])
    found["groups"][0] = group
    group["lookup"] = signal_table._index_hits([7.549, 7.699, 8.232], [2, 1, 2])   # made-up: as if it were nitrobenzene's 2:1:2
    store.put(signal_table.GROUPS, found)
    listed = signal_table.propose(store, AnalysisController(store), own)
    assert [item["origin"] for item in listed] == ["lookup"] and listed[0]["evidence"]["group"] == group["id"]
    assert signal_table.groups(store, own)["groups"][0]["proposed"] == listed[0]["id"]
    assert signal_table.propose(store, AnalysisController(store), own) == []   # listed once


def test_one_lookup_names_a_set_of_signals_for_any_caller():
    assert signal_table.lookup([2.164], ["s"], [None], "chloroform", snr=1488.)[0]["name"] == "acetone"
    assert signal_table.lookup([2.164], ["s"], [None], "chloroform", snr=50.) == []   # a small lone line names nothing
    assert signal_table.lookup([7.549, 7.699, 8.232], ["t", "t", "d"], [2, 1, 2], "chloroform")[0]["smiles"] == "O=[N+]([O-])c1ccccc1"


def test_the_claims_record_decides_what_is_claimed_when_there_is_one(tmp_path, monkeypatch):
    import sys
    import types
    from reactionnmr import example, fragments
    from reactionnmr.screening_workflow import saved_screen
    from reactionnmr.store import Store

    monkeypatch.setattr(fragments, "_LINES", {})
    store = Store(example.unpack_example(tmp_path / "tarragon.rnmr", "tarragon"))
    own = store.list("analysis")[-1]["sample_id"]
    items = signal_table.build_table(store, own)["spectra"][0]["items"]
    unowned = [item["id"] for item in items if item["owner"] is None]
    fake = types.ModuleType("reactionnmr.claims")   # made-up: every unowned item but the first is claimed
    fake.claimed = lambda store, sample_id: {identifier: ["a compound"] for identifier in unowned[1:]}
    fake.METHOD = "made-up"   # the comparison reads the version of the claim rules into its key
    monkeypatch.setitem(sys.modules, "reactionnmr.claims", fake)
    import reactionnmr
    monkeypatch.setattr(reactionnmr, "claims", fake, raising=False)
    found = signal_table.build_groups(store, own, saved_screen(store, own))
    assert found["claimed_by"] == "claims"
    assert {identifier for group in found["groups"] for identifier in group["items"]} <= {unowned[0]}


def test_the_table_holds_the_13c_and_2d_signals_with_the_maps_artefacts_owned(tmp_path, monkeypatch):
    """The natural-product example's HSQC and HMBC: every cross-peak the scan keeps is an item, and what its cleaning took
    out stands beside them owned "artefact" with the rule that took it."""
    from reactionnmr import example, fragments
    from reactionnmr.store import Store

    monkeypatch.setattr(fragments, "_LINES", {})
    with Store(example.unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        own = store.list("analysis")[-1]["sample_id"]
        record = signal_table.build_table(store, own)
    maps = {entry["kind"].upper(): entry for entry in record["other_spectra"] if len(entry["isotopes"]) == 2}
    assert {"HSQC", "HMBC"} <= set(maps) and maps["HSQC"]["items"][0]["id"] == "Q1" and maps["HMBC"]["items"][0]["id"] == "B1"
    for entry in maps.values():
        assert all({"id", "ppm", "ppm2", "snr", "owner"} <= set(item) for item in entry["items"])
        assert all(item["owner"] is None or item["owner"]["kind"] == "artefact" for item in entry["items"])


def test_an_unresolved_multiplet_is_cut_into_one_multiplet_per_item():
    """Made-up lines at 600 MHz: a 9 H singlet with its two shoulders among small lines stands alone, and a run wider
    than MULTIPLET_HZ is cut at its largest gap."""
    mhz, width = 600., .0023
    ppms = [1.192, 1.197, 1.204, 1.2085, 1.3085, 1.3145, 1.3211, 1.330]
    heights = [77., 374., 79., 786., 228., 6624., 802., 300.]
    pieces = signal_table._pieces(ppms, heights, mhz, width)
    assert ([4, 5, 6], True) in pieces   # the singlet keeps its shoulders
    assert all((ppms[run[-1]] - ppms[run[0]]) * mhz <= signal_table.MULTIPLET_HZ for run, _ in pieces)
    row = {"category": "m", "line_ppm": ppms, "line_height": heights, "line_area": heights, "range_ppm": [ppms[0] - width, ppms[-1] + width],
           "integral": 100., "ppm": 1.26, "height": 6624., "couplings_hz": []}
    split = signal_table._split(row, mhz, .4)
    assert abs(sum(piece["integral"] for piece in split) - 100.) < 1e-9
    kept = signal_table._split(row, mhz, .4, least=500.)   # a piece too small to be an item gives its area to the others
    assert all(piece["height"] >= 500. for piece in kept) and len(kept) < len(split) and abs(sum(piece["integral"] for piece in kept) - 100.) < 1e-9
    assert next(piece for piece in split if piece["height"] == 6624.)["category"] == "s"


def test_a_known_owns_lines_not_the_item_unless_its_lines_hold_most_of_it():
    def item(lines, multiplicity="m"):
        return {"multiplicity": multiplicity, "range_ppm": [lines[0][0] - .002, lines[-1][0] + .002],
                "lines": [{"ppm": ppm, "height": area, "area": area} for ppm, area in lines]}
    ethyl = {"name": "Ethyl acetate", "kind": "known"}
    satellite = {"name": "satellite of the peak at 3.00 ppm", "kind": "satellite"}
    knowns = [(4.0947, ethyl, None, None), (4.1126, ethyl, None, None), (4.1304, ethyl, None, None),   # three of four lines picked
              (1.25, ethyl, None, None), (3.115, satellite, None, ("satellite", 3.0)), (3.215, satellite, None, ("satellite", 3.0))]
    quartet, wide, small, large, parent = signal_table.own_lines([
        item([(4.0947, 1974.), (4.1126, 5905.), (4.1304, 5831.), (4.1483, 1902.)], "q"),
        item([(1.25, 100.), (1.3145, 6624.)]),   # a known's line beside a real singlet
        item([(3.115, 50.)]), item([(3.215, 8000.)]), item([(3.0, 10000.)])], knowns)
    assert quartet["owner"] == ethyl and all(line["owner"] == ethyl for line in quartet["lines"])
    assert wide["owner"] is None and [line["owner"] for line in wide["lines"]] == [ethyl, None]
    assert small["owner"] == satellite and large["owner"] is None   # a satellite owns only a line of its size
