from rdkit import Chem

from reactionnmr import common_impurities, compound_lookup


def canonical(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def predicted(smiles):
    """A library compound's own predicted cross-peaks, in ppm."""
    index = compound_lookup.library()
    place = index["where"][canonical(smiles)]
    span = slice(index["start"][place], index["start"][place + 1])
    return [[float(h) * compound_lookup.UNITS[0], float(c) * compound_lookup.UNITS[1]] for h, c in zip(index["h"][span], index["c"][span])]


def test_a_whole_group_near_its_prediction_is_proposed_as_this_or_a_close_relative():
    acetanilide = canonical("CC(=O)Nc1ccccc1")
    group = [[h + .05, c - .4] for h, c in predicted(acetanilide)]
    assert len(group) == 4
    found = compound_lookup.proposals([{"label": "fragment F1", "positions": group}])
    assert len(found) == 1 and found[0]["label"] == "fragment F1" and found[0]["close"] >= 1 and found[0]["positions"] == group
    first = found[0]["candidates"][0]
    assert first["smiles"] == acetanilide and first["source"] == compound_lookup.SOURCE and not first["measured"]
    assert first["score"] <= compound_lookup.LIMIT and "close relative" in first["reason"] and "4 cross-peaks" in first["reason"]
    assert len(found[0]["candidates"]) <= compound_lookup.SHOWN


def test_a_compound_already_listed_is_not_proposed_again():
    acetanilide = canonical("CC(=O)Nc1ccccc1")
    found = compound_lookup.proposals([{"label": "a group", "positions": predicted(acetanilide)}], listed={acetanilide})
    assert all(item["smiles"] != acetanilide for group in found for item in group["candidates"])


def test_a_residue_table_compound_is_judged_on_its_measured_shifts_in_the_samples_solvent():
    toluene = next(compound for compound in common_impurities.library()["compounds"] if compound["name"] == "toluene")
    measured = common_impurities.measured(toluene, "chloroform")[0]
    assert len(measured) == 4
    found = compound_lookup.proposals([{"label": "a group", "positions": measured}], solvent="chloroform")
    first = found[0]["candidates"][0]
    assert first["smiles"] == canonical("Cc1ccccc1") and first["measured"] and first["score"] == 0 and "measured" in first["reason"]
    without = compound_lookup.holders(measured)   # no solvent given: the prediction stands
    assert not any(item["measured"] for item in without)


def test_groups_are_read_from_fragments_and_from_signals_that_changed_alike():
    observed = {"nodes": [{"id": 0, "h": 7.4, "c": 120.}, {"id": 1, "h": 7.2, "c": 129.}, {"id": 2, "h": 2.1, "c": None}, {"id": 3, "h": 3.9, "c": 64.}],
                "fragments": [{"id": "F1", "nodes": [0, 1, 2]}, {"id": "F2", "nodes": [3]}]}
    assert compound_lookup.fragment_groups(observed) == [{"label": "fragment F1", "positions": [[7.2, 129.], [7.4, 120.]]},
                                                         {"label": "fragment F2", "positions": [[3.9, 64.]]}]
    assert [group["label"] for group in compound_lookup.fragment_groups(observed, only={"F2"})] == ["fragment F2"]
    changed = [{"unchanged": True, "factor": 1., "rows": [{"range_ppm": [7.6, 7.7]}]},
               {"unchanged": False, "factor": .3, "rows": [{"range_ppm": [7.38, 7.42]}, {"range_ppm": [2.0, 2.2]}]}]
    found = compound_lookup.change_groups(changed, [[7.4, 120.], [7.65, 127.], [2.1, 24.], [3.9, 64.]])
    assert len(found) == 1 and found[0]["positions"] == [[2.1, 24.], [7.4, 120.]] and "0.3-fold" in found[0]["label"]
