"""Signals that change together between two tubes, on line lists whose compounds are known exactly."""
import numpy as np
import pytest

from reactionnmr import tube_changes

MHZ = 600.
J = 7. / MHZ


def fit(signals, shift=0.):
    """A line fit holding ``(ppm, area, lines)`` signals: singlets, or first-order multiplets 7 Hz apart."""
    weights = {1: [1.], 2: [1., 1.], 3: [1., 2., 1.], 4: [1., 3., 3., 1.]}
    lines = [{"ppm": ppm + shift + (k - (count - 1) / 2) * J, "area": area * weight / sum(weights[count]), "width_ppm": .002}
             for ppm, area, count in signals for k, weight in enumerate(weights[count])]
    return {"lines": lines, "line_width_ppm": .002, "noise_sigma": 1e-4}   # smallest detectable line: about 2e-6


def test_signals_of_one_compound_share_a_group_and_new_and_gone_signals_have_none():
    # Standard 6.10 (unchanged); A at 9.00 and 4.47 rises x2.4; B at 8.47 and 4.29 stays; C at 2.92 goes; D at 7.00 is new.
    before = fit([(6.10, 3., 1), (9.00, .05, 2), (4.47, .10, 4), (8.47, .30, 2), (4.29, .30, 4), (2.92, .40, 1)])
    after = fit([(6.10, 3., 1), (9.00, .12, 2), (4.47, .25, 4), (8.47, .31, 2), (4.29, .29, 4), (7.00, .20, 2)], shift=.02)
    result = tube_changes.compare(before, after, MHZ, units=(1., 1.))
    assert result["offset_ppm"] == pytest.approx(-.02, abs=.0003)
    found = tube_changes.groups(result["rows"])
    shifts = [sorted(round(float(np.mean(row["range_ppm"])), 2) for row in group["rows"]) for group in found]
    assert shifts == [[4.29, 6.10, 8.47], [4.47, 9.00]] and [group["unchanged"] for group in found] == [True, False]
    assert found[1]["factor"] == pytest.approx(2.45, abs=.06)
    states = {round(float(np.mean(row["range_ppm"])), 2): row["state"] for row in result["rows"]}
    assert states[2.92] == "gone" and states[7.00] == "new"
    ledger = tube_changes.ledger(result["rows"])
    assert ledger["lost"] == pytest.approx(.41, abs=.01) and ledger["gained"] == pytest.approx(.43, abs=.01)


def test_a_multiplet_that_hides_a_second_compound_falls_apart():
    # A doublet that doubled, with another compound's unchanged singlet 5 Hz from one of its lines.
    before = fit([(7.50, 1., 2), (7.50 + J / 2 + 5 / MHZ, 1., 1), (3.0, 3., 1)])
    after = fit([(7.50, 2., 2), (7.50 + J / 2 + 5 / MHZ, 1., 1), (3.0, 3., 1)])
    factors = sorted(round(row["factor"], 2) for row in tube_changes.compare(before, after, MHZ)["rows"] if row["state"] == "both")
    assert factors == [1., 1., 2.]


def test_a_signal_that_moved_is_not_reported_as_gone_and_new():
    before = fit([(7.94, 2., 3), (3.0, 3., 1), (1.0, 3., 1), (5.0, 1., 1), (6.0, 1., 1)])
    after = fit([(7.98, 2.1, 3), (3.0, 3., 1), (1.0, 3., 1), (5.0, 1., 1), (6.0, 1., 1)])
    rows = tube_changes.compare(before, after, MHZ)["rows"]
    assert {row["state"] for row in rows} == {"both"}
    moved, = [row for row in rows if row.get("moved_ppm")]
    assert moved["moved_ppm"] == pytest.approx(.04, abs=.002) and moved["factor"] == pytest.approx(1.05)


def test_signals_too_small_to_judge_are_left_out_of_the_groups():
    before, after = fit([(3.0, 3., 1), (5.0, 1e-5, 1)]), fit([(3.0, 3., 1), (5.0, 3e-5, 1)])
    states = [row["state"] for row in tube_changes.compare(before, after, MHZ)["rows"]]
    assert states == ["both", "small"]


def test_quartets_are_found_among_interleaved_lines_and_triplet_lines_are_not_singlets():
    quartets = fit([(4.05, .8, 4), (4.05 + J / 2, .3, 4), (4.48, .1, 4), (4.80, 1., 2)])
    found = tube_changes.pattern_signals(quartets, MHZ, [3.6, 5.0], 4)
    assert [round(signal["ppm"], 3) for signal in found] == [4.05, round(4.05 + J / 2, 3), 4.48]
    assert [round(signal["area"], 2) for signal in found] == [.8, .3, .1]
    singlets = fit([(2.39, 2., 1), (2.43, .9, 1), (2.60, 1., 3), (2.914, .2, 1), (2.931, .2, 1)])
    assert [round(signal["ppm"], 3) for signal in tube_changes.pattern_signals(singlets, MHZ, [2.0, 3.0], 1)] == [2.39, 2.43, 2.914, 2.931]


def test_label_groups_are_methyl_singlets_and_the_ch2_of_an_ethyl_on_oxygen_or_nitrogen():
    from rdkit import Chem

    def labels(smiles):
        mol = Chem.MolFromSmiles(smiles)
        found = tube_changes.label_groups(Chem.MolToMolBlock(mol), [f"atom-{atom.GetIdx()}" for atom in mol.GetAtoms()])
        return sorted((item["parent"], item["lines"]) for item in found)

    assert labels("CCOc1ccc(NC(C)=O)cc1") == [("atom-1", 4), ("atom-9", 1)]       # OCH2 and the acetyl CH3, not the ethyl's CH3
    assert labels("Cc1ccc(cc1)C(N)=O") == [("atom-0", 1)]
    assert labels("CCOC(=O)C(C)(C)C") == [("atom-1", 4), ("atom-6", 1), ("atom-7", 1), ("atom-8", 1)]
    assert labels("CCNC(C)=O") == [("atom-4", 1)]                                  # an N-H beside the CH2 splits it further
    assert labels("CCCC(C)O") == []                                                # no singlet, no ethyl on a heteroatom
