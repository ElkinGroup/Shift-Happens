"""Amounts of diastereomer families and look-alike sets of them (``isomers``), counted once in the flask and its balance."""
import pytest

from reactionnmr import claims, composition, flask_balance, isomers

FLAT = {"p1": "CC(=O)C1CCCC(C)CC1", "p2": "CC(=O)C1CCCCCC1C", "p3": "CC(=O)C1CCCCC(C)C1"}   # 3 regioisomers, C10H18O
DD = [{"item": "M3", "lines": [.8918, .9030], "area": 8.22, "group": "CH3"},          # two methyl doublets 2.4 Hz apart
      {"item": "M3", "lines": [.8877, .8987], "area": 4.98, "group": "CH3"}]
ITEMS = {"M3": {"id": "M3", "ppm": .8953, "area": 13.2}, "M20": {"id": "M20", "ppm": 2.1636, "area": 12.},
         "M2": {"id": "M2", "ppm": .7762, "area": 13.5}}


def family(key, others=(), own=False, extra=0):
    members = [{"member_id": f"{key}-cis", "smiles": "", "label": "cis"}, {"member_id": f"{key}-trans", "smiles": "", "label": "trans"}]
    items = {"M3": {"predicted_hydrogens": 3, "how": "type and shift", "also_claimed_by": list(others)},
             "M20": {"predicted_hydrogens": 3 + extra, "how": "type and shift", "also_claimed_by": list(others)}}
    if own:
        items["M2"] = {"predicted_hydrogens": 3, "how": "type and shift", "also_claimed_by": []}
    return {"family_id": key, "name": f"Product {key[-1]}", "smiles_flat": FLAT[key], "members": members, "items": items,
            "sets": [{"set_id": "S1", "parts": [DD[0]], "member": None}, {"set_id": "S2", "parts": [DD[1]], "member": None}]}


def rows(monkeypatch, families):
    monkeypatch.setattr(claims, "claims", lambda store, sample_id: {"families": families})
    return isomers.rows(None, "t", {"unit_area": 1.}, ITEMS)


def test_a_family_s_amount_is_its_sets_summed_and_split_by_their_fitted_lines(monkeypatch):
    [row] = rows(monkeypatch, [family("p1", ["the substrate"], own=True)])
    assert row["id"] == "p1" and row["isomers"]["kind"] == "family"
    assert row["amount"] == pytest.approx((8.22 + 4.98) / 3)          # each set on its own part, per hydrogen, summed
    assert [round(one["share"], 2) for one in row["isomers"]["sets"]] == [.62, .38] and not row["isomers"]["assigned"]
    assert row["isomers"]["check"] == pytest.approx(4.5)               # its own item, M2, no other compound claims
    assert "not assigned" in row["isomers"]["text"] and set(row["covers"]) == {"p1", "p1-cis", "p1-trans"}


def test_families_claiming_the_same_signals_are_one_look_alike_set_counted_once(monkeypatch):
    members = {key: [f"{key}-cis", f"{key}-trans"] for key in FLAT}
    found = rows(monkeypatch, [family(key, [m for other in FLAT if other != key for m in members[other]], own=key == "p3") for key in FLAT])
    [row] = found
    assert row["isomers"]["kind"] == "look-alike set" and row["name"] == "Product 1, Product 2 or Product 3 together"
    assert row["amount"] == pytest.approx((8.22 + 4.98) / 3)          # the two doublets once, not once per family
    assert len(row["isomers"]["sets"]) == 2
    assert [(own["family"], own["item"]) for own in row["isomers"]["own"]] == [("Product 3", "M2")]   # an own share only with its own signal
    assert set(row["covers"]) == set(FLAT) | {m for ids in members.values() for m in ids}
    assert row["isomers"]["text"].startswith("Product 1, Product 2 or Product 3 together: 4.4 per unit")


def test_a_set_never_counts_more_hydrogens_than_its_molecule_holds(monkeypatch):
    [row] = rows(monkeypatch, [family("p1", extra=14)])                # claims worth 20 H of a C10H18O
    assert sum(signal["hydrogens"] for signal in row["signals"]) == pytest.approx(18.)


def test_the_balance_counts_the_set_once_its_members_never_and_sets_aside_a_broad_line_by_what_it_measured():
    tube = {"unassigned": [{"range_ppm": [6., 10.5], "total_hydrogens": 0.}, {"range_ppm": [.3, 6.], "total_hydrogens": 90.}],
            "excluded": [[7.2, 7.3]],
            "measured": {"unit_area": 1., "rows": [
                {"id": "water", "amount": 72., "basis": "hydrogens", "signals": [{"range_ppm": [1.61, 1.63], "observed_ppm": 1.62, "hydrogens": 1, "used": True}]},
                {"id": "p1-cis", "amount": 5., "signals": [{"observed_ppm": .9, "hydrogens": 3}]}],   # a member's own row: covered
                "isomers": [{"id": "set", "amount": 1., "low": .9, "high": 1.1, "covers": ["p1-cis"],
                             "signals": [{"observed_ppm": .9, "hydrogens": 18.}]}]}}
    lines = {line["label"]: line for line in flask_balance._hydrogen(
        tube, [{"id": "set", "name": "the set"}], "the standard", {"water"}, lambda low, high: 2.5)}
    aliphatic = lines["aliphatic"]
    assert aliphatic["set_aside"] == pytest.approx(72.)               # not the 2.5 H its narrow window integrates
    assert aliphatic["claimed"] == pytest.approx(18.) and aliphatic["status"] == "closes"


def test_the_flask_shows_the_members_as_one_row_with_the_set_s_amount():
    def row(key, state="apart"):
        return {"id": key, "name": key, "state": state, "word": "Possibly", "amount": None, "low": None, "high": None, "forms": []}
    found = [{"name": "A or B together", "amount": .82, "low": .78, "high": .86, "covers": ["a", "b"],
              "isomers": {"text": "A or B together: 0.82 per unit"}}]
    folded = composition._isomers([row("a"), row("b"), row("c")], found)
    [one] = [item for item in folded if item["name"] == "A or B together"]
    assert one["amount"] == .82 and one["how"] == "A or B together: 0.82 per unit" and [form["id"] for form in one["forms"]] == ["b"]
    assert [item["id"] for item in folded if item is not one] == ["c"]
