from rdkit import Chem

from reactionnmr import candidate_pool, mechanism


def canonical(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def mass(smiles):
    from rdkit.Chem.Descriptors import ExactMolWt
    return ExactMolWt(Chem.MolFromSmiles(smiles))


# 4-methylstyrene and methyl 4-cyanobenzoate in N-methylpyrrolidinone with potassium acetate, under light.
PHOTO = {"reactants": ["C=Cc1ccc(C)cc1", "N#Cc1ccc(cc1)C(=O)OC"], "reagents": ["CN1CCCC1=O", "CC(=O)[O-].[K+]"], "products": [],
         "conditions": "NMP, 450 nm LEDs"}
ALKENE, NITRILE, AMIDE, ARENE = 118.07825, 161.04768, 99.06841, 136.05243   # the arene is methyl benzoate, the nitrile without its cyano group
H = 1.007825


def one(mass, flask=PHOTO, **more):
    """The search for the first composition of a mass."""
    return mechanism.search(candidate_pool.compositions(mass, flask, tolerance=.005)[0], flask, **more)


def test_solvent_alkene_and_arene_are_joined_in_three_steps_written_out():
    result = one(ALKENE + ARENE + AMIDE - 2 * H)
    assert not result["bound"] and result["seconds"] < mechanism.SECONDS
    made = {item["smiles"]: item for item in result["candidates"]}
    product = made[canonical("O=C1CCCN1CCC(c1ccc(C)cc1)c1ccc(cc1)C(=O)OC")]   # through the N-methyl carbon
    assert canonical("CN1C(=O)CCC1CC(c1ccc(C)cc1)c1ccc(cc1)C(=O)OC") in made   # and through the ring carbon next to nitrogen
    assert product["origin"] == "by mechanism" and product["suggested"] is False and product["formula"] == "C22H25NO3"
    first, second, third = product["steps"]
    assert first.startswith("Oxidation next to nitrogen") and "alpha-amino radical" in first
    assert "adds to the alkene of 4-vinyltoluene" in second and "more stabilized radical" in second
    assert "takes the place of a cyano group" in third and third[0].isupper()
    assert "(1) Oxidation" in product["reason"] and "(3) " in product["reason"] and product["weak_radicals"] == 0
    assert candidate_pool.explain(candidate_pool.compositions(ALKENE + ARENE + AMIDE - 2 * H, PHOTO, tolerance=.005)[0], PHOTO) == result["candidates"]


def test_a_carbon_more_than_the_units_hold_comes_from_the_acetate_in_the_flask():
    composition = next(item for item in candidate_pool.compositions(ALKENE + ARENE + 14.01565, PHOTO, tolerance=.005) if item["changes"]["CH2"])
    result = mechanism.search(composition, PHOTO)
    assert [item["smiles"] for item in result["candidates"]] == [canonical("CCC(c1ccc(C)cc1)c1ccc(cc1)C(=O)OC")]
    steps = result["candidates"][0]["steps"]
    assert "acetic acid, as its carboxylate, loses an electron and carbon dioxide" in steps[0].lower() and len(steps) == 3
    assert result["candidates"][0]["weak_radicals"] == 1   # the methyl radical is stabilized by nothing
    without = {**PHOTO, "reagents": ["CN1CCCC1=O"]}        # no acetate, no methyl radical
    assert mechanism.search(composition, without)["candidates"] == []
    # the carbon comes from what was put in: acetic acid drawn as a product, or found by the comparison, gives none
    # (every listed compound as a donor made these searches five to ten times slower on real flasks)
    assert mechanism.search(composition, {**without, "products": ["CC(=O)O"], "found": ["CC(=O)O"]})["candidates"] == []


def test_a_radical_step_needs_light_or_an_initiator_and_a_polar_step_does_not():
    mass = ALKENE + AMIDE
    assert one(mass)["candidates"] and one(mass, {**PHOTO, "conditions": "NMP, AIBN, 80 C"})["candidates"]
    assert one(mass, {**PHOTO, "conditions": "NMP, 80 C"})["candidates"] == []
    dark = {"reactants": ["NCc1ccccc1", "C=CC(=O)OC"], "reagents": [], "products": [], "conditions": "methanol, rt"}
    added = one(107.07350 + 86.03678, dark)["candidates"]
    assert [item["smiles"] for item in added] == [canonical("COC(=O)CCNCc1ccccc1")] and added[0]["steps"][0].startswith("Conjugate addition")
    # An aryl radical needs only its diazonium ion; what it does afterwards needs nothing more.
    diazonium = {"reactants": ["Cc1ccc(cc1)[N+]#N", "C=Cc1ccccc1"], "reagents": [], "products": [], "conditions": "acetone, rt"}
    stilbene = one(92.06260 + 104.06260 - 2 * H, diazonium)["candidates"][0]
    assert stilbene["smiles"] == canonical("Cc1ccc(C=Cc2ccccc2)cc1") and "aryl radical" in stilbene["steps"][0] and stilbene["weak_radicals"] == 1


def test_fragments_the_spectra_show_decide_between_isomers():
    mass = ALKENE + AMIDE
    plain = [item["smiles"] for item in one(mass)["candidates"]]
    linear, branched = canonical("O=C1CCCN1CCCc1ccc(C)cc1"), canonical("O=C1CCCN1CC(C)c1ccc(C)cc1")
    assert plain.index(linear) < plain.index(branched)   # two radicals that must meet come after a chain that needs no meeting
    shown = one(mass, fragments=["[CH3][CH](c)[CH2]", "not a structure"])["candidates"]
    assert shown[0]["smiles"] == branched and shown[0]["fragments"] == 1 and shown[-1]["fragments"] == 0
    named = one(mass, fragments=["n-propyl"])["candidates"]   # a group by its name: no isomer here ends in CH2CH2CH3
    assert all(item["fragments"] == 0 for item in named) and len(shown) <= mechanism.SHOWN


def test_the_search_says_when_a_limit_ended_it():
    composition = candidate_pool.compositions(ALKENE + ARENE + AMIDE - 2 * H, PHOTO, tolerance=.005)[0]
    cut = mechanism.search(composition, PHOTO, most=8)
    assert "stopped at 8 intermediates" in cut["bound"] and all(item["bound"] == cut["bound"] for item in cut["candidates"])
    assert "stopped after 0 s" in mechanism.search(composition, PHOTO, seconds=0.)["bound"]
    assert mechanism.search(composition, PHOTO, depth=2)["candidates"] == []   # three steps are needed
    dark = {"reactants": ["NCc1ccccc1", "C=CC(=O)OC"], "reagents": [], "products": [], "conditions": ""}
    whole = mechanism.search({"formula": "C11H15NO2"}, dark)   # no units given: every species of the flask may be used
    assert [item["smiles"] for item in whole["candidates"]] == [canonical("COC(=O)CCNCc1ccccc1")] and "C11H15NO2" in whole["candidates"][0]["reason"]


ALCOHOL, KETONE = "CC(O)CCN(C)C(C)=O", "CC(=O)CCN(C)C(C)=O"   # a made-up amido alcohol and its ketone
PINACOL = "CC(=O)N(C)CCC(C)(O)C(C)(O)CCN(C)C(C)=O"


def flask(conditions="", reagents=(), reactants=(ALCOHOL,), products=(KETONE,)):
    return {"reactants": list(reactants), "products": list(products), "reagents": list(reagents), "conditions": conditions}


def reached(mass, made):
    """{composition text: [SMILES of the structures its units reach]} for one neutral mass in one flask."""
    return {item["text"]: [entry["smiles"] for entry in candidate_pool.explain(item, made)] for item in candidate_pool.compositions(mass, made, .01)}


def test_a_peroxide_with_a_redox_metal_and_a_polyoxometalate_open_the_radical_steps_written_or_drawn():
    from reactionnmr.reaction_candidates import named_conditions

    dimer = 2 * mass(ALCOHOL) - 2 * H   # two of the alcohol (C7H15NO2) less two hydrogens
    tungstate, peroxide, decatungstate = "[O-][W](=O)(=O)[O-].[Na+].[Na+]", "OO", "O=[W]1(=O)O[W](=O)(=O)O1"

    def radical(conditions="", reagents=()):
        # the search takes its radical steps exactly when one of these is named (mechanism.STEPS, `search`)
        named = named_conditions(flask(conditions, reagents, products=()))
        return any(named[condition] for condition in mechanism._RADICAL)

    found = reached(dimer, flask("H2O2, Na2WO4", products=()))   # once in full: radical steps do reach the dimer
    assert list(found) == ["2 C7H15NO2 − 2 H"] and found["2 C7H15NO2 − 2 H"]
    assert not radical() and not radical("H2O2") and not radical("hydrogen peroxide, 50 C")   # a peroxide alone is no radical source
    assert not radical("Na2WO4") and not radical(reagents=[tungstate])                        # nor a redox metal alone
    assert radical("H2O2, Na2WO4") and radical("30% hydrogen peroxide", [tungstate]) and radical("FeSO4", [peroxide])
    assert radical("Cu(OTf)2, TBHP") and radical(reagents=[tungstate, peroxide]) and radical("K2S2O8, Mn(OAc)3")
    assert radical("TBADT") and radical("sodium decatungstate") and radical(reagents=[decatungstate])   # a polyoxometalate by itself
    assert radical("AIBN") and radical("di-tert-butyl peroxide") and radical("450 nm LED")              # as before
    assert named_conditions(flask("H2O2, 40 W, 5 V"))["peroxide with a redox metal"] == []   # a watt and a volt name no metal
    named = named_conditions(flask("H2O2", [tungstate]))
    assert named["peroxide with a redox metal"] == ["h2o2", "a drawn reagent"] and named["radical initiator"] == []


def test_a_product_is_a_unit_and_two_hydrogens_more_are_tried_where_the_flask_reduces():
    pinacol = 2 * mass(KETONE) + 2 * H   # two of the ketone (C7H13NO2) and two hydrogens; also ketone + alcohol
    dark = candidate_pool.compositions(pinacol, flask(), .01)
    assert [item["text"] for item in dark] == ["C7H15NO2 + C7H13NO2", "2 C7H15NO2 − 2 H"]   # the product is a unit; no + 2 H in the dark
    lit = candidate_pool.compositions(pinacol, flask("390 nm LED"), .01)
    assert [(item["text"], item["changes"]["H"]) for item in lit] == [("C7H15NO2 + C7H13NO2", 0), ("2 C7H15NO2 − 2 H", -2),
                                                                      ("2 C7H13NO2 + 2 H", 2)]
    assert all(item["formula"] == "C14H28N2O4" for item in lit)
    assert "2 C7H13NO2 + 2 H" in [item["text"] for item in candidate_pool.compositions(pinacol, flask("NaBH4"), .01)]   # a hydride reduces too
    # a compound the comparison found is a unit as well, when the caller says so
    found = candidate_pool.compositions(pinacol, dict(flask(products=()), found=[KETONE]), .01)
    assert [item["text"] for item in found] == ["C7H15NO2 + C7H13NO2", "2 C7H15NO2 − 2 H"]
    # the ketyl radical couples: the pinacol, from two ketones, from two alcohols, and from one of each
    made = reached(pinacol, flask("390 nm LED"))
    assert made["2 C7H13NO2 + 2 H"] == [canonical(PINACOL)]
    assert canonical(PINACOL) in made["2 C7H15NO2 − 2 H"] and canonical(PINACOL) in made["C7H15NO2 + C7H13NO2"]
    steps = candidate_pool.explain(lit[2], flask("390 nm LED"))[0]["steps"]
    assert steps == ["The carbonyl group of C7H13NO2 takes a hydrogen atom (or an electron, then a proton): the ketyl radical.",
                     "Two of the radicals from C7H13NO2 couple, radical with radical."]
    assert reached(pinacol, flask()) == {"C7H15NO2 + C7H13NO2": [], "2 C7H15NO2 − 2 H": []}   # no radical step without its condition
    # the product itself is never offered as a structure for a mass
    assert canonical(KETONE) not in [entry["smiles"] for entry in mechanism.search({"formula": "C7H13NO2"}, flask("390 nm LED"))["candidates"]]


def test_the_steps_and_their_order_are_the_same_in_every_process():
    """The search went through its frontier in a set's order, so the steps of two independent radicals (a photoredox vial: the
    alpha-amino radical and the methyl radical of acetate) came out in either order, and the question's text with them
    (prompt caching and comparing runs need it byte-stable)."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    import reactionnmr
    code = ("import json; from reactionnmr import candidate_pool, mechanism\n"
            f"flask = {PHOTO!r}\n"
            f"found = next(item for item in candidate_pool.compositions({AMIDE} + 14.01565, flask, tolerance=.005) if item['changes']['CH2'])\n"
            "print(json.dumps([(item['smiles'], item['steps']) for item in mechanism.search(found, flask)['candidates']]))")
    source = str(Path(reactionnmr.__file__).resolve().parents[1])
    outputs = set()
    for seed in ("1", "2", "3"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=source + os.pathsep + os.environ.get("PYTHONPATH", ""))
        outputs.add(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True, timeout=300).stdout)
    assert len(outputs) == 1
    candidates = json.loads(outputs.pop())
    assert candidates and any(len(steps) > 1 for _, steps in candidates)   # a path of several steps was compared
