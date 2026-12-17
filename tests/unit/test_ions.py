"""Ion families and isotope patterns are checked against hand-calculated masses and natural abundances."""
import pytest

from reactionnmr.ions import elements, family, matches, pattern, polarity_setting, preformed
from reactionnmr.lcms import combine

BOC_PROLINE = "COC(=O)[C@@H]1CCCN1C(=O)OC(C)(C)C"   # C11H19NO4, monoisotopic 229.1314
PROLINE = "COC(=O)[C@@H]1CCCN1"                      # C6H11NO2, [M+H]+ 130.0863
BROMIDE = "Brc1ccc(C(=O)OC)cc1"                      # C8H7BrO2, [M+H]+ 214.9702


def ions(smiles, polarity=None):
    return {ion["ion"]: round(ion["mz"], 3) for ion in family(smiles, polarity)}


def test_a_family_holds_adducts_dimers_and_only_the_losses_its_groups_allow():
    boc = ions(BOC_PROLINE, "+")
    assert boc == {"[M+H]+": 230.139, "[M+NH4]+": 247.165, "[M+Na]+": 252.121, "[M+K]+": 268.095, "[2M+H]+": 459.270,
                   "[2M+NH4]+": 476.297, "[2M+Na]+": 481.252, "[M+H-C4H8]+": 174.076, "[M+H-C5H8O2]+": 130.086,
                   "[M+H-CH4O]+": 198.112}   # isobutene, Boc (isobutene and CO2), methanol from the methyl ester
    assert set(ions(BOC_PROLINE, "-")) == {"[M-H]-", "[M+Cl]-", "[M+HCOO]-", "[M+CH3COO]-", "[2M-H]-"}
    assert not any("C4H8" in name or "C5H8O2" in name or "H2O" in name for name in ions(PROLINE))   # no group to lose
    assert ions("OC(c1ccccc1)(c1ccccc1)c1ccccc1")["trityl cation"] == 243.117
    assert ions("OCc1ccccc1")["[M+H-H2O]+"] == 91.054 and ions("COc1ccc(COC(C)=O)cc1")["PMB cation"] == 121.065
    # Two charges only for a larger molecule with two or more nitrogens.
    assert "[M+2H]2+" not in ions(PROLINE) and ions("NCCCCNC(=O)c1ccc(cc1)C(=O)NCCCCNC(=O)c1ccccc1")["[M+2H]2+"] == 206.123   # C23H30N4O3, M 410.232
    # A structure drawn as an ion is seen as itself: its own mass, electrons counted, in its own mode only.
    assert ions("C[n+]1ccccc1") == {"M+": 94.065} and ions("CC(=O)[O-]") == {"M-": 59.014}   # C6H8N+, C2H3O2-
    assert ions("C[n+]1ccccc1", "-") == {} and ions("C[N+](C)(C)CC[N+](C)(C)C") == {"M2+": 73.089}   # C8H22N2 2+, 146.1772 / 2
    assert family("not a smiles") == []
    # A salt drawn with its counter-ion is seen as its ions, never as [salt+H]+: each charged piece of more than one atom.
    assert ions("CN(C)C(=[N+](C)C)On1nnc2cccnc12.F[P-](F)(F)(F)(F)F") == {"M+": 235.130, "M-": 144.965}   # C10H15N6O+, PF6-
    assert ions("CC(=O)[O-].[Na+]") == {"M-": 59.014} and ions("NCCCCN.Cl") != {}   # a lone atom is no ion to look for; no charge, no salt
    # A metal complex drawn as a metal ion beside its ligands: the complex cation is what is left when the PF6- leaves
    # (Ir 192.963 + 2 C11H8N + C10H8N2 = 657.163), and a carbanion ligand is no ion of its own.
    complex_ion = "[Ir+3].[c-]1ccccc1-c1ccccn1.[c-]1ccccc1-c1ccccn1.c1ccnc(c1)-c1ccccn1"
    assert ions(complex_ion) == {"M+": 657.162} and ions(complex_ion + ".F[P-](F)(F)(F)(F)F") == {"M+": 657.162, "M-": 144.965}
    # What ``lcms.components`` is told of the flask: its elements, and the ions it holds as drawn.
    assert elements(["ClCCl", "CC#N", "F[P-](F)(F)(F)(F)F", "not a smiles"]) == {"C", "H", "Cl", "N", "F", "P"}
    assert preformed(["CC(=O)[O-].[Na+]", "C[n+]1ccccc1", "CCO"]) == [(59.0139, "M-"), (94.0651, "M+")]
    assert (polarity_setting({}), polarity_setting({"ms_polarity": "-"}), polarity_setting({"ms_polarity": "both"})) == ("+", "-", None)


@pytest.mark.parametrize("smiles, expected", [
    ("Clc1ccccc1", [.322, .001]), ("Brc1ccccc1", [.975, .002]), ("Brc1ccc(Cl)cc1", [1.295, .314]),
    ("Brc1ccc(Br)cc1", [1.947, .950]), ("CSc1ccccc1", [.048, 0.]),
])
def test_isotope_patterns_follow_from_natural_abundances(smiles, expected):
    from reactionnmr.ions import _molecule
    assert pattern(_molecule(smiles)[2]) == pytest.approx(expected, abs=.002)
    assert pattern({"C": 6, "Se": 1}) is None   # an element without a table entry


def test_combined_evidence_uses_isotope_peaks_to_count_and_to_explain_ions():
    spectrum = {"MSD1.MS": [[215., 1.], [217., .97], [237., .4], [239., .38], [301., .5], [303., .49]]}
    peaks = [{"retention_time_min": 1.2, "area_fraction": .6, "spectra": spectrum,
              "ions": [{"mz": mz, "signal": "MSD1.MS"} for mz in (215., 217., 237., 301., 303.)]}]
    candidates = [("br", "Methyl 4-bromobenzoate", BROMIDE), ("h", "Methyl benzoate", "COC(=O)c1ccccc1")]
    result = combine(candidates, {}, [215., 217., 237., 301., 303.], .3, peaks, polarity="+")
    bromide = result["tiers"]["br"]
    assert bromide["tier"] == "Mass seen; no NMR comparison yet"
    assert [(match["adduct"], match["isotopes"]["agrees"]) for match in bromide["seen"][0]["matches"]] == [
        ("[M+H]+", True), ("[M+Na]+", True)]
    # 217 and 239 are the bromide's own M+2 peaks; 301 with its 1:1 M+2 at 303 is a second bromine compound.
    assert [(item["mz"], item["halogens"]) for item in result["unassigned"]] == [([301.], ["one Br"])]
    # The same ion with no M+2 peak does not count as the bromide being seen.
    flat = combine(candidates, {}, [215.], .3, [dict(peaks[0], spectra={"MSD1.MS": [[215., 1.]]}, ions=[{"mz": 215., "signal": "MSD1.MS"}])],
                   polarity="+")
    assert flat["tiers"]["br"]["tier"] == "No NMR comparison yet; mass not seen" and flat["unassigned"][0]["mz"] == [215.]


def test_a_typed_mass_is_also_tried_as_the_molecules_own_mass():
    """A mass from a slide is often the molecular mass: 229.13 is Boc-proline methyl ester itself, 230.14 its [M+H]+."""
    assert [match["adduct"] for match in matches(BOC_PROLINE, [229.13, 230.14], polarity="+", neutral=True)] == ["M (neutral mass)", "[M+H]+"]
    assert matches(BOC_PROLINE, [229.13], polarity="+") == []                     # masses read from a run are ions only
    assert [ion["ion"] for ion in family("C[N+](C)(C)C", neutral=True)] == ["M+"]   # an ion has no neutral mass to offer
    typed = combine([("boc", "Boc-proline methyl ester", BOC_PROLINE)], {}, [229.13], .3, (), "+")
    assert typed["tiers"]["boc"]["mass"] == "seen" and typed["unassigned"] == []
    run = [{"retention_time_min": 2., "area_fraction": 1., "ions": [{"mz": 229.13, "signal": "MSD1.MS", "polarity": "+"}]}]
    assert combine([("boc", "Boc-proline methyl ester", BOC_PROLINE)], {}, [229.13], .3, run, "+")["tiers"]["boc"]["mass"] is None


@pytest.mark.parametrize("smiles, loss, mz", [
    # each group's established electrospray loss, monoisotopic: from [M+H]+ (M + 1.007276) or [M-H]- (M - 1.007276)
    ("CC(C)(O)c1ccccc1", "[M+H-H2O]+", 119.086),                 # a tertiary benzylic alcohol: its cation C9H11+
    ("OC1CCCCO1", "[M+H-H2O]+", 85.065),                         # a hemiacetal: the oxocarbenium ion C5H9O+
    ("NCCc1ccccc1", "[M+H-NH3]+", 105.070),                      # a primary alkylamine, C8H9+
    ("COC(=O)c1ccccc1", "[M+H-CH4O]+", 105.034),                 # a methyl ester: the benzoyl acylium ion
    ("COC(OC)c1ccccc1", "[M+H-CH4O]+", 121.065),                 # a dimethyl acetal: the oxocarbenium ion
    ("CCOC(OCC)c1ccccc1", "[M+H-C2H6O]+", 135.080),              # a diethyl acetal
    ("CC(C)(C)OC(=O)c1ccccc1", "[M+H-C4H8]+", 123.044),          # a t-butyl ester: the acid's [M+H]+
    ("CCCCOC1CCCCO1", "[M+H-C5H8O]+", 75.080),                   # a THP ether: the alcohol's [M+H]+
    ("O=C(NCc1ccccc1)OCc1ccccc1", "[M+H-C7H8O]+", 134.060),      # Cbz: benzyl alcohol
    ("O=C(NCCCC)OCC1c2ccccc2-c2ccccc21", "[M+H-C14H10]+", 118.086),     # Fmoc: dibenzofulvene, the carbamic acid
    ("O=C(NCCCC)OCC1c2ccccc2-c2ccccc21", "[M+H-C15H10O2]+", 74.096),    # Fmoc: and CO2, butylamine's [M+H]+
    ("O=C(NCCCC)OCC1c2ccccc2-c2ccccc21", "fluorenylmethyl cation (Fmoc)", 179.086),
    ("C[Si](C)(C)OCc1ccccc1", "[M+H-C3H10OSi]+", 91.054),        # TMS ether: TMSOH, the benzyl cation
    ("CC[Si](CC)(CC)OCc1ccccc1", "[M+H-C6H16OSi]+", 91.054),     # TES ether: TESOH
    ("CC(C)(C)[Si](C)(C)OCc1ccccc1", "[M+H-C6H16OSi]+", 91.054),  # TBS ether: TBSOH, the same formula
    ("CC(C)[Si](C(C)C)(C(C)C)OCc1ccccc1", "[M+H-C9H22OSi]+", 91.054),   # TIPS ether: TIPSOH
    ("CC(C)(C)[Si](OCc1ccccc1)(c1ccccc1)c1ccccc1", "[M+H-C16H20OSi]+", 91.054),   # TBDPS ether: TBDPSOH
    ("OC(=O)c1ccccc1", "[M-H-CO2]-", 77.040),                    # a carboxylic acid in negative mode: C6H5-
])
def test_each_group_gives_its_in_source_loss(smiles, loss, mz):
    found = {ion["ion"]: ion for ion in family(smiles)}
    assert found[loss]["mz"] == pytest.approx(mz, abs=.001) and found[loss]["fragment"]
    assert found[loss]["polarity"] == loss[-1] if loss.startswith("[M") else found[loss]["polarity"] == "+"


def test_a_structure_without_the_group_never_gets_its_loss():
    """Each loss is gated by its group: an aryl methyl ether, an aniline, a t-butyl alcohol, an amide, an ester's
    acid side, a benzyl ether and a plain alkyl chain lose none of these."""
    assert [ion["ion"] for ion in family("COc1ccccc1") if ion.get("fragment")] == []   # anisole: no methanol
    assert [ion["ion"] for ion in family("Nc1ccccc1") if ion.get("fragment")] == []    # aniline: no NH3
    assert [ion["ion"] for ion in family("CC(C)(C)O") if ion.get("fragment")] == ["[M+H-H2O]+"]   # no isobutene from an OH
    assert [ion["ion"] for ion in family("NC(=O)c1ccccc1") if ion.get("fragment")] == []   # benzamide
    assert [ion["ion"] for ion in family("CCOC(=O)c1ccccc1") if ion.get("fragment")] == []   # ethyl ester: no methanol, no CO2
    assert [ion["ion"] for ion in family("CCCCCCCC") if ion.get("fragment")] == []
    assert "[M-H-CO2]-" not in {ion["ion"] for ion in family("COC(=O)c1ccccc1")}   # an ester is no acid
    assert not any(ion.get("fragment") for ion in family("CC(=O)[O-]"))   # drawn as an ion: seen as itself
