from reactionnmr import result_text
from reactionnmr.result_text import headline, result


def row(status=None, matched=3, total=3, **extra):
    base = {"candidate_id": "a", "eligible": True}
    if status:
        base["pattern"] = {"kind": "HSQC", "matched": matched, "total": total}
        base["distinct"] = {"status": status, "seen": [{"kind": "HSQC", "position": [2.70, 23.5]}],
                            "near": [{"kind": "HSQC", "position": [8.29, 132.5]}], "missing": [{"kind": "13C", "position": [64.0]}],
                            "shares_with_names": ["Nitrobenzene", "4-Nitroaniline", "Pyridine"]}
    return dict(base, **extra)


def test_a_result_never_names_an_empty_list_of_signals_or_compounds():
    def emptied(status, **parts):
        item = row(status)
        item["distinct"].update(parts)
        return result_text._result(item)
    assert emptied("not_found", missing=[]) == ("not_found", "No peak is left for it once the compounds that were found are accounted for.")
    assert emptied("unclear", near=[]) == (
        "tentative", "Too few of its signals have a peak of their own to count it as found: only HSQC 2.70 / 23.5 ppm.")
    assert emptied("unclear", near=[], seen=[])[1] == "Too few of its signals have a peak of their own to count it as found."
    state, reason = emptied("indistinguishable", shares_with_names=[])   # only an HMBC or COSY could show it, and nothing of it is seen
    assert state == "not_checked" and reason.startswith("None of its cross-peaks is seen")


def test_a_compound_measured_before_says_where_its_shifts_came_from():
    library = {"library": {"from_analysis": "Run-5-7A t0", "stored_at": "2026-11-20T12:00:00"}}
    found = row("found", **library)
    found["distinct"]["fit"] = {"seen": 4, "signals": 5, "measured": True}
    assert result(found) == ("found", "Seen where it was measured in Run-5-7A t0: 4 of 5 measured signals, such as HSQC 2.70 / 23.5 ppm.")
    assert result_text._result(row("not_found", **library)) == ("not_found", "It is not where it was measured in Run-5-7A t0: no peak near ¹³C 64.0 ppm.")
    unclear = row("unclear", **library)
    unclear["distinct"]["near"] = []
    assert result(unclear) == ("tentative", "Possibly, on shifts measured in an earlier analysis: too few of its signals are where it was "
                                            "measured in Run-5-7A t0: only HSQC 2.70 / 23.5 ppm.")


def test_headline_counts_each_state_and_the_unexplained_signals():
    assert headline(["found", "found", "apart", "tentative", "not_found"], 12) == (
        "2 compounds found · 1 possibly there · 1 sharing every signal · 1 not found · 12 signals not explained")
    assert headline(["found"]) == "1 compound found"
    assert headline(["tentative", "tentative", "apart"]) == "2 compounds possibly there · 1 sharing every signal"
    assert headline([]) == "No compound has been compared yet"


def proton_row(call, **fit):
    return {"candidate_id": "a", "eligible": True, "mixture_fit": {"call": call, "low": .1, "high": .2, "trades_with": [], **fit}}


def test_a_proton_spectrum_alone_never_reads_found():
    multiplet = {"fragments": [{"id": "F1", "text": "6.44 ppm (d, J = 16.0 Hz; trans CH=CH)."}], "by_fragment": {"F1": ["a"]}}
    assert result(proton_row("present"), fragments=multiplet) == (
        "tentative", "Possibly, on a fragment of its own: its own signal is seen: 6.44 ppm (d, J = 16.0 Hz; trans CH=CH). An HSQC or ¹³C spectrum would confirm it.")
    assert result(proton_row("undetermined", trades_with=["b"]), {"b": "Benzaldehyde"}, multiplet)[0] == "tentative"   # its own multiplet counts
    assert result(proton_row("present")) == (
        "tentative", "The ¹H fit needs it to explain the spectrum, and a ¹H spectrum alone cannot confirm it. An HSQC or ¹³C spectrum would.")


def test_a_proton_spectrum_alone_tells_apart_missing_and_coinciding_signals():
    assert result(proton_row("undetermined", trades_with=["b"]), {"b": "Benzaldehyde"}) == (
        "apart", "It fits, but every signal it has is shared with Benzaldehyde.")
    assert result(proton_row("undetermined")) == ("apart", "It fits, but every signal it has is shared with the other listed compounds.")
    assert result(proton_row("undetermined", group="group-1"))[0] == "apart"   # a member of a look-alike set: the set's word
    assert result(proton_row("absent"))[0] == "not_found"   # its bound follows: at most its share of the fit (test_tolerant)
    assert result(proton_row("absent"))[1].startswith("Its signals are missing from the ¹H spectrum, or far too small. At most ")
    assert result({"candidate_id": "a", "eligible": True})[0] == "not_checked"   # no fit could be made


def test_the_counts_behind_a_result_are_counts_of_signals_and_never_a_percentage_of_confidence():
    from reactionnmr.result_text import counts
    found = row("found")
    found["distinct"]["fit"] = {"seen": 5, "signals": 6}
    assert counts(found) == "5 of 6 predicted signals seen"
    assert counts(row("unclear", matched=1, total=4)) == (
        "HSQC: 1 of 4 predicted signals have a peak · signals no found compound takes: 1 seen, 1 only near, 1 missing")
    proton = {"candidate_id": "a", "eligible": True, "matched_group_count": 5, "total_group_count": 6,
              "mixture_fit": {"call": "present", "low": .14, "high": .17}}
    assert counts(proton) == ("5 of 6 predicted ¹H signals have a peak nearby · "
                              "the ¹H fit needs it: 14–17% of the fitted mixture")
    proton["mixture_fit"]["call"] = "undetermined"
    assert counts(proton).endswith("the ¹H fit explains the spectrum with or without it: 14–17% of the fitted mixture")
    assert counts(dict(proton, mixture_fit={"call": "absent"})).endswith("the ¹H fit gives it under 5% of the fitted mixture")
    assert counts({"candidate_id": "a", "eligible": False}) == "" and counts(None) == ""


def test_new_sentences_say_whose_signals_what_was_missed_and_why_only_tentative():
    from reactionnmr.result_text import result, speaks_for

    names = {"dma": "N,N-dimethylacetamide", "b": "bibenzyl"}
    alternative = {"candidate_id": "b", "eligible": True, "distinct": {"status": "indistinguishable", "seen": [], "near": [], "missing": [],
                   "shares_with": ["dma"], "shares_with_names": ["N,N-dimethylacetamide"], "alternative_of": "dma"}}
    state, reason = result(alternative, names)
    assert state == "apart" and "coincide with N,N-dimethylacetamide's, which is better established" in reason
    assert not speaks_for(alternative)   # its signals are integrated for the compound that owns them, not for it
    missing = {"candidate_id": "z", "eligible": True, "distinct": {
        "status": "not_found", "seen": [], "near": [], "missing": [{"kind": "HSQC", "position": [3.4, 47.8]}], "shares_with_names": [],
        "floor": {"sentence": "This HSQC would show a compound only above about 11 % of mesitylene (per H)."}}}
    assert result(missing, names)[1].endswith("only above about 11 % of mesitylene (per H): less of it than that could still be "
                                              "there, or its signals lie away from their predicted places.")
    observed = {"candidate_id": "o", "eligible": True, "pattern": {"matched": 1, "total": 1}, "distinct": {
        "status": "unclear", "seen": [{"kind": "HSQC", "position": [1.51, 26.8], "peak": [1.66, 27.6]}], "near": [], "missing": [],
        "shares_with_names": []}}
    assert "HSQC 1.66 / 27.6 ppm" in result(observed, names)[1]   # the peak observed, not the shift predicted
    stated = {"candidate_id": "s", "eligible": True, "distinct": {"status": "unclear", "stated": True, "near": [], "missing": [],
                                                                    "seen": [{"kind": "HSQC", "position": [6.87, 46.4]}], "shares_with_names": []}}
    state, reason = result(stated, names)
    assert state == "tentative" and "as assigned by the consultation" in reason
    together = {"candidate_id": "a", "eligible": False, "fluorine_and_mass": {"sentence": "¹⁹F and LC-MS together: ..."}}
    assert result(together, names) == ("found", "¹⁹F and LC-MS together: ...")


def test_with_a_1h_spectrum_alone_a_scheme_compound_is_found_by_its_own_multiplets_and_a_proposal_tentative():
    from reactionnmr.result_text import result

    test = {"passed": True, "multiplets": [{"ppm": 6.70, "category": "dd", "couplings_hz": [17.6, 10.9], "hydrogens": 1, "integral": 1.},
                                           {"ppm": 5.73, "category": "d", "couplings_hz": [17.6], "hydrogens": 1, "integral": 1.}]}
    row = {"candidate_id": "s", "eligible": True, "mixture_fit": {"call": "undetermined", "low": 0., "high": .3, "trades_with": []}}
    state, reason = result(dict(row, resolved_multiplets=dict(test, drawn=True)), {})
    assert state == "found" and "6.70 (dd, J = 17.6, 10.9 Hz, 1 H)" in reason   # Found for scheme compounds
    assert result(dict(row, resolved_multiplets=dict(test, drawn=False)), {})[0] == "tentative"
    assert result(dict(row, resolved_multiplets=dict(test, passed=False, drawn=True)), {})[0] == "apart"


def test_a_compound_predicted_by_reference_environments_alone_gets_no_nmr_word_but_its_mass_can_be_seen():
    from reactionnmr.result_text import result
    distinct = {"status": "unclear", "seen": [{"kind": "13C", "position": [137.8]}], "near": [], "missing": [], "shares_with": [],
                "shares_with_names": []}
    state, reason = result({"fallback_only": True, "eligible": True, "distinct": distinct}, {})
    assert state == "not_checked" and "reference environments alone" in reason   # one HOSE line seen is not Tentative
    seen = {"sentence": "Seen by LC-MS: its mass at 3.10 min, 2 ions agree."}
    state, reason = result({"fallback_only": True, "eligible": True, "distinct": distinct, "lcms_seen": seen}, {})
    assert state == "lcms" and reason.startswith("Seen by LC-MS")


def test_a_look_alike_set_of_a_1h_spectrum_carries_the_word_and_its_members_stay_undecided():
    from reactionnmr import lookalikes
    from reactionnmr.screening_workflow import _groups
    from reactionnmr.result_text import group_word

    fit = {"calls": {"amine": "undetermined", "nitro": "undetermined", "ring": "undetermined", "ring2": "undetermined", "ester": "present"},
           "fractions": {"amine": .2, "nitro": .1, "ring": .3, "ring2": .05, "ester": .4},
           "trades_with": {"nitro": ["amine", "ester"], "amine": ["nitro"], "ring": ["amine"], "ring2": ["ring"], "ester": []}}
    captured = {"reaction": {"products": ["O=[N+]([O-])NCC"]},
                "candidates": [{"id": "nitro", "smiles": "CCN[N+](=O)[O-]"}, {"id": "amine", "smiles": "CCN"}, {"id": "ring", "smiles": "CCO"}]}
    # one set per connected cluster (overlapping groups are one), the intended product first, then by share; a compound
    # the fit calls present keeps its own word outside the set
    assert _groups(fit, captured) == [{"members": ["nitro", "ring", "amine", "ring2"], "product": True}]
    assert _groups(fit, captured, own={"amine"}) == [{"members": ["ring", "ring2"], "product": False}]   # a multiplet of its own: out, the set splits
    names = {"nitro": "N-nitro amine", "ring": "ring nitration", "amine": "amine", "ring2": "ring nitration 2"}
    state, reason = group_word({"members": ["nitro", "ring", "amine"], "low": .29, "high": .65, "call": "present"}, names)
    assert state == "tentative" and reason.startswith("One of these 3 is there: N-nitro amine, ring nitration or amine.")
    assert "between 29% and 65%" in reason and "a compound not listed could also hold these signals" in reason
    assert group_word({"members": ["nitro", "ring"], "low": 0., "high": .4, "call": "undetermined"}, names)[0] == "apart"   # fits, shared
    # the look-alike fold shows the set's members as one group
    rows = {key: {"mixture_fit": {"group": "group-1"}} for key in ("nitro", "ring")} | {"other": {}}
    assert [group["ids"] for group in lookalikes.groups(rows, ["nitro", "other", "ring"])] == [["nitro", "ring"], ["other"]]


def test_a_possibly_names_what_it_rests_on_and_a_large_set_names_its_first_members():
    from reactionnmr.result_text import group_word

    seen = {"kind": "HSQC", "position": [7.3, 128.]}
    own = {"candidate_id": "x", "eligible": True, "pattern": {},
           "distinct": {"status": "unclear", "seen": [seen], "near": [], "missing": [], "basis": "own 2D"}}
    assert result(own)[1].startswith("Possibly, on an HSQC cross-peak of its own:")
    near = dict(own, distinct=dict(own["distinct"], seen=[], near=[seen], basis="near"))
    assert result(near)[1].startswith("Possibly, on its signals near peaks, not on them:")
    names = {f"c{index}": f"C{index}" for index in range(8)}
    big = {"members": [f"c{index}" for index in range(7)], "product": True, "low": .2, "high": .8, "call": "present"}
    state, reason = group_word(big, names, listed=10)
    assert state == "tentative" and "C0 or one of 6 look-alikes: C1, C2 and 4 others" in reason
    assert "This spectrum alone separates little here." in reason
    assert "separates little" not in group_word(dict(big, members=big["members"][:3]), names, listed=10)[1]
