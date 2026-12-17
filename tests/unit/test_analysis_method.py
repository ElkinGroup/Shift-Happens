"""The Analysis's system text (``detailed.METHOD``, ``detailed.method``): short, how to work and not what is there (the
first message says that), and carrying its decisions."""
from reactionnmr import detailed


def flat(text: str) -> str:
    return " ".join(text.split())


def test_the_method_is_short():
    """Most fixed tools and the item machinery go, so the text that described them goes too. The
    confidence passage (every kind of evidence, every peak assigned) brought it to about 6,300 characters."""
    assert len(detailed.METHOD) < 7000


def test_the_lcms_and_screen_passages_come_only_with_their_data():
    assert detailed.method(False) == detailed.METHOD + detailed.WRITING_METHOD + detailed.ASSIGN_METHOD
    assert detailed.method(True) == detailed.METHOD + detailed.LCMS_METHOD + detailed.WRITING_METHOD + detailed.ASSIGN_METHOD
    assert "The chromatography and mass-spectrometry run" in detailed.method(True)
    assert "The chromatography and mass-spectrometry run" not in detailed.method(False)
    assert "sibling vials" in detailed.method(False, True) and "sibling vials" not in detailed.method(True)


def test_every_run_is_told_how_to_write_what_the_chemist_reads():
    """An Overview paragraph full of the model's working labels is unreadable."""
    said = flat(detailed.WRITING_METHOD)
    for phrase in ("never by a letter or number you used while working", "Name a spectrum by its kind", "The conclusion comes before its evidence",
                   "Every number says what was counted and in what unit", "mass_balance is short lines, each on a line of its own",
                   '"Main compound:"', '"Do the integrals add up?"', '"Still unexplained:"', '"Not assigned:"'):
        assert phrase in said, phrase
    assert '"Not assigned:" line of mass_balance' in flat(detailed.ASSIGN_METHOD)   # the two passages name the same line
    assert "mass_balance is the summary the chemist reads first" in flat(detailed.METHOD)


def test_a_summary_is_read_as_the_lines_it_was_written_in():
    text = ("The tube does not hold the ester as drawn.\nMain compound: the lactone, set to 1.\n\n"
            "Do the integrals add up? Within 15 %.\n  Region check in S1 (A 2.7 per H): 32.7 against 22.2.")
    assert detailed.summary_parts(text) == [("", "The tube does not hold the ester as drawn."), ("Main compound:", "the lactone, set to 1."),
                                            ("Do the integrals add up?", "Within 15 %."), ("", "Region check in S1 (A 2.7 per H): 32.7 against 22.2.")]
    assert detailed.summary_parts("Three quarters has reacted. The rest follows.") == [("", "Three quarters has reacted. The rest follows.")]
    assert detailed.summary_parts("") == []


def test_the_method_states_its_rules_for_signals_amounts_and_evidence():
    said = flat(detailed.METHOD)
    for phrase in ("find the mass balance and hunt down anything that is missing",
                   "Try to explain all peaks explicitly",
                   "Every signal from five times its spectrum's noise ends owned",
                   "No cut relative to other peaks",
                   "Every amount has its basis: mol per mol of the standard or of a named compound",
                   "Look at the spectra",
                   "overview, then quantity, then carbon types, and only then candidates and prediction",
                   "Keep results apart from interpretation",
                   "Predicted shifts are a guide",
                   "never evidence",
                   "do not read the spectra through them",
                   "Extracting everything the data hold comes first; cost comes second",
                   "The report is the result: submit it when the analysis is done"):
        assert phrase.lower() in said.lower(), phrase
    # the words are the app's, from the kinds of evidence (analysis_report.rule_word): the method no longer defines them
    assert "independent kinds of evidence it rests on" in said and "put ruled-out candidates in absent" in said
    assert "probable, one kind" not in said and "certain needs" not in said
    assert "is never left as a mass" in flat(detailed.LCMS_METHOD)


def test_the_order_of_work_holds():
    said = flat(detailed.METHOD)
    steps = ["1. Overview and quality", "2. Quantity before identity", "3. Carbon types and fragments", "4. Only now candidates"]
    places = [said.index(step) for step in steps]
    assert places == sorted(places)
    assert "Predicted" not in said[:said.index("4. Only now candidates")]   # no prediction before the candidates


def test_the_method_names_only_the_tools_the_run_offers_and_no_machinery_that_went():
    said = flat(detailed.method(True, True))
    assert "run_python" in said and "submit_report" in said
    for gone in ("record_compound", "record_note", "record_unexplained", "conclude_item", "check_candidate", "keep_suggestions",
                 "view shows", "pick_window", "explain_mass", "open item", "survey", "closing pass", "Part 3", "sheet"):
        assert gone not in said, gone
