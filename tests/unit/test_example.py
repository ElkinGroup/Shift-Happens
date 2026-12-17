

from importlib import resources

from reactionnmr import detailed
from reactionnmr.example import EXAMPLES, example_path
from reactionnmr.store import Store

KINDS = {"mitsunobu": ["1H", "13C", "COSY", "HSQC", "HMBC"], "photoredox": ["1H", "13C", "COSY", "HSQC"]}


def test_both_shipped_examples_unpack_with_saved_full_analysis_reports(tmp_path):
    for name in ("mitsunobu", "photoredox"):
        with resources.as_file(resources.files("reactionnmr") / "data" / EXAMPLES[name][0]) as shipped:   # not the tests' own
            folder = Store.restore_archive(shipped, tmp_path / name)
        with Store(folder) as store:
            kinds = {exp.get("kind") for exp in store.list("experiment")}
            for expected in KINDS[name]:
                assert expected in kinds, (name, expected, kinds)
            record = detailed.latest(store)
            assert record is not None and record.get("status") == "finished", (name, record)
            if name == "photoredox":
                assert len(store.list("lcms-run")) >= 1


def test_the_natural_product_examples_story_says_the_main_compound_first_what_is_open_and_the_doubtful_amount_last(tmp_path):
    from reactionnmr import batch
    with Store(example_path(tmp_path, "tarragon")) as store:
        told = [line["text"] for line in batch.summarize(store)["story"]]
    assert told[0].startswith("The main compound is DMC-2 (4-O-methyldavidigenin) (found)")
    assert told[-1].startswith("Amounts in doubt, not stated above: DMC-1 (4'-O-methyldavidigenin) (fit and integral disagree")
    assert any(line.startswith("Open signals form:") for line in told)
