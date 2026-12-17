import numpy as np
import pytest

from reactionnmr import consult, consult_tools, quality
from reactionnmr.example import unpack_example
from reactionnmr.store import Store


@pytest.fixture
def tarragon(tmp_path):
    with Store(unpack_example(tmp_path / "tarragon.rnmr", "tarragon")) as store:
        yield store


def test_a_line_that_is_not_absorptive_shows_a_negative_lobe_beside_it():
    x = np.linspace(-1., 1., 2001)
    absorptive = 1. / (1 + (x / .002) ** 2)
    dispersive = (x / .002) / (1 + (x / .002) ** 2)
    assert quality.lobe(absorptive) == 0.
    assert quality.lobe(absorptive + .5 * dispersive) > quality.LOBE   # a phase error of about 27 degrees
    assert quality.lobe(-absorptive) == 1.                             # an inverted spectrum
    assert quality.lobe(absorptive + .001 * np.sin(40 * x)) < quality.LOBE   # ripple far below the threshold is no lobe


def test_the_step_of_analyze_stores_the_records_and_says_their_lines_and_the_inventory_then_gives_them(tarragon):
    heard = []
    records = quality.keep(tarragon, None, heard.append)
    assert heard == [record["line"] for record in records]
    assert [record["id"] for record in tarragon.list(quality.KIND)] == [record["id"] for record in records]
    assert tarragon.list(quality.KIND, id=records[0]["id"])[-1]["line"] == records[0]["line"]
    said = consult_tools.inventory(tarragon, consult.packet(tarragon))
    assert "the app's quality check: " + records[0]["line"].split(": ", 1)[1] in said


def test_a_spectrum_processing_referenced_is_not_called_unreferenced(tmp_path):
    """The comparison's knowns anchor the reaction timepoint's 1H, 13C, COSY and HSQC only: a reference tube's 1H
    spectrum (referenced on its residual solvent line) and an HMBC moved with its tube's 1D spectra read "not
    referenced ... Unreliable: the comparison of shifts" in the Mitsunobu example."""
    with Store(unpack_example(tmp_path / "example.rnmr")) as store:
        lines = [record["line"] for record in quality.assemble(store)]
        assert sum(line.startswith("1H: referenced on the residual solvent line") for line in lines) == 3   # the reference tubes
        hmbc = next(item for item in store.list("experiment") if item.get("isotopes") == ["1H", "13C"] and "HMBC" in next(
            line for line, record in zip(lines, quality.assemble(store)) if record["experiment_id"] == item["id"]))
        assert "not referenced" in next(line for line in lines if line.startswith("HMBC"))   # this one's processing moved no axis
        last = store.list("spectrum-processing", experiment_id=hmbc["id"])[-1]
        store.put("spectrum-processing", dict(last, provenance=dict(last["provenance"], alignment={
            "status": "tube", "offsets_ppm": {"1H": -.015, "13C": -.19}})))
        assert next(record["line"] for record in quality.assemble(store) if record["experiment_id"] == hmbc["id"]).startswith(
            "HMBC: referenced with the tube's 1D spectra (1H, 13C); ")
