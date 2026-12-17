"""The walk through the installed program's window: what it must never do.

The walk itself needs the prediction files and a visible window (Ketcher takes over a minute offscreen), so it runs
only against an installed program (the Windows Sandbox run of the kit). What is tested here is its guard.
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json


def test_the_walk_stops_before_analysing_when_the_consultation_would_be_asked(tmp_path, monkeypatch):
    """A check must never send an experiment to the model: with any route but copy and paste nothing is added or analyzed."""
    from reactionnmr.app import main
    from reactionnmr.example import unpack_example
    from reactionnmr.store import Store
    from reactionnmr.ui.workbench import consult_widgets
    from reactionnmr.ui.workbench.session import Session
    project = unpack_example(tmp_path / "example.rnmr")
    with Store(project) as store:
        revision, listed = store.revision, len(store.list("candidate"))
    analysed = []
    monkeypatch.setattr(consult_widgets, "mode", lambda: "key")
    monkeypatch.setattr(Session, "analyse", lambda self: analysed.append(self))
    output = tmp_path / "walk.json"
    assert main([str(project), "--smoke-test", "--smoke-walk", "--smoke-output", str(output)]) == 1
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["passed"] is False and record["route"] == "key" and '"key"' in record["failed"]
    assert record["steps"] == [] and analysed == []
    with Store(project) as store:
        assert store.revision == revision and len(store.list("candidate")) == listed
