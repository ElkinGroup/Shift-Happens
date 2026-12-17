"""``reactionnmr.batch.Batch`` with a quick stand-in for its analyses: bundles are read for real (``add``,
``set_scheme``, ``remove``, ``retry`` and the saved list are the engine's own), but ``start`` marks each waiting
reaction done or failed at once with summaries the test gives, instead of predicting and comparing for minutes."""
from reactionnmr.batch import Batch


class QuickBatch(Batch):
    summaries, failures, started = {}, {}, []   # by reaction name; set by the test

    @property
    def running(self) -> bool:
        return False   # every run below ends before start() returns

    def start(self, consult_key=None, limit=0., at_once=None):
        self.started.append(consult_key)
        self._cancelled.clear()
        for row in self.reactions():
            if row["state"] != "waiting":
                continue
            self._update(row["id"], state="running", progress="Predicting shifts", fraction=.5)
            self.report(row["id"], "progress", "Predicting shifts", .5)
            if self._cancelled.is_set():   # cancel() while this reaction ran: it is stopped, the rest stay waiting
                self._update(row["id"], state="stopped", progress="")
                break
            if row["name"] in self.failures:
                self._update(row["id"], state="failed", error=self.failures[row["name"]], progress="")
                continue
            summary = dict({"found": [], "tentative": [], "unexpected": [], "suggested": [], "next_experiment": "",
                            "listed": 0, "cost_usd": None}, **self.summaries.get(row["name"], {}))
            self._update(row["id"], state="done", summary=summary, minutes=summary.pop("minutes", 1.5), progress="", fraction=1.)
        self.report(None, "finished")
