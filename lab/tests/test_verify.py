"""lab.ops.verify: every cycle check must report FAIL/WARN on a broken input (negative controls) and
stay quiet on a good one; transitions post once."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lab.ops import verify as V

GOOD_NOTES = {"lane": "1d", "n_errors": 0, "errors": [], "n_cut": {"stage1": 0, "stage2": 0, "gate": 0},
              "gate_v3": {"status": "ok"}, "gate_queue": ["a", "b", "c"], "novelty": {"frozen": False, "sel_s": 2.0},
              "div": {"sem_errors": 0, "semantic": {"kept": 10}},
              "div2": {"on": True, "extra": {"llm": {"answer": True}, "cma": {"added": 800}},
                       "surrcorr": {"penalised": 3}, "llm_quota": {"added": 40}, "llm_launch": {"launched": True}},
              "dedup": {"marginal": {"moved": 3}}}


def row(gen=10, n1=20000, n2=5000, gated=3, n_trials=1000, notes=None, dur=800.0):
    return (gen, 1796500000 + gen * 900, dur, 80000, n1, n2, 50, gated, 0, 4.0, 0.8, n_trials, notes or GOOD_NOTES)


def states(res):
    return {r["check"]: r["state"] for r in res}


class TestCycleChecks(unittest.TestCase):
    def test_good_cycle_all_ok(self):
        st = states(V.check_cycle(row(n_trials=21000), row(gen=9, n_trials=1000), [], (20000, 20000)))
        self.assertTrue(all(v == V.OK for v in st.values()), st)

    def _bad(self, check, expect, **kw):
        notes = json.loads(json.dumps(GOOD_NOTES))
        mut = kw.pop("mut", None)
        if mut:
            mut(notes)
        led = kw.pop("ledger", (kw.get("n1", 20000), 20000))
        recent = kw.pop("recent", [])
        r = row(notes=notes, n_trials=kw.pop("n_trials", 21000), **kw)
        st = states(V.check_cycle(r, row(gen=9, n_trials=1000), recent, led))
        self.assertEqual(st.get(check), expect, st)

    def test_errors(self):
        self._bad("cyc.errors", V.FAIL, mut=lambda n: n.update(n_errors=2, errors=["boom"]))

    def test_trials_mismatch(self):
        self._bad("cyc.trials", V.FAIL, n_trials=20000)               # N stepped 19,000, ledger says 20,000
        self._bad("cyc.trials", V.FAIL, ledger=(19999, 20000))         # ledger row disagrees with eval1
        self._bad("cyc.trials", V.FAIL, ledger=(None, 20000))          # no ledger row

    def test_stage1(self):
        self._bad("cyc.stage1", V.FAIL, n1=0, ledger=(0, 20000))
        self._bad("cyc.stage1", V.WARN, n1=7000, ledger=(7000, 20000), n_trials=8000)

    def test_stage1_cut_is_metric_not_alert(self):
        self._bad("cyc.stage1", V.METRIC, n1=16000, ledger=(16000, 20000), n_trials=17000,
                  mut=lambda n: n["n_cut"].update(stage1=4000))

    def test_stage2_gate_v3_gate(self):
        self._bad("cyc.stage2", V.FAIL, n2=0)
        self._bad("cyc.gate_v3", V.FAIL, mut=lambda n: n["gate_v3"].update(status="fail_closed"))
        self._bad("cyc.gate", V.WARN, gated=1)

    def test_novelty_semantic(self):
        self._bad("cyc.novelty", V.FAIL, mut=lambda n: n["novelty"].update(frozen=True))
        self._bad("cyc.novelty", V.WARN, mut=lambda n: n["novelty"].update(sel_s=120))
        self._bad("cyc.semantic", V.WARN, mut=lambda n: n["div"].update(sem_errors=1))

    def test_div2_part_errors(self):
        for mut in (lambda n: n["div2"].update(prepare_error="x"),
                    lambda n: n["div2"]["extra"].update(mcts={"error": "x"}),
                    lambda n: n["div2"].update(llm_quota={"error": "x"}),
                    lambda n: n["div2"].update(llm_launch={"error": "x"}),
                    lambda n: n["div2"].update(surrcorr={"error": "x"}),
                    lambda n: n["dedup"].update(marginal={"error": "x"})):
            self._bad("cyc.div2", V.FAIL, mut=mut)

    def test_llm_silence_and_duration(self):
        self._bad("cyc.llm", V.WARN, recent=[False, False], mut=lambda n: n["div2"]["extra"].update(llm={"answer": False}))
        self._bad("cyc.duration", V.WARN, dur=1200.0)


class TestSlotsAndRc(unittest.TestCase):
    def test_two_cycles_of_one_slot_seen_in_separate_runs_not_single(self):
        import datetime as dt
        base = dt.datetime(2026, 12, 6, 20, 40, 5, tzinfo=V.KST).timestamp()
        c1 = row(gen=1, dur=900.0)[:1] + (base + 900, 900.0) + row()[3:]
        c2 = row(gen=2, dur=700.0)[:1] + (base + 1650, 700.0) + row()[3:]
        now = base + 3600
        self.assertEqual(V.closed_single_slots([c1], now), ["12-06 20:40"])       # alone it looks single ...
        self.assertEqual(V.closed_single_slots([c1, c2], now), [])               # ... the 3 h window sees both
        self.assertEqual(V.closed_single_slots([c1], base + 1000), [])           # open slot: never judged
        self.assertEqual(V.closed_single_slots([c2], now, since=base + 600), [])  # slot cut by the window edge

    def _rr(self, text):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "rr.err"
            f.write_text(text)
            with mock.patch.object(V, "RR_LOG", f):
                st = {"rr_off": 1}
                return V.rr_check(st, 0)

    def test_dead_cycle_rc_fails(self):
        st, det = self._rr("x\n2026-12-06 22:00:00,1 INFO lane 1d rc=1 12.0s \n"
                           "2026-12-06 22:00:00,2 ERROR lane 1d failed: Traceback boom\n")
        self.assertEqual(st, V.FAIL)
        self.assertIn("rc=1", det)

    def test_good_rc_ok(self):
        st, _ = self._rr("x\n2026-12-06 22:00:00,1 INFO lane 1d rc=0 812.0s \n")
        self.assertEqual(st, V.OK)


class TestTransitions(unittest.TestCase):
    def test_fail_posts_once_and_recovery_once(self):
        posts = []
        with mock.patch.object(V, "post", side_effect=lambda k, t, e: posts.append((k, t))):
            st = {}
            V.merge(st, [{"check": "x", "state": V.FAIL, "detail": "d"}], 100, True, "t")
            V.merge(st, [{"check": "x", "state": V.FAIL, "detail": "d"}], 200, True, "t")
            V.merge(st, [{"check": "x", "state": V.OK, "detail": ""}], 300, True, "t")
        self.assertEqual([k for k, _ in posts], ["alert", "note"])

    def test_metric_never_posts(self):
        posts = []
        with mock.patch.object(V, "post", side_effect=lambda k, t, e: posts.append(k)):
            st = {}
            V.merge(st, [{"check": "m", "state": V.METRIC, "detail": ""}], 1, True, "t")
            V.merge(st, [{"check": "m", "state": V.OK, "detail": ""}], 2, True, "t")
        self.assertEqual(posts, [])

    def test_warn_rate_limited(self):
        posts = []
        with mock.patch.object(V, "post", side_effect=lambda k, t, e: posts.append(k)):
            st = {}
            for i, s_ in enumerate((V.WARN, V.OK, V.WARN)):
                V.merge(st, [{"check": "w", "state": s_, "detail": ""}], 1000 + i, True, "t")
        self.assertEqual(posts, ["note"])                             # second warn within 12 h is silent


class TestRecords(unittest.TestCase):
    def test_append_and_replay_silence(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(V, "OUT", Path(d)):
            V.append({"a": 1})
            self.assertEqual(len(list(Path(d).glob("events_*.jsonl"))), 1)
            V.REPLAY["on"] = True
            try:
                for f in Path(d).glob("*"):
                    f.unlink()
                V.append({"a": 2})
                self.assertEqual(list(Path(d).glob("*")), [])
            finally:
                V.REPLAY["on"] = False


if __name__ == "__main__":
    unittest.main()
