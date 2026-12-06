"""lab.ai: CLI wrapper, job plumbing and the diagnose rate limit, with a fake CLI (no model call)."""
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lab.ai import cli, common, diagnose, ingredients, postmortem, run


def _fake_cli(d, answer="ANSWER"):
    p = Path(d) / "fakecli"
    p.write_text("#!/bin/bash\n# record argv and stdin\necho \"$@\" > " + str(Path(d) / "argv") +
                 "\ncat > " + str(Path(d) / "stdin") + f"\necho '{answer}'\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


class TestCli(unittest.TestCase):
    def test_no_tools_by_default_and_prompt_on_stdin(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(cli, "CLI", _fake_cli(d)):
                self.assertEqual(cli.ask("hello prompt"), "ANSWER")
            argv = (Path(d) / "argv").read_text()
            self.assertTrue(argv.rstrip("\n").endswith("--tools "))  # empty tool list is the last arg
            self.assertNotIn("allowedTools", argv)
            self.assertIn("--strict-mcp-config", argv)
            self.assertEqual((Path(d) / "stdin").read_text(), "hello prompt")

    def test_tools_are_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(cli, "CLI", _fake_cli(d)):
                cli.ask("x", tools=("WebSearch", "WebFetch"))
            argv = (Path(d) / "argv").read_text()
            self.assertIn("--tools WebSearch,WebFetch", argv)
            self.assertIn("--allowedTools WebSearch,WebFetch", argv)

    def test_failure_raises(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad"
            p.write_text("#!/bin/bash\necho boom >&2\nexit 3\n")
            p.chmod(0o755)
            with mock.patch.object(cli, "CLI", str(p)):
                with self.assertRaises(RuntimeError):
                    cli.ask("x")


class TestDiagnose(unittest.TestCase):
    def test_rate_limit_and_quiet_period(self):
        with tempfile.TemporaryDirectory() as d:
            calls = []
            with mock.patch.object(common, "STATE", Path(d) / "s.json"), \
                    mock.patch.object(common, "DOCS", Path(d)), \
                    mock.patch.object(diagnose, "problems", return_value=(["evo:cycle_errors"], {"x": 1})), \
                    mock.patch.object(diagnose.cli, "ask", side_effect=lambda *a, **k: calls.append(1) or "diag"), \
                    mock.patch.object(common, "post"):
                r1 = diagnose.run(dry=True)
                r2 = diagnose.run(dry=True)                       # same signature: quiet
            self.assertTrue(r1.endswith(".md"))
            self.assertTrue(r2.startswith("known"))
            self.assertEqual(len(calls), 1)

    def test_no_problem_no_call(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(common, "STATE", Path(d) / "s.json"), \
                    mock.patch.object(diagnose, "problems", return_value=([], {})), \
                    mock.patch.object(diagnose.cli, "ask", side_effect=AssertionError("no call")):
                self.assertEqual(diagnose.run(dry=True), "no problems")


class TestJobs(unittest.TestCase):
    def test_ingredient_names_read(self):
        if not os.path.exists(ingredients.SRC):
            self.skipTest("old system not present")
        n = ingredients.existing()
        self.assertGreater(len(n), 20)

    @unittest.skipUnless(os.path.exists(common.EVO_DB), "old system DB not present")
    def test_postmortem_compute_readonly(self):
        d = postmortem.compute()
        self.assertIn("books", d)
        if d["books"]:
            self.assertIn("by_island", d)
            json.dumps(d, default=str)

    def test_postmortem_llm_sees_totals_only(self):
        fake = {"books": 3, "days": 5, "ew_cum": 0.01, "by_island": {"flow": {}}, "best": [{"key": "k"}],
                "by_layer": {}, "by_family": {}, "by_op": {}, "worst": []}
        seen = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(postmortem, "compute", return_value=fake), \
                mock.patch.object(postmortem.cli, "ask", side_effect=lambda p, **k: seen.append(p) or "x"), \
                mock.patch.object(common, "DOCS", Path(d)), mock.patch.object(common, "post"):
            postmortem.run(dry=True)
            doc = next(Path(d).glob("AI_postmortem_*.md")).read_text()
        self.assertNotIn("by_island", seen[0])
        self.assertNotIn("best", seen[0].split("DATA:")[1])
        self.assertIn("H2", doc)

    def test_runner_isolates_failures(self):
        with mock.patch.dict(run.JOBS, {"a": lambda dry: 1 / 0, "b": lambda dry: "ok"}), \
                mock.patch.object(common, "post"):
            self.assertEqual(run.main(["a,b", "--dry-run"]), 1)

    def test_write_doc_name_served(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(common, "DOCS", Path(d)):
            p = common.write_doc("AI_x_20261206", "t")
            self.assertRegex(p.name, r"^[A-Za-z0-9_.-]+\.md$")


if __name__ == "__main__":
    unittest.main()
