from datetime import date, timedelta
from pathlib import Path
import tempfile
import unittest

from tools.evaluations import pipeline as flow
from tools.evaluations.verify_sources import reset_contract


class PipelineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "case.md").write_text("核验记录")
        self.today = date(2026, 12, 22)
        self.case = dict(key="paper/123", date=str(self.today), note="case.md", reason="查证")
        self.ready = dict(self.case, state="ready", owner="V22", baseline="abc12345",
                          evidence="source", counterexample="exception")
        self.work = {"paper/123": (str(self.today), "question")}

    def test_lifecycle(self):
        events = [self.ready]
        todo = flow.queue(self.work, events, self.today, self.root)
        self.assertEqual(todo["research"], [])
        self.assertEqual(flow.choose_slot(self.today, todo, []), "maintain")
        self.assertEqual(flow.choose_slot(self.today, todo, events), "idle")
        events.append(dict(self.case, state="integrated", owner="V22", test="X06", checks="T0"))
        self.assertFalse(any(flow.queue(self.work, events, self.today, self.root).values()))

    def test_cannot_skip_evidence_or_approval(self):
        for events in [[dict(self.case, state="integrated")],
                       [dict(self.ready, counterexample="")],
                       [dict(self.case, state="decision"), self.ready],
                       [self.ready, dict(self.case, state="integrated", owner="V25")]]:
            with self.assertRaises(ValueError):
                flow.history(events, self.root)

    def test_retry_and_red_flag(self):
        retry = self.today + timedelta(days=1)
        events = [dict(self.case, state="deferred", retry=str(retry))]
        self.assertFalse(flow.queue(self.work, events, self.today, self.root)["research"])
        self.assertEqual(len(flow.queue(self.work, events, retry, self.root)["research"]), 1)
        alerts = flow.inputs([], {}, [], ["V01 基线漂移"])
        self.assertEqual(flow.choose_slot(retry, flow.queue(alerts, [], retry), events), "urgent")

    def test_week_and_fallback(self):
        todo = dict(research=["x"], maintain=["y"], urgent=[])
        monday = self.today - timedelta(days=1)
        self.assertEqual([flow.choose_slot(monday + timedelta(days=i), todo, []) for i in range(7)],
                         ["research", "maintain"] * 3 + ["review"])
        self.assertEqual(flow.choose_slot(self.today, dict(todo, maintain=[]), []), "research")
        self.assertEqual(flow.choose_slot(self.today, dict(todo, maintain=[], research=[]), []), "idle")

    def test_rename_and_symbol(self):
        f = self.root / "case.md"
        f.write_text("old/path.py::Class.method")
        self.assertEqual(flow.impact({"A": f}, ["new/path.py", "Class.method"]), {"A": ["Class.method"]})

    def test_short_circuit_regression(self):
        source = ("class MultiConnector:\n    def reset_cache(self):\n"
                  "        results = [c.reset_cache() is not False for c in self._connectors]\n"
                  "        return all(results)")
        self.assertTrue(reset_contract(source))
        self.assertFalse(reset_contract(source.replace("[", "(").replace("]", ")")))

    def test_ledger_references_real_candidates(self):
        reports = [(p.name, p.read_text()) for p in flow.daily.DIR.glob("????-??-??.md")]
        questions = flow.run.parse((flow.run.DOC / "questions.md").read_text())
        self.assertEqual(flow.daily.audit(reports, questions), [])
        candidates = flow.inputs(reports, questions, [], [])
        self.assertIn("vllm/70650", candidates)


class RetrievalRegression(unittest.TestCase):
    def test_pipeline_parallelism_aliases(self):
        for query in ("流水并行", "流水线并行", "PP", "pipeline-parallel", "Pipeline Parallelism"):
            expanded = set(flow.run.tokens(flow.run.expand_terms(query)))
            self.assertTrue({"pp", "pipeline", "parallelism"} <= expanded)
        for query in ("data pipeline", "application", "pipeline parallelismXYZ"):
            self.assertNotIn("pp", set(flow.run.tokens(flow.run.expand_terms(query))))

    def test_v05_and_paraphrases_retrieve_distributed_owner(self):
        paths = flow.run.corpus()
        search = flow.run.search_index({k: flow.run.visible(p.read_text(encoding="utf8"))
                                        for k, p in paths.items()})
        question = flow.run.parse((flow.run.DOC / "questions.md").read_text(encoding="utf8"))["V05"]
        for prompt in (question.prompt, "开启流水线并行时，第二代执行器怎样拿到末级采样结果？",
                       "Can the vLLM V2 model runner use pipeline parallelism?"):
            with self.subTest(prompt=prompt):
                self.assertTrue(question.owners.issubset({key for key, _ in search(prompt)[:8]}))
