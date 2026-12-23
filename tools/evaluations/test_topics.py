from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from tools.evaluations import topics


class TopicTests(unittest.TestCase):
    def setUp(self):
        self.topic = dict(id="example", question="问题", sources=["r/1", "s/2"],
                          scores=dict.fromkeys(topics.AXES, 2), gap="缺口", evidence="实现与测试",
                          counterexample="反例", next="核查")
        self.sources = {"r/1", "s/2", "p/3"}

    def test_quality_gates(self):
        self.assertEqual(topics.classify(self.topic), (8, "可建专题"))
        self.topic["scores"]["evidence"] = 1
        self.assertEqual(topics.classify(self.topic), (7, "优先深研"))
        self.topic["scores"]["gap"] = 0
        self.assertEqual(topics.classify(self.topic)[1], "复用或停止")
        self.topic["scores"]["gap"] = True
        with self.assertRaises(ValueError):
            topics.classify(self.topic)

    def test_unassigned_and_invalid_sources(self):
        _, unseen = topics.check([self.topic], self.sources, {}, {}, {})
        self.assertEqual(unseen, {"p/3"})
        self.assertNotEqual(topics.classify(dict(self.topic, sources=["r/1"]))[1], "可建专题")
        for invalid in (["r/1", "r/1"], ["unknown/1"], []):
            with self.assertRaises(ValueError):
                topics.check([dict(self.topic, sources=invalid)], self.sources, {}, {}, {})

    def test_published_has_route_owner_and_regression_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            route = root / "route.md"
            self.topic.update(owner="F33", route="route", tests=["R11", "R12"])
            events = {"topic/example": dict(state="integrated", owner="F33", test="R11")}
            qs = {key: SimpleNamespace(owners={"F33"}) for key in self.topic["tests"]}
            args = ([self.topic], self.sources, {"F33": Path("guide.md")}, qs, events, root)
            route.write_text("[[guide]]")
            with self.assertRaises(ValueError):
                topics.check(*args)
            route.write_text("[[first]] [[second]] [[guide|正文]]")
            self.assertEqual(topics.check(*args)[0][0][2], "已归档正文")
            qs["R12"].owners = {"F12"}
            with self.assertRaises(ValueError):
                topics.check(*args)

    def test_queue_deduplicates_and_preserves_wednesday(self):
        from tools.evaluations.pipeline import prioritize_topics

        pending = [("r/1", "a"), ("s/2", "b"), ("gap/R01", "gap")]
        for day, expected in ((0, "topic/example"), (2, "gap/R01")):
            todo = {"research": pending.copy()}
            prioritize_topics(todo, [self.topic], {}, day)
            self.assertEqual(todo["research"][0][0], expected)
            self.assertEqual(len(todo["research"]), 2)
        todo = {"research": pending.copy()}
        prioritize_topics(todo, [self.topic], {"topic/example": {"state": "integrated"}}, 0)
        self.assertEqual(todo["research"], [("gap/R01", "gap")])

    def test_new_topic_can_reserve_but_not_publish_missing_page(self):
        from tools.evaluations.pipeline import valid_owner

        event = dict(owner="F34", state="ready", planned_file="34_weights_guide.md")
        self.assertTrue(valid_owner("topic/weights", event, {}))
        self.assertFalse(valid_owner("gap/R01", event, {}))
        self.assertFalse(valid_owner("topic/weights", dict(event, state="integrated"), {}))
        self.assertFalse(valid_owner("topic/weights", dict(event, planned_file="../34_other.md"), {}))

    def test_diagnostic_cases(self):
        # Toy checks of branch selection only, not model execution.
        def uses_temperature(values, row):
            start = row // 2048 * 2048
            return any(t >= 1e-5 and t != 1 for t in values[start:start+2048])
        rows = [1.] * 2048 + [.7]
        self.assertFalse(uses_temperature(rows, 2047))
        rows[2046] = .7
        self.assertTrue(uses_temperature(rows, 2047))
        rows[2046] = 0.
        self.assertFalse(uses_temperature(rows, 2047))
        peaks = [float("inf")] * 3 + [1.] * 5
        mask = [True] * 3 + [False] * 5
        def peak(data):
            if len(data) != len(mask):
                return max(data)
            return max(x for x, pad in zip(data, mask) if not pad)
        self.assertEqual(peak(peaks), 1.)
        self.assertEqual(peak(peaks[3:6]), 1.)
        self.assertEqual(max(peaks), float("inf"))
