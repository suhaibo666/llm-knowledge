"""Replay the two teaching examples. No hardware, device timing or model dependencies."""
import re
import unittest

from tools.evaluations import pipeline, run, topics


def article(key):
    return run.corpus()[key].read_text(encoding="utf8")


def finish(order, returns):
    available = 0
    finished = {}
    for name, earliest in order:
        loaded = max(available, earliest) + 4
        available = max(returns[name], loaded) + 2
        finished[name] = available
    return max(9, finished["G"]), max(finished.values())


class Scheduling(unittest.TestCase):
    def test_one_slot_and_late_tool(self):
        body = article("F34")
        ready = {"G": max(5, 12), "H": 8}
        orders = [[("H", 8), ("G", 12)], [("G", 4), ("H", 8)], [("H", 4), ("G", 8)]]
        results = [finish(order, ready) for order in orders]
        self.assertEqual(results, [(20, 20), (14, 20), (16, 16)])
        rows = [s for s in body.splitlines() if s.startswith(("| 只等", "| 先为", "| 按预计"))]
        self.assertEqual(len(rows), 3)
        for row, (group, total) in zip(rows, results):
            self.assertTrue(row.endswith(f"| {group} 秒 | {total} 秒 |"))
        self.assertEqual(finish(orders[1], dict(ready, G=18)), (20, 26))
        self.assertEqual(finish(orders[2], dict(ready, G=18)), (20, 20))
        self.assertIn("第 26 秒", body)

    def test_complete_groups_can_expire_before_consumption(self):
        body = article("F34")
        groups = {
            label: (int(t), int(a), int(b), int(version))
            for label, t, a, b, version in re.findall(
                r"^\| ([A-D]) \| (\d+) 秒 \| (\d)、(\d) \| (\d+) \|", body, re.M)
        }
        self.assertEqual(set(groups), set("ABCD"))

        def earliest(arrivals, release=None):
            for now in sorted({g[0] for g in arrivals.values()}):
                policy = 9 if release is not None and now >= release else 8
                eligible = sorted(
                    (t, name) for name, (t, a, b, version) in arrivals.items()
                    if t <= now and abs(a-b) > 1e-6 and 0 <= policy-version <= 1
                )
                if len(eligible) >= 2:
                    return "、".join(name for _, name in eligible[:2]), now
            return None

        extra = dict(groups, E=(5, 0, 1, 8))
        delayed = dict(extra, C=(11, *extra["C"][1:]))
        for case, expected in [(groups, ("C、D", 9)), (extra, ("E、C", 6)), (delayed, ("E、D", 9))]:
            self.assertEqual(earliest(case), expected)
            self.assertIn(f"| {expected[0]} | {expected[1]} 秒 |", body)
        self.assertIsNone(earliest(groups, release=7))
        self.assertIn("第 9 秒也只剩 D", body)

    def test_admission_is_not_concurrency(self):
        capacity = min(8 - 3, (4 + 1 + 1) * 4 - 20 - 3)
        self.assertLess(capacity, 4)
        self.assertIn(f"版本余量只剩 {capacity} 条", article("F34"))


class Performance(unittest.TestCase):
    def test_join_and_serial_counterexample(self):
        text = article("T42")
        pairs = [(6, 4), (6, 1), (3, 4), (3, 1)]
        times = [2 + max(c, t) + 1 for c, t in pairs]
        self.assertEqual(times, [9, 9, 7, 6])
        for (c, t), elapsed in zip(pairs, times):
            self.assertIn(f"| {c} | {t} | {elapsed} | {9-elapsed} |", text)
        self.assertIn(f"基线改为 {2 + sum(pairs[0]) + 1} 毫秒", text)

    def test_dedup_can_hide_an_overlap_regression(self):
        text = article("T42")
        main, shared, duplicate, join, finish = 6, 4, 2, 0.5, 1
        serial = main + shared + finish
        original = duplicate + serial
        parallel = lambda slow: max(slow, shared) + join + finish
        self.assertEqual(original - parallel(main), 5.5)
        self.assertEqual(serial - parallel(main), 3.5)
        self.assertLess(serial, parallel(10))
        self.assertLess(parallel(10), original)
        limit = serial - finish - join
        self.assertEqual(parallel(limit), serial)
        self.assertIn(f"最慢分支必须短于 {limit} 毫秒", text)
        self.assertIn(f"比 B 慢 {parallel(10) - serial} 毫秒", text)

    def test_mean_cannot_bound_worst_gap(self):
        a, b = (20, 20, 20), (5, 5, 50)
        self.assertEqual(sum(a), sum(b))
        self.assertEqual([max(x) <= 40 for x in (a, b)], [True, False])
        self.assertIn("5、5、50 毫秒", article("T42"))


class Tracking(unittest.TestCase):
    def test_verified_material_is_separate_from_daily_feed(self):
        ref = dict(url="https://example.org/a", locator="fig 2", scope="test")
        daily = [("one", "## 候选 abc/1")]
        self.assertEqual(topics.source_keys(daily, {"paper/2": ref}), {"abc/1", "paper/2"})
        for invalid in ({"abc/1": ref}, {"a": ref, "b": ref}, {"paper/2": dict(ref, scope="")}):
            with self.assertRaises(ValueError):
                topics.source_keys(daily, invalid)

    def test_reopen_only_when_new_material_arrives(self):
        item = dict(id="x", question="which", scores=dict.fromkeys(topics.AXES, 2), sources=["old", "new"])
        for reviewed, count in [(["old"], 1), (["new", "old"], 0)]:
            todo = {"research": [("new", "duplicate")]}
            events = {"topic/x": dict(state="integrated", sources=reviewed)}
            pipeline.prioritize_topics(todo, [item], events, 0)
            self.assertEqual(len(todo["research"]), count)
            if count:
                self.assertEqual(todo["research"][0][0], "topic/x")
