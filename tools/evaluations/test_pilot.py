"""Regression checks for the reader-question pilot. No network or model required."""
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

from tools.evaluations import run


class Mechanics(unittest.TestCase):
    def test_hidden_comments_and_headers_do_not_count(self):
        raw = "## 1. foo\n<!-- foo\nfoo -->\n### foo\n%% foo\n正文"
        text = run.visible(raw)
        self.assertIsNone(run.locate(text, "1", "foo"))
        self.assertEqual(run.locate(text, "1", "正文"), 6)

    def test_reject_bad_contracts(self):
        row = "| V01 | L2 | 问题 | V02.1:foo | 依据 | 反例 |"
        for bad in ["", row + "\n" + row, row.replace("L2", "L7"),
                    row.replace("V01", "X01"), row.replace("V02.1:", ""),
                    row.replace("反例", "")]:
            with self.assertRaises(ValueError):
                run.parse(bad)

    def test_wrong_section_or_baseline_is_not_success(self):
        q = run.parse("| V01 | L2 | 缓存 | V02.1:foo | 依据 | 反例 |")
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "example.md"
            f.write_text("## 1. 缓存\n## 2. other\nfoo", encoding="utf8")
            rows, errors = run.evaluate(q, {"V02": f})
            self.assertTrue(rows[0]["first"])
            self.assertEqual(len(errors), 2)

    def test_real_counterexample_is_a_failure(self):
        q = run.parse("| V01 | L2 | 调度 | V02.2:AsyncScheduler | 依据 | 反例 |")
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "example.md"
            f.write_text(run.PINS["V"] + "\n## 2. 调度\nAsyncScheduler\n" + run.REGRESSIONS["V01"])
            self.assertIn("旧错误重现", run.evaluate(q, {"V02": f})[1][0])

    def test_link_budget_and_unknown_query(self):
        self.assertEqual(run.build_index({"A": "苹果"})("橙子"), [])
        ranking = list("ABCDEFGHI")
        graph = {"A": {"A": 3, "I": 1}, "B": {"I": 2}}
        self.assertEqual(run.expand(ranking, graph), list("ABCDEIFG"))

    def test_question_inventory(self):
        qs = run.parse((run.DOC / "questions.md").read_text(encoding="utf8"))
        for group, n in [("V", 18), ("M", 12), ("T", 15), ("X", 5), ("R", 10)]:
            for i in range(1, n + 1):
                self.assertIn(f"{group}{i:02}", qs)
        self.assertEqual({q.level for q in qs.values()}, {f"L{i}" for i in range(1, 7)})
        self.assertFalse(run.evaluate(qs, run.corpus())[1])


def page(key):
    return run.corpus()[key].read_text(encoding="utf8")


class Examples(unittest.TestCase):
    def test_t02_kv_bytes(self):
        text = page("T12")
        self.assertIn("S=6,L=2,H_q=4,d_k=d_v=8,b=2", text)
        for name, heads in [("MHA", 4), ("GQA", 2), ("MQA", 1)]:
            per_token = 2 * heads * (8 + 8) * 2
            row = next(s for s in text.splitlines() if s.startswith("| " + name + "，"))
            self.assertIn(f"| {heads} | {per_token} B | {6 * per_token} B |", row)

    def test_t08_online_softmax(self):
        # Scores 0, 0, log(2), log(2) correspond to weights 1, 1, 2, 2.
        text = page("T18")
        self.assertIn(r"(0,0,\ln2,\ln2)", text)
        self.assertIn("(0,2,4,6)", text)
        full = Fraction(0 + 2 + 2*4 + 2*6, 1 + 1 + 2 + 2)
        merged = (2*Fraction(1, 2) + 10) / (2*Fraction(1, 2) + 2)
        self.assertEqual(full, merged)
        self.assertNotEqual(full, (1 + 5) / 2)
        self.assertIn(f"输出 $o={merged}$", text)

    def test_t10_rejection_distribution(self):
        text = page("T23")
        def dist(prefix):
            row = next(line for line in text.splitlines() if line.startswith(prefix))
            return [Fraction(x.strip()) for x in row.split("|")[2:-1]]
        p, q = dist("| 目标 $p_2$"), dist("| 草稿 $q_2$")
        self.assertEqual(sum(p), 1)
        self.assertEqual(sum(q), 1)
        self.assertLess(p[1] / q[1], Fraction("0.7"))
        accepted = list(map(min, p, q))
        rejected = 1 - sum(accepted)
        residual = [(x-y)/rejected for x, y in zip(p, accepted)]
        self.assertIn("r_2=(" + ",".join(map(str, residual)) + ")", text)
        self.assertEqual([a+rejected*r for a, r in zip(accepted, residual)], p)

    def test_m02_transfer_slices(self):
        text = page("M10")
        sizes = [100, 64, 200]
        count = 0
        for i, size in enumerate(sizes):
            parts = []
            left = size
            while left > 64 + 16:
                parts.append(64)
                left -= 64
            parts.append(left)
            count += len(parts)
            row = next(s for s in text.splitlines() if s.startswith(f"| R{i}，{size} KiB"))
            self.assertEqual(row.split("|")[-2].strip(), "、".join(map(str, parts)))
        self.assertIn(f"共 {count} 片", text)
        self.assertIn(f"{sum(sizes)*1024:,} 字节", text)

    def test_v14_spec_break_even(self):
        text = page("V16")
        self.assertIn("[0.8,0.4]", text)
        length = 1 + .8 + .4
        for ms in (18, 25):
            self.assertIn(f"{ms/length:.2f}ms", text)
        self.assertLess(18 / length, 10)
        self.assertGreater(25 / length, 10)


class DailyWorkflow(unittest.TestCase):
    def test_invalid_and_repeated_sources(self):
        from tools.evaluations.daily import audit

        sample = """- 通用推理 完成 服务路由
- RL rollout 完成 版本发布
- 开放探索 受阻 网络失败
## 候选 arxiv/1234.56789v1
- 来源 [论文](https://arxiv.org/abs/1234.56789v1)
- 关联 T01
- 增量 测试增量
- 新题 测试问题
- 验证 测试判据"""
        qs = {"T01": None}
        self.assertEqual(audit([("a", sample)], qs), [])
        self.assertTrue(audit([("a", sample), ("b", sample)], qs))
        for invalid in ("来源", "新题", "https://", "T01", "RL rollout"):
            self.assertTrue(audit([("a", sample.replace(invalid, ""))], qs))

    def test_open_discovery_does_not_require_a_repository_or_existing_question(self):
        from tools.evaluations.daily import audit

        report = """- 通用推理 完成 缓存
- RL rollout 部分 生成
- 开放探索 完成 新机制
## 候选 example/42
- 来源 [原文](https://example.org/42)
- 关联 新方向 多机异构资源调度
- 增量 新假设
- 新题 能否成立
- 验证 对照测量"""
        self.assertEqual(audit([("a", report)], {}), [])
        self.assertTrue(audit([("a", report.replace("新方向", "R90"))], {}))
        self.assertTrue(audit([("a", report.replace("部分", "忽略"))], {}))

    def test_failed_track_is_retried(self):
        from datetime import date
        from tools.evaluations.daily import plan

        reports = [("2026-12-10.md", "- RL rollout 完成 论文"),
                   ("2026-12-12.md", "- RL rollout 受阻 网络故障\n- 通用推理 完成 新进展")]
        starts = {domain: start for domain, start, _ in plan(reports, date(2026, 12, 13))}
        self.assertEqual(starts["RL rollout"], date(2026, 12, 9))
        self.assertEqual(starts["通用推理"], date(2026, 12, 11))

    def test_search_without_rubrics(self):
        search = run.search_index({"one": "# 系统\n## API\nabc",
                                   "two": "# Framework\n## policy staleness\nrollout"})
        self.assertEqual(search("策略陈旧度")[0], ("two", "policy staleness"))
        self.assertEqual(search("unknownword"), [])

    def test_missing_body_or_match_order(self):
        from tools.evaluations.verify_sources import method, ordered

        self.assertFalse(ordered("a b c", "c", "a"))
        self.assertTrue(ordered("a b c", "a", "c"))
        with self.assertRaises(StopIteration):
            method("class A:\n    pass\nclass B(A):\n    def f(self): pass", "A", "f")
