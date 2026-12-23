"""Rotate topics and audit local reports. The scheduled agent does the actual searches."""
from datetime import date, timedelta
import re
import sys

from tools.evaluations import run

DIR = run.ROOT / "docs/radar/inference"
FIELDS = ("来源", "关联", "增量", "新题", "验证")
TRACKS = {
    "通用推理": (
        "服务路由、连续批处理、尾延迟与服务成本",
        "长上下文、前缀复用、分层缓存和预填充解码分离",
        "投机验证、约束解码与采样质量",
        "低精度、注意力与混合专家算子、编译和硬件适配",
        "多机并行、通信、弹性与容错",
        "多模态、智能体推理、推理时计算与端侧部署",
        "评测方法、正确性、功耗和吞吐成本",
    ),
    "RL rollout": (
        "异步采样、在途轨迹和策略陈旧度",
        "部分生成、长尾与多版本批处理",
        "行为概率、采样分布、训推一致性与重要性校正",
        "权重发布、增量同步、缓存失效与失败恢复",
        "多轮工具、环境与沙箱、奖励流水和组完成",
        "训练与推理资源共置、弹性调度和异构集群",
        "有效轨迹吞吐、评测、数据质量与端到端训练效率",
    ),
    "开放探索": ("不带项目名与已有题号，查找新系统、反例或两个领域的交叉机制",),
}


# Both tracks remain visible on days when the broader rotation has a different focus.
SPECIALS = {
    "AgentRL 调度": (
        "工具剩余等待、缓存恢复和无效预取",
        "轨迹优先级、组内长尾与奖励汇集",
        "样本新鲜度、版本切换与中断恢复",
        "沙箱、推理与训练之间的背压和公平性",
    ),
    "推理性能优化": (
        "首词排队、负载生成和长输入干扰",
        "解码关键路径、发射空隙和图填充",
        "多卡慢卡、通信重叠与专家路由",
        "质量约束下的达标吞吐、显存与成本",
    ),
}


def status(header, domain):
    m = re.search(rf"^- {re.escape(domain)} (完成|部分|受阻) [^\n]+", header, re.M)
    return m[1] if m else None


def plan(reports, today):
    for domain, topics in TRACKS.items():
        success = [date.fromisoformat(name[:-3]) for name, text in reports
                   if status(text.split("## 候选 ")[0], domain) == "完成"]
        start = max(success) - timedelta(days=1) if success else today - timedelta(days=30)
        yield domain, start, topics[today.toordinal() % len(topics)]


def audit(reports, questions):
    seen = {}
    errors = []
    for name, text in reports:
        cards = re.split(r"^## 候选 ", text, flags=re.M)
        if len(cards) > 6:
            errors.append(f"{name} 超过五条")
        for domain in TRACKS:
            if not status(cards[0], domain):
                errors.append(f"{name} 缺检索记录或状态 {domain}")
        for card in cards[1:]:
            key = card.partition("\n")[0].strip()
            if not re.fullmatch(r"[a-z0-9][a-z0-9._/-]+", key):
                errors.append(f"{name} 无效来源标识 {key}")
            if key in seen:
                errors.append(f"{name} 与 {seen[key]} 重复 {key}")
            seen[key] = name
            for field in FIELDS:
                if not re.search(rf"^- {field} \S.+", card, re.M):
                    errors.append(f"{name} {key} 缺 {field}")
            if not re.search(r"^- 来源 .*\(https://[^ )]+\)", card, re.M):
                errors.append(f"{name} {key} 缺来源链接")
            ref = re.search(r"^- 关联 (.+)", card, re.M)
            line = ref[1] if ref else ""
            ids = set(re.findall(r"(?<![a-zA-Z0-9])[A-Z]\d{2}(?![a-zA-Z0-9])", line))
            if ids - questions.keys() or not (ids or re.match(r"新方向\s+\S+", line)):
                errors.append(f"{name} {key} 请关联已知题或用新方向说明缺口")
    return errors


def main():
    qs = run.parse((run.DOC / "questions.md").read_text(encoding="utf8"))
    reports = [(p.name, p.read_text(encoding="utf8")) for p in sorted(DIR.glob("????-??-??.md"))]
    errors = audit(reports, qs)
    today = date.today()
    print(f"已检查 {len(reports)} 份简报，最近记录", reports[-1][0] if reports else "无")
    for domain, start, topic in plan(reports, today):
        print(domain, start, "至", today, "加查", topic)
    for name, options in SPECIALS.items():
        print("专项追踪", name, options[today.toordinal() % len(options)])
    for group in "RX":
        pool = [q for q in qs.values() if q.id.startswith(group)]
        item = pool[today.toordinal() % len(pool)]
        print("可选对照", item.id, item.prompt)
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
