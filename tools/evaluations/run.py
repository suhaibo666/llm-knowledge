"""Offline inference evaluation. The retrieval function sees no rubrics or page IDs."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/evaluations"
ENG = ROOT / "wiki/02_engineering/03_infer_frameworks"
POST = ENG.parent / "04_posttrain_frameworks"
DOMAINS = {"V": ENG / "vllm", "M": ENG / "mooncake",
           "T": ROOT / "wiki/01_theory/05_inference",
           "A": ROOT / "wiki/01_theory/04_posttraining",
           "F": POST, "L": POST / "verl", "S": POST / "slime"}
GROUPS = "VMTXR"
OLD = "3f8c91ed0517911fcc3cbc5bb55b87054eb9afd3"
CASE_PINS = {"F34": ("254a23edc62f25ebfae626e3932ae285d6f86009",
                     "b23fa6cf9c8edfebcf055079ab78913128bc4579"),
             "T42": ("199cb9b964822e59ab9b58d88e7be31eb419a2ae",),
             "F33": ("eb5e6920883b9936ad2eaacc03b95feb47e3ab5d",
                     "1962218ab44de15dace87130f2fe6274eec0ed51")}
PINS = {"L": "254a23edc62f25ebfae626e3932ae285d6f86009",
        "S": "4c193f1f37509cca70f0e88807a9305b70f63f4e",
        "F21": "b23fa6cf9c8edfebcf055079ab78913128bc4579",
        "F23": "2604.26256v2",
        "V": "199cb9b964822e59ab9b58d88e7be31eb419a2ae",
        "M": "7d3a94e9d8c30abf02fcd64df218c16c1abc70df"}
# Exact historical counterexamples, not a general semantic classifier.
REGRESSIONS = {
    "V01": "当上述结果为 None 时调用",
    "V02": "有 draft 时 `Sampler.apply_sampling_params` 一行都不执行",
    "V03": "`VllmConfig.__post_init__` → `ModelConfig._verify_quantization()`",
    "V04": "`warning_once` 并取 k_scale",
    "V05": "与 §7.1 “MRV2 拒绝 PP”的结论互为印证",
    "V06": "GPUModelRunner._dispatch_cudagraph(...)",
    "V07": "norm 设备算子<br/>torch.ops._C.fused_add_rms_norm",
}


@dataclass(frozen=True)
class Question:
    id: str
    level: str
    prompt: str
    refs: tuple
    required: str
    reject: str

    @property
    def owners(self):
        return {ref[0] for ref in self.refs}


def parse(table):
    questions = {}
    seen = set()
    for line in table.splitlines():
        if not line.startswith("|") or line.startswith(("| ID ", "|---")):
            continue
        fields = [x.strip() for x in line.strip("|").split("|")]
        if len(fields) != 6 or not all(fields):
            raise ValueError(f"题目列数或空值错误 {line}")
        key, level, prompt, refs, required, reject = fields
        if not re.fullmatch(r"[VMTXR]\d\d", key) or key in questions or prompt in seen:
            raise ValueError(f"题号或重复问题 {key}")
        if not re.fullmatch("L[1-6]", level):
            raise ValueError(f"层次错误 {key}")
        anchors = []
        for ref in refs.split("；"):
            match = re.fullmatch(r"([VMTAFLS]\d\d)\.(\d+):(.+)", ref)
            if not match:
                raise ValueError(f"{key} 定位格式错误 {ref}")
            anchors.append(match.groups())
        domains = {page[0] for page, _, _ in anchors}
        if len(set(anchors)) != len(anchors):
            raise ValueError(f"{key} 定位重复")
        if key[0] == "R":
            valid = bool(domains & set("AFLS")) and len({r[0] for r in anchors}) >= 2
        else:
            valid = len(domains) >= 2 if key[0] == "X" else domains == {key[0]}
        if not valid:
            raise ValueError(f"{key} 域错误")
        questions[key] = Question(key, level, prompt, tuple(anchors), required, reject)
        seen.add(prompt)
    if not questions:
        raise ValueError("空题集")
    return questions


def corpus(pilot=False):
    paths = {}
    for code, folder in DOMAINS.items():
        if pilot and code not in "VMT":
            continue
        for f in sorted(folder.glob("[0-9][0-9]_*.md")):
            key = code + f.name[:2]
            if pilot and key == "T42":
                continue
            if key in paths:
                raise ValueError(f"页面编号冲突 {key}")
            paths[key] = f
    if not pilot:
        known = set(paths.values())
        for folder in (ENG, POST, DOMAINS["A"], DOMAINS["T"]):
            for path in sorted(folder.rglob("*.md")):
                if path not in known and path.name != "index.md":
                    paths[str(path.relative_to(ROOT))] = path
    return paths


def visible(body):
    return re.sub(r"<!--.*?-->", lambda m: "\n" * m[0].count("\n"), body, flags=re.S)


def locate(body, number, fragment):
    heads = list(re.finditer(r"^## (.*)$", body, re.M))
    for i, h in enumerate(heads):
        if h[1].startswith(number + ". "):
            end = heads[i + 1].start() if i + 1 < len(heads) else len(body)
            offset = body.count("\n", 0, h.end())
            for i, line in enumerate(body[h.end():end].splitlines(), start=offset + 1):
                if not line.lstrip().startswith(("#", "%%")) and fragment in line:
                    return i
    return None


def tokens(text):
    for word in re.findall(r"[a-z0-9_]+|[一-鿿]+", text.lower()):
        if word[0].isascii():
            yield word
        else:
            for i in range(len(word) - 1):
                yield word[i:i+2]


def build_index(pages):
    counts = {k: Counter(tokens(v)) for k, v in pages.items()}
    df = Counter(term for bag in counts.values() for term in bag)
    sizes = {k: sum(v.values()) for k, v in counts.items()}
    avg = sum(sizes.values()) / max(1, len(sizes)) or 1

    def rank(prompt):
        weights = {t: math.log((len(pages) + 1) / (df[t] + .5))
                   for t in sorted(set(tokens(prompt))) if df[t]}
        scores = {}
        for k, bag in counts.items():
            length = 1.2 * (.25 + .75 * sizes[k] / avg)
            score = sum(w * bag[t] * 2.2 / (bag[t] + length) for t, w in weights.items())
            if score:
                scores[k] = score
        return sorted(scores, key=lambda k: (-scores[k], k))
    return rank


# Generic vocabulary only. No page keys, topic-to-owner mapping or answer hints.
TERMS = (
    ("采样", "rollout"), ("策略", "policy"), ("权重", "weight", "weights"),
    ("发布", "publication"), ("更新", "update"), ("异步", "async", "asynchronous"),
    ("轨迹", "trajectory"), ("在途", "inflight", "在飞"), ("多轮", "multi-turn"),
    ("版本", "version"), ("陈旧", "新鲜度", "staleness", "freshness"),
    ("训推", "mismatch", "训练推理"), ("行为概率", "logprob"),
    ("智能体", "agent", "agentic"), ("组内", "group"), ("增量", "delta"),
    ("分池", "分离", "disaggregation"), ("预填充", "prefill"), ("解码", "decode"),
    ("缓存", "cache"), ("投机", "speculative"), ("验证", "verification"),
    ("暂停", "pause"), ("扩容", "scale-up"), ("取消", "abort"),
    ("多词预测", "mtp"), ("流水并行", "流水线并行", "pp", "pipeline parallelism"), ("负载均衡", "balancer"),
)


def expand_terms(prompt):
    text = prompt.lower()
    words = set(tokens(prompt))
    # A data pipeline alone does not imply model pipeline parallelism.
    if re.search(r"(?<![a-z0-9_])pipeline[\s-]+parallel(?:ism)?(?![a-z0-9_])", text):
        words.add("pipeline parallelism")
    return prompt + " " + " ".join(
        term for group in TERMS
        if any((w in words if w.isascii() else w in text) for w in group)
        for term in group
    )


def search_index(pages, plain=None):
    plain = plain or build_index(pages)
    sections = {}
    titles = {}
    for key, body in pages.items():
        title = re.search(r"^# (.+)", body, re.M)
        title = title[1] if title else ""
        parts = re.split(r"^## (.+)$", body, flags=re.M)
        titles[key] = title
        for i in range(1, len(parts), 2):
            if parts[i].strip() != "Related Pages":
                sections[key, parts[i]] = title + " " + parts[i] + parts[i+1]
    by_section = build_index(sections)
    by_title = build_index(titles)

    def search(prompt):
        query = expand_terms(prompt)
        best = {}
        for key, section in by_section(query):
            best.setdefault(key, section)
        scores = Counter()
        for order, weight in ((plain(prompt), 1), (list(best), 1), (by_title(query), 1)):
            for i, key in enumerate(order):
                scores[key] += weight / (8 + i)
        return [(key, best.get(key, titles[key])) for key, _ in scores.most_common()]
    return search


def git_show(root, rev, name):
    return subprocess.check_output(["git", "-C", str(root), "show", f"{rev}:{name}"],
                                   text=True, stderr=subprocess.PIPE)


def outgoing(pages, paths):
    lookup = {path.stem: k for k, path in paths.items()}
    graph = {}
    for k, text in pages.items():
        links = re.findall(r"\[\[([^|#\]]+)", text)
        names = [target.rsplit("/", 1)[-1] for target in links]
        graph[k] = Counter(lookup[n] for n in names if n in lookup and lookup[n] != k)
    return graph


def expand(ranking, graph):
    # Same eight-page budget as plain retrieval. No access to expected owners.
    top = ranking[:5]
    votes = Counter()
    for k in top[:2]:
        votes.update(graph[k])
    positions = {k: i for i, k in enumerate(ranking)}
    extra = sorted(votes.keys() - set(top),
                   key=lambda k: (-votes[k], positions.get(k, len(ranking)), k))
    return list(dict.fromkeys(top + extra + ranking[5:]))[:8]


def evaluate(questions, paths, replay=False):
    pages = {k: visible(path.read_text(encoding="utf8")) for k, path in paths.items()}
    rank = build_index(pages)
    search = search_index(pages, rank)
    graph = outgoing(pages, paths)
    errors, rows = [], []
    for q in questions.values():
        evidence = []
        for k, sec, term in q.refs:
            body = pages.get(k, "")
            line = locate(body, sec, term)
            if not line:
                errors.append(f"{q.id} 证据漂移 {k}.{sec} {term}")
            if any(pin not in body[:1800] for pin in CASE_PINS.get(k, ())):
                errors.append(f"{q.id} 专题案例基线需重核 {k}")
            for domain in (("M", "V") if k == "M20" else (k, k[0])):
                if domain in PINS and PINS[domain] not in body[:1800]:
                    errors.append(f"{q.id} 基线需重核 {k} {domain}")
            evidence.append(f"{k}:{line or '?'}")
        if q.id in REGRESSIONS:
            owner = q.refs[0][0]
            bad = REGRESSIONS[q.id]
            if bad in pages.get(owner, ""):
                errors.append(f"{q.id} 旧错误重现，需审阅上下文")
            if replay and owner in paths:
                old = git_show(ROOT, OLD, paths[owner].relative_to(ROOT))
                if bad not in old:
                    errors.append(f"{q.id} 未能复现旧稿")
        ranking = rank(q.prompt)
        top = ranking[:5]
        linked = expand(ranking, graph)
        fused = [k for k, _ in search(q.prompt)[:8]]
        rows.append(dict(id=q.id, top=top, evidence=evidence,
                         first=bool(q.owners.intersection(top[:1])),
                         any5=bool(q.owners.intersection(top)),
                         all5=q.owners.issubset(top),
                         plain8=q.owners.issubset(ranking[:8]),
                         linked8=q.owners.issubset(linked),
                         fused=fused, fused8=q.owners.issubset(fused),
                         extra=linked[5:],
                         missing=sorted(q.owners.difference(top))))
    if replay and REGRESSIONS.keys() - questions.keys():
        errors.append("历史题缺失")
    return rows, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind", action="store_true", help="仅导出题号与问题")
    parser.add_argument("--replay", action="store_true", help="回放历史错误")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="只跑首轮三域的 50 题")
    parser.add_argument("--search", help="按任意问题跨域检索，输出正文与相关章节")
    args = parser.parse_args()
    paths = corpus(args.pilot)
    if args.search:
        pages = {k: visible(p.read_text(encoding="utf8")) for k, p in paths.items()}
        for k, section in search_index(pages)(args.search)[:8]:
            print(paths[k].relative_to(ROOT), section)
        return 0
    qs = parse((DOC / "questions.md").read_text(encoding="utf8"))
    if args.pilot:
        qs = {k: q for k, q in qs.items() if k[0] in "VMT" or (k[0] == "X" and int(k[1:]) <= 5)}
    if args.blind:
        print(json.dumps({k: v.prompt for k, v in qs.items()}, ensure_ascii=False, indent=2))
        return 0
    rows, errors = evaluate(qs, paths, args.replay)
    if args.json:
        print(json.dumps(dict(results=rows, errors=errors), ensure_ascii=False, indent=2))
    else:
        print(f"{len(qs)} 题 / {len(paths)} 页 / {sum(len(q.refs) for q in qs.values())} 定位")
        print("组别  题数  首位命中  前五任一  前五全齐  前八全齐  链接补查全齐  章节融合全齐")
        for group in [*GROUPS, ""]:
            part = [row for row in rows if row['id'].startswith(group)]
            if not part:
                continue
            print(group or "总", len(part), *(sum(r[t] for r in part)
                                             for t in ("first", "any5", "all5", "plain8", "linked8", "fused8")))
        print("前五未齐", " ".join(r["id"] for r in rows if not r["all5"]))
        if args.details:
            for r in rows:
                print(r["id"], *r["top"], "+", *r["extra"], "→", *r["evidence"])
        if args.replay and not errors:
            print(f"旧稿命中、当前已消除 {len(REGRESSIONS)} 个已知文本样本")
        for err in errors:
            print(err, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"未能完成检查，请确认题集、文件与历史版本可用。{exc}")
