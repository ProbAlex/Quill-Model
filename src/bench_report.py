"""Score the Kaggle benchmark runs, prepare and read the LLM-judged parts, and build the comparison.

    python src/bench_report.py pull   --labels base quill      # raw results -> evals/bench/<label>/
    python src/bench_report.py judge-prep --labels base quill  # blind judge tasks -> evals/bench/judge/
    (judges write evals/bench/judge/out/<task>.txt; see JUDGING below)
    python src/bench_report.py report --labels base quill      # tables, CIs, charts -> evals/bench/report/

Raw outputs (every prompt, response and per-item score) stay in evals/bench/<label>/ in
this repo and in the scratch repo under bench-results/<label>/.

JUDGING. Two suites have no automatic scorer and use an LLM judge, as their authors
intend: MT-Bench (FastChat's single-answer grading prompts, 1-10 per turn, reference
answers for math, reasoning and coding) and EQ-Bench Creative Writing v3 (its 22-criterion
rubric, 0-20 each). Each judge task holds exactly one answer with no model name, and the
tasks of both models are shuffled together, so the judge cannot tell which model wrote
what. evals/bench/judge/key.json maps task ids back to models and is only read by
`report`.
"""
import argparse, glob, hashlib, json, math, os, random, re, shutil, sys, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.environ.get("QUILL_BENCH_DIR") or os.path.join(ROOT, "evals", "bench")
JUDGE = os.path.join(BENCH, "judge")
SCRATCH = "leafyalex/quill-v2-scratch"

FASTCHAT = "https://raw.githubusercontent.com/lm-sys/FastChat/587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data/"
EQB = "https://raw.githubusercontent.com/EQ-bench/creative-writing-bench/c7c3ceef54c40a8ae02dc1c2e1a5e40970fe5c0b/data/"
NEED_REF = {"math", "reasoning", "coding"}   # FastChat's NEED_REF_CATS for MT-Bench

# name, suite, per-item field, summary field, higher-is-better, domain
METRICS = [
    ("IFEval (prompt-level strict)", "ifeval", "prompt_level_strict_acc", "Rule following"),
    ("IFEval (instruction-level loose)", "ifeval", None, "Rule following"),
    ("IFBench (prompt-level loose)", "ifbench", "loose_follow_all", "Rule following"),
    ("EQ-Bench Creative Writing v3", "eqbench", "piece_score", "Creative writing"),
    ("MT-Bench (1-10)", "mtbench", "mt_score", "Conversation"),
    ("HumanEval+ (pass@1)", "humaneval", "plus_pass", "Coding"),
    ("MBPP+ (pass@1)", "mbpp", "plus_pass", "Coding"),
    ("GSM8K", "gsm8k", "correct", "Math"),
    ("MATH-500", "math500", "correct", "Math"),
    ("MMLU-Pro", "mmlupro", "correct", "Knowledge"),   # named by mmlupro_variants() from its sample size
    ("GPQA Diamond", "gpqa", "correct", "Knowledge"),
]


def fetch(url):
    return urllib.request.urlopen(url).read().decode()


def load_rows(label, suite):
    path = os.path.join(BENCH, label, f"{suite}.jsonl")
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def item_id(suite, row):
    for key in ("key", "task_id", "question_id", "unique_id", "id"):
        if key in row:
            return f"{row[key]}"
    if suite == "eqbench":
        return f"{row['prompt_id']}-{row['iteration']}"
    if suite == "gsm8k":
        return hashlib.sha1(row["question"].encode()).hexdigest()[:12]
    raise KeyError(f"no id for {suite}")


# ---------------------------------------------------------------------------
def pull(labels):
    from huggingface_hub import snapshot_download
    tmp = os.path.join(BENCH, ".pull")
    snapshot_download(SCRATCH, allow_patterns=[f"bench-results/{l}/*" for l in labels], local_dir=tmp)
    for label in labels:
        dest = os.path.join(BENCH, label)
        os.makedirs(dest, exist_ok=True)
        for f in glob.glob(os.path.join(tmp, "bench-results", label, "*")):
            shutil.copy(f, dest)
        print(label, sorted(os.path.basename(f) for f in glob.glob(os.path.join(dest, "*.json"))))
    shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
def mtbench_tasks(label, prompts, refs):
    out = []
    for row in load_rows(label, "mtbench"):
        qid, cat = row["question_id"], row["category"]
        ref = refs.get(qid) if cat in NEED_REF else None
        q, a = row["turns"], row["answers"]
        for turn in (1, 2):
            name = ("single-math-v1" if ref else "single-v1") + ("-multi-turn" if turn == 2 else "")
            p = prompts[name]
            fields = {"question": q[0], "answer": a[0], "question_1": q[0], "question_2": q[1],
                      "answer_1": a[0], "answer_2": a[1]}
            if ref:
                fields.update(ref_answer_1=ref[0], ref_answer_2=ref[1])
            out.append({"suite": "mtbench", "label": label, "item": str(qid), "turn": turn,
                        "system": p["system_prompt"], "prompt": p["prompt_template"].format(**fields)})
    return out


def eqbench_tasks(label, template, criteria, negative):
    out = []
    for row in load_rows(label, "eqbench"):
        prompt = template.format(writing_prompt=row["prompt"], test_model_response=row["response"],
                                 creative_writing_criteria="\n".join("- " + c for c in criteria),
                                 lower_is_better_criteria=", ".join(negative))
        out.append({"suite": "eqbench", "label": label, "item": f"{row['prompt_id']}-{row['iteration']}",
                    "system": None, "prompt": prompt})
    return out


def judge_prep(labels, batch_size):
    prompts = {json.loads(l)["name"]: json.loads(l) for l in fetch(FASTCHAT + "judge_prompts.jsonl").splitlines() if l}
    refs = {json.loads(l)["question_id"]: json.loads(l)["choices"][0]["turns"]
            for l in fetch(FASTCHAT + "mt_bench/reference_answer/gpt-4.jsonl").splitlines() if l}
    template = fetch(EQB + "creative_writing_judging_prompt.txt")
    criteria = [c for c in fetch(EQB + "creative_writing_criteria.txt").splitlines() if c.strip()]
    negative = [c for c in fetch(EQB + "negative_criteria.txt").splitlines() if c.strip()]
    tasks = []
    for label in labels:
        tasks += mtbench_tasks(label, prompts, refs) + eqbench_tasks(label, template, criteria, negative)
    random.Random(7).shuffle(tasks)
    os.makedirs(os.path.join(JUDGE, "tasks"), exist_ok=True)
    os.makedirs(os.path.join(JUDGE, "out"), exist_ok=True)
    key, batches = {}, []
    for i, t in enumerate(tasks):
        tid = f"t{i:04d}"
        key[tid] = {k: t[k] for k in ("suite", "label", "item") if k in t} | ({"turn": t["turn"]} if "turn" in t else {})
        text = (f"[SYSTEM PROMPT]\n{t['system']}\n[END SYSTEM PROMPT]\n\n" if t["system"] else "") + t["prompt"]
        with open(os.path.join(JUDGE, "tasks", f"{tid}.txt"), "w") as f:
            f.write(text)
        if i % batch_size == 0:
            batches.append([])
        batches[-1].append(tid)
    json.dump(key, open(os.path.join(JUDGE, "key.json"), "w"), indent=1)
    json.dump(batches, open(os.path.join(JUDGE, "batches.json"), "w"))
    json.dump({"criteria": criteria, "negative": negative}, open(os.path.join(JUDGE, "eqbench_criteria.json"), "w"))
    print(f"{len(tasks)} judge tasks in {len(batches)} batches")


def parse_mt(text):
    m = re.search(r"\[\[(\d+\.?\d*)\]\]", text) or re.search(r"\[(\d+\.?\d*)\]", text)
    return float(m.group(1)) if m else None


def parse_eq(text, criteria, negative):
    """EQ-Bench's parser: 'Metric: score' lines after [Scores], scores above 20 dropped, negatives inverted."""
    text = text.split("[Scores]")[-1]
    scores = {}
    for name, val in re.findall(r"(.*?):\s*(?:Score\s+)?\[?(-?\d+(?:\.\d+)?)\]?", text):
        name = name.strip().strip("*- ")
        if name in criteria and float(val) <= 20:
            scores[name] = float(val)
    if not scores:
        return None, scores
    vals = [20 - v if k in negative else v for k, v in scores.items()]
    return sum(vals) / len(vals), scores


def judged_scores(labels):
    """{label: {suite: {item: score}}} from the judge outputs."""
    key = json.load(open(os.path.join(JUDGE, "key.json")))
    crit = json.load(open(os.path.join(JUDGE, "eqbench_criteria.json")))
    res = {l: {"mtbench": {}, "eqbench": {}} for l in labels}
    missing = []
    for tid, k in key.items():
        path = os.path.join(JUDGE, "out", f"{tid}.txt")
        if not os.path.exists(path):
            missing.append(tid)
            continue
        text = open(path).read()
        if k["suite"] == "mtbench":
            s = parse_mt(text)
            if s is not None:
                res[k["label"]]["mtbench"].setdefault(k["item"], {})[k["turn"]] = s
        else:
            s, _ = parse_eq(text, crit["criteria"], crit["negative"])
            if s is not None:
                res[k["label"]]["eqbench"][k["item"]] = s
    for l in labels:
        res[l]["mtbench"] = {q: (t[1] + t[2]) / 2 for q, t in res[l]["mtbench"].items() if 1 in t and 2 in t}
    if missing:
        print(f"WARNING: {len(missing)} judge outputs missing")
    return res


# ---------------------------------------------------------------------------
def mmlupro_variants(label):
    """MMLU-Pro's sample(s): mmlupro.jsonl, plus mmlupro-<n>.jsonl for a smaller sample kept after a top-up."""
    out = []
    for path in [os.path.join(BENCH, label, "mmlupro.json")] + sorted(glob.glob(os.path.join(BENCH, label, "mmlupro-*.json"))):
        if os.path.exists(path):
            k = json.load(open(path)).get("per_subject", 100)
            name = f"MMLU-Pro ({k} per subject{', partial' if k < 100 else ''})"
            out.append((name, os.path.basename(path)[:-5]))
    return out


def per_item(label, suite, field, judged):
    if suite in ("mtbench", "eqbench"):
        return judged.get(label, {}).get(suite, {})
    out = {}
    for r in load_rows(label, suite):
        if field == "plus_pass":
            v = r.get("base_status") == r.get("plus_status") == "pass"
        else:
            v = r[field]
            v = (sum(map(float, v)) / len(v)) if isinstance(v, list) else float(v)
        out[item_id(suite, r)] = float(v)
    return out


def paired_bootstrap(a, b, n=10000, seed=0):
    """95% CI of mean(b - a) over items both models answered."""
    ids = sorted(set(a) & set(b))
    d = [b[i] - a[i] for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n)], len(ids)


def report(labels):
    a, b = labels
    judged = judged_scores(labels) if os.path.exists(os.path.join(JUDGE, "key.json")) else {}
    out_dir = os.path.join(BENCH, "report")
    os.makedirs(out_dir, exist_ok=True)
    rows, missing = [], []
    metrics = []
    for name, suite, field, domain in METRICS:
        variants = mmlupro_variants(a) if suite == "mmlupro" else [(name, suite)]
        metrics += [(n, s, field, domain) for n, s in variants] or [(name, suite, field, domain)]
    for name, suite, field, domain in metrics:
        if field is None:   # a summary-only metric (instruction-level loose)
            sa, sb = (os.path.join(BENCH, l, f"{suite}.json") for l in labels)
            if os.path.exists(sa) and os.path.exists(sb):
                x, y = json.load(open(sa))["inst_level_loose_acc"], json.load(open(sb))["inst_level_loose_acc"]
                rows.append({"domain": domain, "metric": name, a: x, b: y, "delta": y - x, "ci": None, "n": None})
            continue
        xa, xb = per_item(a, suite, field, judged), per_item(b, suite, field, judged)
        if not xa or not xb:
            missing.append(name)
            continue
        delta, lo, hi, n = paired_bootstrap(xa, xb)
        ids = set(xa) & set(xb)
        rows.append({"domain": domain, "metric": name, a: sum(xa[i] for i in ids) / n, b: sum(xb[i] for i in ids) / n,
                     "delta": delta, "ci": [lo, hi], "n": n})
    scale = lambda m, v: v * 5 if "EQ-Bench" in m else (v if "MT-Bench" in m else 100 * v)
    lines = [f"| Domain | Benchmark | n | {a} | {b} | Change (95% CI) |", "|---|---|---|---|---|---|"]
    for r in rows:
        m = r["metric"]
        ci = "" if r["ci"] is None else f" [{scale(m, r['ci'][0]):+.1f}, {scale(m, r['ci'][1]):+.1f}]"
        sig = "" if r["ci"] is None or r["ci"][0] <= 0 <= r["ci"][1] else " *"
        lines.append(f"| {r['domain']} | {m} | {r['n'] or ''} | {scale(m, r[a]):.1f} | {scale(m, r[b]):.1f} | "
                     f"{scale(m, r['delta']):+.1f}{ci}{sig} |")
    lines += ["", "Accuracies in percent; EQ-Bench on its 0-100 scale; MT-Bench on 1-10. "
              "* = the 95% paired-bootstrap interval excludes zero."]
    if missing:
        lines += ["", "Not yet scored for both models: " + ", ".join(missing) + "."]
    text = "\n".join(lines) + "\n"
    open(os.path.join(out_dir, "results.md"), "w").write(text)
    json.dump(rows, open(os.path.join(out_dir, "results.json"), "w"), indent=1)
    print(text)
    chart(rows, labels, scale, out_dir)


def chart(rows, labels, scale, out_dir):
    """Change per benchmark with its 95% interval, one bar each."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping the chart")
        return
    rows = [r for r in rows if r["ci"] is not None]
    names = [r["metric"] for r in rows][::-1]
    vals = [scale(r["metric"], r["delta"]) for r in rows][::-1]
    lo = [v - scale(r["metric"], r["ci"][0]) for v, r in zip(vals, rows[::-1])]
    hi = [scale(r["metric"], r["ci"][1]) - v for v, r in zip(vals, rows[::-1])]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(rows) + 1))
    colors = ["#2b7a4b" if v >= 0 else "#b5473a" for v in vals]
    ax.barh(names, vals, xerr=[lo, hi], color=colors, ecolor="#333", capsize=3)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel(f"{labels[1]} minus {labels[0]} (points)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"deltas.{ext}"), dpi=200)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["pull", "judge-prep", "report"])
    p.add_argument("--labels", nargs="+", default=["base", "quill"])
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args()
    {"pull": lambda: pull(a.labels), "judge-prep": lambda: judge_prep(a.labels, a.batch_size),
     "report": lambda: report(a.labels)}[a.step]()


if __name__ == "__main__":
    main()
