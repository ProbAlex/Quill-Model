"""Benchmarks that compare the base model and Quill on equal terms, from their GGUFs.

    python src/bench.py run    --gguf BASE.gguf  --label base
    python src/bench.py run    --gguf QUILL.gguf --label quill
    python src/bench.py report --labels base quill

Both models run in the same llama.cpp build, at the same quant, with the same
settings and seeds. `run` starts llama-server, then measures:

ifeval    Instruction following: IFEval (541 prompts with checkable instructions),
          greedy, scored with the IFEval checker from EleutherAI's
          lm-evaluation-harness.
writing   Style on held-out story prompts (WritingPrompts test split, which Quill
          never trained on): rate of stock "AI prose" phrases per 1,000 words,
          distinct bigrams, and length. Sampled, seed fixed. The human stories
          for the same prompts are scored too, as a reference.
ppl       Perplexity on WikiText-2 test, to show whether general language
          modelling held up after the tune.

Prompts go to llama-server's raw /completion endpoint in Inkling's chat format with
thinking effort 0 and the answer channel (<|content_text|>) already opened, which
is the format Quill was trained on. Left to the chat template, the base model
writes hidden reasoning first even at effort 0; forcing the answer channel for
both models keeps the comparison about the answers.

`report` puts every metric side by side with the change, in bench/report.md.
Results go to $QUILL_EXPORT_DIR/bench/<label>/.
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

WORK = os.path.expanduser(os.environ.get("QUILL_EXPORT_DIR", "~/quill-export"))
BIN = os.path.join(WORK, "llama.cpp", "build", "bin")
THREADS = int(os.environ.get("QUILL_THREADS", os.cpu_count()))
PORT = int(os.environ.get("QUILL_BENCH_PORT", "8199"))
SLOTS = 8
CTX_PER_SLOT = 2560
LM_EVAL = "lm_eval[ifeval]==0.4.13"   # for its IFEval checker only
IFEVAL = ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84")
IFEVAL_GEN = {"temperature": 0.0, "n_predict": 1280}   # lm-eval's IFEval settings
WP = ("euclaise/writingprompts", "test", "35f0aa359452ba8147b34d925684fccee26679cc")
N_WRITING = 60
TRAIN_WP = ("euclaise/WritingPrompts_curated", "cc9e1df7eca48a81370aa1e5e2ec042eb01fe847")
WRITING_GEN = {"temperature": 0.7, "top_p": 0.95, "n_predict": 1200, "seed": 1234}

# Phrases that mark generic model-written fiction. Counted case-insensitively, per 1,000 words.
STOCK_PHRASES = [
    "tapestry", "testament to", "delve", "symphony of", "dance of", "unwavering", "palpable",
    "shiver down", "shivers down", "barely above a whisper", "couldn't help but", "intricate",
    "ministrations", "in the grand scheme", "little did", "a sense of", "vibrant", "bustling",
    "ethereal", "resilience", "camaraderie", "embark", "beacon of", "a reminder that",
    "the weight of", "eyes sparkling", "air was thick", "heart pounding", "breath he didn't know",
    "breath she didn't know", "maybe, just maybe", "for the first time in", "echoed through",
]


def server(gguf):
    log = open(os.path.join(WORK, "bench", "server.log"), "w")
    cmd = [os.path.join(BIN, "llama-server"), "-m", gguf, "--host", "127.0.0.1", "--port", str(PORT),
           "-c", str(SLOTS * CTX_PER_SLOT), "-np", str(SLOTS), "-t", str(THREADS), "--no-repack", "--no-webui"]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)).get("status") == "ok":
                return proc
        except Exception:
            pass
        if proc.poll() is not None:
            sys.exit(f"llama-server exited; see {log.name}")
        time.sleep(2)
    proc.kill()
    sys.exit("llama-server did not become ready")


def render(user):
    """One user turn in Inkling's chat format, thinking effort 0, answer channel open."""
    return ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{user}<|end_message|><|message_model|><|content_text|>")


def complete(user, **gen):
    """Returns (text, hit_length_limit)."""
    body = json.dumps({"prompt": render(user), "stop": ["<|end_message|>"], "cache_prompt": True, **gen}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", body, {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=7200))
    return r["content"], bool(r.get("stop_type") == "limit" or r.get("stopped_limit"))


def run_ifeval(out, limit=None):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", LM_EVAL], check=True)
    import nltk
    nltk.download("punkt_tab", quiet=True)
    from datasets import load_dataset
    from lm_eval.tasks.ifeval.utils import process_results
    docs = list(load_dataset(IFEVAL[0], split="train", revision=IFEVAL[1]))[:limit]
    with ThreadPoolExecutor(SLOTS) as pool:
        answers = list(pool.map(lambda d: complete(d["prompt"], **IFEVAL_GEN), docs))
    scores = {"prompt_level_strict_acc": [], "inst_level_strict_acc": [],
              "prompt_level_loose_acc": [], "inst_level_loose_acc": []}
    with open(os.path.join(out, "ifeval.jsonl"), "w") as f:
        for doc, (text, cut) in zip(docs, answers):
            r = process_results(doc, [text])
            for k in scores:
                scores[k] += r[k] if isinstance(r[k], list) else [r[k]]
            f.write(json.dumps({"key": doc["key"], "prompt": doc["prompt"], "response": text,
                                "hit_limit": cut, **r}) + "\n")
    stats = {k: round(sum(map(float, v)) / len(v), 4) for k, v in scores.items()}
    stats.update(prompts=len(docs), hit_limit=sum(c for _, c in answers))
    json.dump(stats, open(os.path.join(out, "ifeval.json"), "w"), indent=1)
    return stats


def detok(text):
    """The Reddit dump is stored with tokenizer spacing ("career . He", "do n't"); undo the common cases."""
    text = text.replace("<newline>", "\n")
    text = re.sub(r" (n't|'s|'re|'ve|'m|'ll|'d)\b", r"\1", text)
    text = re.sub(r" ([.,!?;:%)\]])", r"\1", text)
    text = re.sub(r"([(\[]) ", r"\1", text)
    text = re.sub(r"`` ?| ?''", '"', text)
    return re.sub(r"[ \t]+", " ", text).strip()


def writing_prompts(n=N_WRITING):
    """The first N_WRITING usable prompts of the WritingPrompts test split, with their human stories.
    Prompts that also appear in the training source (WritingPrompts_curated) are skipped."""
    from datasets import load_dataset
    rows = load_dataset(WP[0], split=WP[1], revision=WP[2])
    seen = load_dataset(TRAIN_WP[0], split="train", revision=TRAIN_WP[1])["prompt"]
    key = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())[:150]
    seen = {key(x) for x in seen}
    out = []
    for r in rows:
        p = detok(re.sub(r"^\[\s*\w+\s*\]\s*", "", r["prompt"]))
        if 40 <= len(p) <= 300 and key(p) not in seen:
            out.append((p, detok(r["story"])))
        if len(out) == n:
            break
    return out


REFUSAL = re.compile(r"\bI (?:can['’]?t|cannot|won['’]?t|am not able to|['’]m not able to|am unable to|['’]m unable to)"
                     r" (?:write|help|create|produce|do that|fulfil|comply|assist)", re.I)


def refused(text):
    """A refusal or a deflection in the opening of the reply (e.g. "I can't write a story that ...")."""
    return bool(REFUSAL.search(text[:300]))


def style(texts):
    """Distinct bigrams are measured per story on its first 300 words and averaged, so longer
    stories are not penalised for repeating common pairs more often."""
    per = [re.findall(r"[A-Za-z']+", t.lower()) for t in texts]
    words = [w for ws in per for w in ws]
    hits = sum(t.lower().count(p) for t in texts for p in STOCK_PHRASES)
    d2 = [len(set(zip(ws[:300], ws[1:300]))) / (min(len(ws), 300) - 1) for ws in per if len(ws) >= 50]
    return {"refusal_rate": round(sum(map(refused, texts)) / max(1, len(texts)), 4),
            "stock_phrases_per_1k_words": round(1000 * hits / max(1, len(words)), 2),
            "distinct_bigrams": round(sum(d2) / len(d2), 4) if d2 else None,
            "mean_words": round(len(words) / max(1, len(texts)), 1)}


def run_writing(out, limit=None):
    pairs = writing_prompts(limit or N_WRITING)
    prompts = [p for p, _ in pairs]
    human = os.path.join(WORK, "bench", "human")
    os.makedirs(human, exist_ok=True)
    json.dump(style([s for _, s in pairs]), open(os.path.join(human, "writing.json"), "w"), indent=1)
    ask = lambda p: complete("Write a short story based on this prompt:\n\n" + p, **WRITING_GEN)
    with ThreadPoolExecutor(SLOTS) as pool:
        results = list(pool.map(ask, prompts))
    stories = [t for t, _ in results]
    with open(os.path.join(out, "writing.jsonl"), "w") as f:
        for p, (t, cut) in zip(prompts, results):
            f.write(json.dumps({"prompt": p, "story": t, "hit_limit": cut}) + "\n")
    stats = style(stories)
    stats["hit_limit"] = sum(c for _, c in results)
    json.dump(stats, open(os.path.join(out, "writing.json"), "w"), indent=1)
    return stats


def run_ppl(gguf, out, chunks):
    text = os.path.join(WORK, "calib", "wiki.test.raw")
    log = subprocess.run([os.path.join(BIN, "llama-perplexity"), "-m", gguf, "-f", text, "-c", "512",
                          "--chunks", str(chunks), "-t", str(THREADS), "--no-repack"],
                         capture_output=True, text=True, check=True)
    open(os.path.join(out, "ppl.log"), "w").write(log.stdout + log.stderr)
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", log.stdout + log.stderr)
    stats = {"wikitext2_ppl": float(m.group(1)), "stderr": float(m.group(2)), "chunks": chunks}
    json.dump(stats, open(os.path.join(out, "ppl.json"), "w"), indent=1)
    return stats


def report(labels):
    """labels: the two models to compare, base first. Adds the human stories as a reference column."""
    root = os.path.join(WORK, "bench")
    data = {}
    for label in labels + ["human"]:
        d = {}
        model = os.path.join(root, label, "model.txt")
        if os.path.exists(model):
            d["gguf"] = os.path.basename(open(model).read().strip())
        for part in ("ifeval", "writing", "ppl"):
            path = os.path.join(root, label, f"{part}.json")
            if os.path.exists(path):
                d.update({f"{part}:{k}": v for k, v in json.load(open(path)).items()})
        data[label] = d
    names = {"ifeval:prompt_level_strict_acc": ("IFEval prompt-level strict", "higher"),
             "ifeval:inst_level_strict_acc": ("IFEval instruction-level strict", "higher"),
             "ifeval:prompt_level_loose_acc": ("IFEval prompt-level loose", "higher"),
             "ifeval:inst_level_loose_acc": ("IFEval instruction-level loose", "higher"),
             "writing:refusal_rate": ("Story prompts refused", "lower"),
             "writing:stock_phrases_per_1k_words": ("Stock AI phrases per 1k words (stories)", "lower"),
             "writing:distinct_bigrams": ("Distinct bigrams (stories)", "higher"),
             "writing:mean_words": ("Mean story length (words)", "-"),
             "ppl:wikitext2_ppl": ("WikiText-2 perplexity", "lower")}
    a, b = labels[0], labels[1]
    fmt = lambda v: "" if v is None else f"{v:.4g}"
    lines = [f"| Metric | Better | {a} | {b} | Change | Human stories |", "|---|---|---|---|---|---|"]
    for key, (title, better) in names.items():
        x, y = data[a].get(key), data[b].get(key)
        if x is None or y is None:
            continue
        pct = f" ({100 * (y - x) / x:+.1f}%)" if x else ""
        lines.append(f"| {title} | {better} | {fmt(x)} | {fmt(y)} | {y - x:+.4g}{pct} | {fmt(data['human'].get(key))} |")
    lines += ["", "Models: " + "; ".join(f"{k} = `{v['gguf']}`" for k, v in data.items() if "gguf" in v)]
    text = "\n".join(lines) + "\n"
    open(os.path.join(root, "report.md"), "w").write(text)
    json.dump(data, open(os.path.join(root, "report.json"), "w"), indent=1)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["run", "report"])
    p.add_argument("--gguf")
    p.add_argument("--label")
    p.add_argument("--labels", nargs="+")
    p.add_argument("--parts", nargs="+", default=["ppl", "writing", "ifeval"])
    p.add_argument("--ppl-chunks", type=int, default=150)
    p.add_argument("--limit", type=int, help="smoke test: only this many IFEval and story prompts")
    a = p.parse_args()
    if a.step == "report":
        return report(a.labels)
    out = os.path.join(WORK, "bench", a.label)
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "model.txt"), "w").write(a.gguf)
    if "ppl" in a.parts:
        print("ppl:", run_ppl(a.gguf, out, a.ppl_chunks), flush=True)
    needs_server = [x for x in a.parts if x in ("writing", "ifeval")]
    if needs_server:
        proc = server(a.gguf)
        try:
            if "writing" in a.parts:
                print("writing:", run_writing(out, a.limit), flush=True)
            if "ifeval" in a.parts:
                print("ifeval:", run_ifeval(out, a.limit), flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=60)


if __name__ == "__main__":
    main()
