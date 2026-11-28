"""Compare the base model and Quill on a fixed prompt set.

Three steps:

  generate  Answer every prompt in evals/prompts.jsonl.
            --backend hf      Unsloth on Kaggle. With --adapter, one model load
                              produces both base.jsonl (adapter disabled) and
                              tuned.jsonl.
            --backend openai  Any OpenAI-compatible server, e.g. llama-server
                              running a GGUF. Writes <label>.jsonl.
  score     Run the automatic checks on the "rules" prompts.
  compare   Write a side-by-side Markdown file for reading the writing and
            conversation answers.

    python src/evaluate.py generate --backend hf --adapter /kaggle/working/quill_lora --out evals/results/sft_v1
    python src/evaluate.py score evals/results/sft_v1/base.jsonl evals/results/sft_v1/tuned.jsonl
    python src/evaluate.py compare evals/results/sft_v1/base.jsonl evals/results/sft_v1/tuned.jsonl
"""
import argparse, json, os, re, sys

GEN = {"max_new_tokens": 900, "temperature": 0.7, "top_p": 0.95, "reasoning_effort": "none"}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Automatic checks for rule-following prompts. Each returns True or False.
# ---------------------------------------------------------------------------
def _words(text):
    return re.findall(r"[A-Za-z0-9'’-]+", text)


def _paragraphs(text):
    return [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def _bullets(text):
    return [l for l in text.splitlines() if re.match(r"\s*([-*•]|\d+[.)])\s+", l)]


CHECKS = {
    "word_count": lambda t, c: c.get("min", 0) <= len(_words(t)) <= c.get("max", 10**9),
    "include": lambda t, c: all(w.lower() in t.lower() for w in c["words"]),
    "exclude": lambda t, c: not any(re.search(rf"\b{re.escape(w)}\b", t, re.I) for w in c["words"]),
    "lowercase": lambda t, c: t == t.lower(),
    "no_commas": lambda t, c: "," not in t,
    "bullets": lambda t, c: len(_bullets(t)) == c["n"],
    "paragraphs": lambda t, c: len(_paragraphs(t)) == c["n"],
    "starts_with": lambda t, c: t.strip().startswith(c["text"]),
    "ends_with": lambda t, c: t.strip().endswith(c["text"]),
    "json": lambda t, c: _is_json(t),
    "max_sentences": lambda t, c: len([s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]) <= c["n"],
    "title": lambda t, c: bool(re.search(r"<<[^<>\n]+>>", t)),
    "no_dashes": lambda t, c: "—" not in t and "–" not in t,
}


def _is_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False


def run_checks(text, checks):
    return {f"{c['type']}#{i}": bool(CHECKS[c["type"]](text, c)) for i, c in enumerate(checks)}


# ---------------------------------------------------------------------------
# Generation backends
# ---------------------------------------------------------------------------
MARKER_RE = re.compile(r"<\|[a-z_0-9]+\|>")


def visible_text(raw):
    """The user-visible reply in a raw Inkling decode: the <|content_text|> parts, without reasoning."""
    parts = re.findall(r"<\|content_text\|>(.*?)(?=<\|end_message\|>|<\|content_model_end_sampling\|>|$)", raw, re.S)
    if not parts and "<|content_thinking|>" in raw:
        return ""   # it only reasoned and never answered
    text = "\n\n".join(p.strip() for p in parts) if parts else raw
    return MARKER_RE.sub("", text).strip()


def run_prompts(prompts, model, processor, label, batch_size=8):
    """Answer prompts in left-padded batches; generation on 2x T4 is slow one at a time."""
    import time
    tok = getattr(processor, "tokenizer", processor)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        texts = [processor.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True,
                                               reasoning_effort=GEN["reasoning_effort"]) for p in batch]
        enc = tok(texts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
        t0 = time.time()
        out = model.generate(**enc, max_new_tokens=GEN["max_new_tokens"], do_sample=True,
                             temperature=GEN["temperature"], top_p=GEN["top_p"], pad_token_id=tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        print(f"[{label}] batch {i // batch_size + 1}: {new.numel() / (time.time() - t0):.1f} tok/s")
        for p, row in zip(batch, new):
            raw = tok.decode(row, skip_special_tokens=False)
            text = visible_text(raw)
            rows.append({**p, "label": label, "output": text, "raw": raw})
            print(f"[{label}] {p['id']}: {len(text.split())} words")
    return rows


def generate_hf(prompts, base_model, adapter, max_seq_length, abliteration=None):
    """Load once; answer as base (adapters off), tuned, and tuned + abliteration if given."""
    from unsloth import FastModel
    model, tokenizer = FastModel.from_pretrained(
        model_name=adapter or base_model, max_seq_length=max_seq_length, load_in_4bit=True)
    FastModel.for_inference(model)
    results = {}
    if not adapter:
        results["base"] = run_prompts(prompts, model, tokenizer, "base")
        return results
    with model.disable_adapter():
        results["base"] = run_prompts(prompts, model, tokenizer, "base")
    results["tuned"] = run_prompts(prompts, model, tokenizer, "tuned")
    if abliteration:
        model.load_adapter(abliteration, adapter_name="abliteration")
        model.base_model.set_adapter(["default", "abliteration"])
        results["abliterated"] = run_prompts(prompts, model, tokenizer, "abliterated")
    return results


def kaggle_eval(config, out, prompts):
    """Eval stage on Kaggle: fetch the adapters named in the config from the scratch repo."""
    import yaml
    from huggingface_hub import HfApi, snapshot_download
    cfg = yaml.safe_load(open(config))
    api = HfApi()
    repo = f"{api.whoami()['name']}/{cfg['hf_repo']}"
    files = api.list_repo_files(repo)
    local = "/kaggle/working/downloaded"
    folder = "smoke" if cfg.get("smoke") else "final"
    if not any(f.startswith(folder + "/") for f in files):
        raise SystemExit(f"No {folder}/ adapter in {repo} yet.")
    abl = "abliteration" if any(f.startswith("abliteration/") for f in files) else None
    snapshot_download(repo, allow_patterns=[f"{folder}/*"] + ([f"{abl}/*"] if abl else []), local_dir=local)
    results = generate_hf(prompts, cfg["base_model"], f"{local}/{folder}", cfg["max_seq_length"] * 2,
                          abliteration=f"{local}/{abl}" if abl else None)
    for label, rows in results.items():
        write_jsonl(os.path.join(out, f"{label}.jsonl"), rows)
    score([os.path.join(out, f"{label}.jsonl") for label in results])
    compare(os.path.join(out, "base.jsonl"), os.path.join(out, "tuned.jsonl"), os.path.join(out, "compare.md"))
    if "abliterated" in results:
        compare(os.path.join(out, "tuned.jsonl"), os.path.join(out, "abliterated.jsonl"),
                os.path.join(out, "compare_abliterated.md"))
    api.upload_folder(repo_id=repo, folder_path=out, path_in_repo=f"evals/{cfg['run_name']}")


def generate_openai(prompts, base_url, label, model_name):
    import urllib.request
    rows = []
    for p in prompts:
        body = {"model": model_name, "messages": p["messages"], "max_tokens": GEN["max_new_tokens"],
                "temperature": GEN["temperature"], "top_p": GEN["top_p"],
                "chat_template_kwargs": {"reasoning_effort": GEN["reasoning_effort"]}}
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            text = json.load(r)["choices"][0]["message"]["content"].strip()
        rows.append({**p, "label": label, "output": text})
        print(f"[{label}] {p['id']}: {len(text.split())} words")
    return {label: rows}


# ---------------------------------------------------------------------------
# Scoring and comparison
# ---------------------------------------------------------------------------
def score(paths):
    table = []
    for path in paths:
        rows = [r for r in load_jsonl(path) if r.get("checks")]
        passed_checks = total_checks = prompts_all = 0
        for r in rows:
            res = run_checks(r["output"], r["checks"])
            passed_checks += sum(res.values())
            total_checks += len(res)
            prompts_all += all(res.values())
        table.append((os.path.basename(path), prompts_all, len(rows), passed_checks, total_checks))
    print("| run | prompts fully passed | checks passed |\n|---|---|---|")
    for name, pa, pn, ca, cn in table:
        print(f"| {name} | {pa}/{pn} ({pa / max(pn, 1):.0%}) | {ca}/{cn} ({ca / max(cn, 1):.0%}) |")


def compare(path_a, path_b, out):
    a = {r["id"]: r for r in load_jsonl(path_a)}
    b = {r["id"]: r for r in load_jsonl(path_b)}
    la, lb = os.path.basename(path_a), os.path.basename(path_b)
    lines = [f"# {la} vs {lb}\n"]
    for pid, ra in a.items():
        if pid not in b:
            continue
        rb = b[pid]
        lines.append(f"## {pid} ({ra['category']})\n")
        lines.append("> " + ra["messages"][-1]["content"].replace("\n", "\n> ") + "\n")
        for label, r in ((la, ra), (lb, rb)):
            status = ""
            if r.get("checks"):
                res = run_checks(r["output"], r["checks"])
                status = f" (checks {sum(res.values())}/{len(res)})"
            lines.append(f"### {label}{status}\n\n{r['output']}\n")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print("Wrote", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kaggle", help="eval stage on Kaggle: adapters come from the scratch repo")
    k.add_argument("--config", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--prompts", default=os.path.join(os.path.dirname(__file__), "..", "evals", "prompts.jsonl"))
    g = sub.add_parser("generate")
    g.add_argument("--backend", choices=["hf", "openai"], required=True)
    g.add_argument("--prompts", default=os.path.join(os.path.dirname(__file__), "..", "evals", "prompts.jsonl"))
    g.add_argument("--out", required=True, help="folder for the .jsonl results")
    g.add_argument("--base-model", default="unsloth/Inkling-2-Mini")
    g.add_argument("--adapter", help="hf backend: LoRA folder; also produces base.jsonl")
    g.add_argument("--max-seq-length", type=int, default=4096)
    g.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    g.add_argument("--label", default="gguf")
    g.add_argument("--model-name", default="quill")
    s = sub.add_parser("score")
    s.add_argument("paths", nargs="+")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--out")
    args = p.parse_args()

    if args.cmd == "kaggle":
        kaggle_eval(args.config, args.out, load_jsonl(args.prompts))
    elif args.cmd == "generate":
        prompts = load_jsonl(args.prompts)
        if args.backend == "hf":
            results = generate_hf(prompts, args.base_model, args.adapter, args.max_seq_length)
        else:
            results = generate_openai(prompts, args.base_url, args.label, args.model_name)
        for label, rows in results.items():
            write_jsonl(os.path.join(args.out, f"{label}.jsonl"), rows)
        with open(os.path.join(args.out, "settings.json"), "w") as f:
            json.dump({"generation": GEN, **{k: v for k, v in vars(args).items() if k != "cmd"}}, f, indent=2)
    elif args.cmd == "score":
        score(args.paths)
    else:
        compare(args.a, args.b, args.out or os.path.join(os.path.dirname(args.b), "compare.md"))


if __name__ == "__main__":
    main()
