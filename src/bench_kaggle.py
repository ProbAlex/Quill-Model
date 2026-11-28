"""Standard benchmarks for the base model and Quill, run from their GGUFs on Kaggle's 2x T4.

    python src/bench_kaggle.py --label base  --gguf bench-gguf/Inkling-2-Mini-Q4_K_M.gguf
    python src/bench_kaggle.py --label quill --gguf bench-gguf/Quill-v2-cmp-Q4_K_M.gguf
    python src/bench_kaggle.py --label base  --gguf ... --suites gsm8k --limit 40   # speed test
    python src/bench_kaggle.py --label base  --gguf ... --mmlupro-per-subject 50     # smaller MMLU-Pro sample

The MMLU-Pro sample is nested: the 50 questions per subject are the first 50 of the 100,
so a later run with a larger --mmlupro-per-subject answers only the new questions, and the
smaller run's files are kept beside the larger one as mmlupro-<n>.json(l).

Both models are served by the same llama.cpp build (CUDA, pinned commit) at the same
quant, with the same settings and seeds. The chat template is Inkling's format with
thinking effort 0 and the answer channel (<|content_text|>) already open, which is the
format Quill was trained on. With the stock template the base model writes hidden
reasoning first even at effort 0; opening the answer channel for both keeps the
comparison about the answers.

Suites, each with its own published scoring:

  ifeval      IFEval, 541 prompts. Google's checker (as shipped in lm-eval 0.4.13).
  ifbench     IFBench, 300 prompts with constraint types unseen in training. AllenAI's run_eval.
  humaneval   HumanEval+ (EvalPlus 0.3.1 prompt, sanitizer and tests), greedy.
  mbpp        MBPP+ (same).
  gsm8k       GSM8K test, 1,319 problems, answer checked with Math-Verify.
  math500     MATH-500, answer checked with Math-Verify.
  mmlupro     MMLU-Pro, 100 questions per subject (1,400), CoT, official answer extraction.
  gpqa        GPQA Diamond, 198 questions, choices shuffled with a fixed seed.
  mtbench     MT-Bench, 80 two-turn questions; answers only, judged afterwards.
  eqbench     EQ-Bench Creative Writing v3, 32 prompts x 3 seeds; pieces only, judged afterwards.

The suites run in the order of SUITES: the four that test what Quill was trained for come
first, so they finish even if a session or the weekly quota runs out.

The server starts with the first slot count in --slots that fits in memory (default 24,
then 16, then 12) and an 8-bit KV cache. The count and the full command line go into
meta.json, and a resumed session reuses them, so one model's answers never mix settings.
Pass the base model's --slots to the Quill run.

Every prompt, response, finish reason, token count and score is written to
/kaggle/working/bench/<label>/<suite>.jsonl with a summary in <suite>.json, and the
folder is uploaded to the private scratch repo after each suite, so a crashed session
resumes where it stopped.
"""
import argparse, glob, json, os, random, re, shutil, subprocess, sys, tarfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export import LLAMA_CPP_REPO, LLAMA_CPP_SHA  # noqa: E402

SCRATCH = os.environ.get("QUILL_SCRATCH_REPO", "leafyalex/quill-v2-scratch")
OUT = os.environ.get("QUILL_BENCH_OUT", "/kaggle/working/bench")
TMP = os.environ.get("QUILL_BENCH_TMP", "/tmp/quill-bench")
PORT = 8199
SLOTS = 12          # set by start_server() to the slot count that fit
SLOT_LADDER = [24, 16, 12]
KV_TYPE = "q8_0"
CTX_PER_SLOT = 5120
MMLUPRO_FULL = 100  # questions per subject in the full sample
BIN_ARCHIVE = f"bench-bin/llama-server-cuda75-{LLAMA_CPP_SHA[:8]}.tar.gz"

PINS = {
    "lm_eval": "lm_eval[ifeval]==0.4.13",
    "evalplus": "evalplus==0.3.1",
    "math_verify": "math-verify[antlr4_13_2]==0.9.0",
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84"),
    "ifbench": ("https://github.com/allenai/IFBench", "488918665d53f867fa908a293769ec6e71e74aec"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
    "mmlupro": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be"),
    "gpqa": ("Idavidrein/gpqa", "83022cefff930aea54f654c0b282e74b9eeda5c6"),
    "mtbench": "https://raw.githubusercontent.com/lm-sys/FastChat/587d5cfa1609a43d192cedb8441cac3c17db105d/"
               "fastchat/llm_judge/data/mt_bench/question.jsonl",
    "eqbench": "https://raw.githubusercontent.com/EQ-bench/creative-writing-bench/c7c3ceef54c40a8ae02dc1c2e1a5e40970fe5c0b/"
               "data/creative_writing_prompts_v3.json",
}
SUITES = ["ifeval", "ifbench", "mtbench", "eqbench", "humaneval", "mbpp", "gsm8k", "math500", "gpqa", "mmlupro"]

CHAT_TEMPLATE = """\
{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>"} -%}
{%- set ns = namespace(effort=false) -%}
{%- for message in messages -%}
{%- if not ns.effort and message.role != "system" -%}
{{- "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>" -}}
{%- set ns.effort = true -%}
{%- endif -%}
{{- role_token[message.role] ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- "<|message_model|><|content_text|>" -}}{%- endif -%}
"""


def sh(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


def pip(*pkgs):
    sh([sys.executable, "-m", "pip", "install", "-q", *pkgs])


# ---------------------------------------------------------------------------
# llama.cpp and the server
# ---------------------------------------------------------------------------
def cuda_cmake_flags():
    """Kaggle's image has no libcuda stub where CMake's FindCUDAToolkit looks, so ggml's CUDA::cuda_driver
    target goes missing. Point CMake at the real driver library, or build without VMM (a slower memory pool
    that needs no libcuda at link time)."""
    flags = []
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if os.path.exists(nvcc):
        flags.append(f"-DCMAKE_CUDA_COMPILER={nvcc}")
    patterns = ["/usr/local/cuda/lib64/stubs/libcuda.so", "/usr/local/cuda/targets/*/lib/stubs/libcuda.so",
                "/usr/lib/x86_64-linux-gnu/libcuda.so*", "/usr/local/nvidia/lib64/libcuda.so*",
                "/usr/lib64/libcuda.so*"]
    found = [p for pat in patterns for p in sorted(glob.glob(pat))]
    if found:
        flags.append(f"-DCUDA_cuda_driver_LIBRARY={found[0]}")
    else:
        flags.append("-DGGML_CUDA_NO_VMM=ON")
    return flags  # the caller retries with GGML_CUDA_NO_VMM if this set fails


def llama_server():
    """CUDA llama-server for the T4 (sm_75). Built once, then cached in the scratch repo."""
    from huggingface_hub import HfApi, hf_hub_download
    if os.environ.get("QUILL_LLAMA_SERVER"):   # an existing build, e.g. for a CPU dry run
        return os.environ["QUILL_LLAMA_SERVER"]
    binary = os.path.join(TMP, "bin", "llama-server")
    if os.path.exists(binary):
        return binary
    os.makedirs(TMP, exist_ok=True)
    try:
        path = hf_hub_download(SCRATCH, BIN_ARCHIVE, local_dir=TMP)
        tarfile.open(path).extractall(TMP)
        print("llama-server: cached build", BIN_ARCHIVE)
        return binary
    except Exception as e:
        print("No cached build, compiling:", type(e).__name__)
    src = os.path.join(TMP, "llama.cpp")
    sh(f"git clone -q {LLAMA_CPP_REPO} {src} && git -C {src} checkout -q {LLAMA_CPP_SHA}")
    log = os.path.join(TMP, "llama-build.log")
    attempts = [cuda_cmake_flags(), ["-DGGML_CUDA_NO_VMM=ON"]]
    for i, flags in enumerate(attempts):
        print("CUDA flags:", " ".join(flags) or "(none)")
        sh(f"rm -rf {src}/build")
        r = subprocess.run(f"cd {src} && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 "
                           f"-DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release {' '.join(flags)} "
                           f"> {log} 2>&1 && cmake --build build -j {os.cpu_count()} --target llama-server "
                           f">> {log} 2>&1", shell=True)
        sh(f"tail -25 {log}")
        if r.returncode == 0:
            break
        if i == len(attempts) - 1:
            raise RuntimeError("llama-server build failed; see the log above")
    os.makedirs(os.path.dirname(binary), exist_ok=True)
    shutil.copy(os.path.join(src, "build", "bin", "llama-server"), binary)
    archive = os.path.join(TMP, os.path.basename(BIN_ARCHIVE))
    with tarfile.open(archive, "w:gz") as t:
        t.add(binary, arcname="bin/llama-server")
    HfApi().upload_file(path_or_fileobj=archive, path_in_repo=BIN_ARCHIVE, repo_id=SCRATCH,
                        commit_message="Cache the CUDA llama-server build for the benchmarks")
    return binary


def gpu_split():
    """Tensor split for two GPUs. llama.cpp splits Inkling 2 Mini's 48 layer slots (24 physical layers, then
    24 cache slots for the second and third loop passes) by slot, so the default puts every weight on GPU 0.
    55:145 puts slots 0-13 (physical layers 0-13, ~9.3 GB at Q4_K_M plus ~1.4 GB of cache) on GPU 0 and the
    other layers, the output layer and the loop-pass cache (~10.2 GB in all) on GPU 1. Measured cache for
    12 slots of 5,120 tokens: 1.9 GB for the 8 full-attention slots, 2.9 GB for the 40 sliding-window ones."""
    try:
        n = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines())
    except OSError:
        n = 0
    return ["-ts", "55,145"] if n == 2 else []


class Server:
    """llama-server with `slots` parallel slots. The raw log, at debug level so it shows the buffer sizes and
    graph splits, stays in TMP; keep_log() copies its start and end next to the results."""
    def __init__(self, binary, gguf, slots, kv_type, log):
        template = os.path.join(TMP, "inkling-answer.jinja")
        with open(template, "w") as f:
            f.write(CHAT_TEMPLATE)
        self.cmd = [binary, "-m", gguf, "--host", "127.0.0.1", "--port", str(PORT), "-ngl", "999", "-sm", "layer",
                    "-c", str(slots * CTX_PER_SLOT), "-np", str(slots), "-fa", "on", "-ctk", kv_type, "-ctv", kv_type,
                    "--jinja", "--chat-template-file", template, "--no-webui", "-t", str(os.cpu_count()), "-lv", "4",
                    *gpu_split(), *os.environ.get("QUILL_SERVER_ARGS", "").split()]
        print("+", " ".join(self.cmd), flush=True)
        self.raw_log, self.log, self.ready = os.path.join(TMP, f"llama-server-{slots}.log"), log, False
        self.proc = subprocess.Popen(self.cmd, stdout=open(self.raw_log, "w"), stderr=subprocess.STDOUT)
        for _ in range(900):
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5))["status"] == "ok":
                    print("llama-server ready", flush=True)
                    if shutil.which("nvidia-smi"):
                        subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv"])
                    self.ready = True
                    return
            except Exception:
                pass
            if self.proc.poll() is not None:
                print(open(self.raw_log, errors="replace").read()[-3000:])
                return
            time.sleep(2)
        self.stop()

    def keep_log(self, head=400, tail=300):
        lines = open(self.raw_log, errors="replace").readlines()
        keep = lines if len(lines) <= head + tail else \
            lines[:head] + [f"... {len(lines) - head - tail} lines left out ...\n"] + lines[-tail:]
        with open(self.log, "w") as f:
            f.writelines(keep)

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=60)


def start_server(binary, gguf, ladder, kv_type, log):
    """Start with the first slot count in `ladder` that fits in GPU memory."""
    global SLOTS
    for slots in ladder:
        server = Server(binary, gguf, slots, kv_type, log)
        server.keep_log()
        if server.ready:
            SLOTS = slots
            return server
        print(f"llama-server did not start with {slots} slots", flush=True)
    sys.exit("llama-server did not start with any slot count in " + str(ladder))


def chat(messages, max_tokens, temperature=0.0, **extra):
    """One chat completion. Returns text, finish reason and completion tokens."""
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "seed": 1234, **extra}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=3600))
            c = r["choices"][0]
            return {"response": c["message"]["content"] or "", "finish_reason": c["finish_reason"],
                    "completion_tokens": r["usage"]["completion_tokens"]}
        except Exception as e:
            if attempt == 2:
                raise
            print("retrying after", type(e).__name__, flush=True)
            time.sleep(10)


def generate(items, make_messages, max_tokens, **gen):
    """Answer every item in parallel; each item gets the chat() fields merged in."""
    def one(item):
        return {**item, **chat(make_messages(item), max_tokens, **gen)}
    start, done = time.time(), []
    with ThreadPoolExecutor(SLOTS) as pool:
        for i, row in enumerate(pool.map(one, items)):
            done.append(row)
            if (i + 1) % 50 == 0:
                toks = sum(r["completion_tokens"] for r in done)
                print(f"  {i + 1}/{len(items)}  {toks / (time.time() - start):.0f} tok/s", flush=True)
    return done


def user(text):
    return [{"role": "user", "content": text}]


# ---------------------------------------------------------------------------
# Answer extraction (pure functions, unit-tested)
# ---------------------------------------------------------------------------
def extract_choice(text, letters="ABCDEFGHIJ"):
    """MMLU-Pro's official extraction: 'answer is (X)', then 'Answer: X', then the last bare letter."""
    for pattern in (rf"answer is \(?([{letters}])\)?", rf"[aA]nswer:\s*\(?\$?([{letters}])\b"):
        found = re.findall(pattern, text)
        if found:
            return found[-1]
    found = re.findall(rf"\b([{letters}])\b", text)
    return found[-1] if found else None


def boxed_prompt(problem):
    return problem + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def math_correct(gold, response):
    from math_verify import parse, verify
    return bool(verify(parse("$" + gold + "$"), parse(response)))


# ---------------------------------------------------------------------------
# Suites. Each returns (rows, summary).
# ---------------------------------------------------------------------------
def suite_ifeval(limit):
    pip(PINS["lm_eval"])
    import nltk
    nltk.download("punkt_tab", quiet=True)
    from datasets import load_dataset
    from lm_eval.tasks.ifeval.utils import process_results
    docs = list(load_dataset(PINS["ifeval"][0], split="train", revision=PINS["ifeval"][1]))[:limit]
    rows = generate(docs, lambda d: user(d["prompt"]), 1280)
    keys = ["prompt_level_strict_acc", "inst_level_strict_acc", "prompt_level_loose_acc", "inst_level_loose_acc"]
    scores = {k: [] for k in keys}
    for row in rows:
        # lm_eval's checkers fall back to random choices for some kwargs (letter_frequency picks a random letter
        # when the target is "!", as in item 1129), unseeded. Seed per item so scoring is repeatable and the
        # same for every model.
        random.seed(f"ifeval-{row['key']}")
        r = process_results(row, [row["response"]])
        row.update(r)
        for k in keys:
            scores[k] += r[k] if isinstance(r[k], list) else [r[k]]
    return rows, {k: sum(map(float, v)) / len(v) for k, v in scores.items()}


def suite_ifbench(limit):
    repo = os.path.join(TMP, "IFBench")
    if not os.path.exists(repo):
        sh(f"git clone -q {PINS['ifbench'][0]} {repo} && git -C {repo} checkout -q {PINS['ifbench'][1]}")
        pip("-e", repo)
    import nltk
    for pkg in ("punkt", "punkt_tab"):
        nltk.download(pkg, quiet=True)
    data = os.path.join(repo, "data", "IFBench_test.jsonl")
    docs = [json.loads(l) for l in open(data)][:limit]
    rows = generate(docs, lambda d: user(d["prompt"]), 2048)
    work = os.path.join(TMP, "ifbench-eval")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    inp = os.path.join(work, "input.jsonl")
    with open(inp, "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    resp = os.path.join(work, "responses.jsonl")
    with open(resp, "w") as f:
        for r in rows:
            f.write(json.dumps({"prompt": r["prompt"], "response": r["response"]}) + "\n")
    sh([sys.executable, "-m", "run_eval", f"--input_data={inp}", f"--input_response_data={resp}",
        f"--output_dir={work}"], cwd=repo)
    summary = {}
    for kind in ("strict", "loose"):
        path = glob.glob(os.path.join(work, f"*eval_results_{kind}.jsonl"))[0]
        results = {json.loads(l)["prompt"]: json.loads(l) for l in open(path)}
        follow = [results[r["prompt"]]["follow_all_instructions"] for r in rows]
        inst = [x for r in rows for x in results[r["prompt"]]["follow_instruction_list"]]
        for r in rows:
            r[f"{kind}_follow_all"] = results[r["prompt"]]["follow_all_instructions"]
            r[f"{kind}_follow_list"] = results[r["prompt"]]["follow_instruction_list"]
        summary[f"prompt_level_{kind}_acc"] = sum(follow) / len(follow)
        summary[f"inst_level_{kind}_acc"] = sum(inst) / len(inst)
    return rows, summary


EVALPLUS_SYSTEM = "You are a helpful assistant good at coding."
EVALPLUS_PREFIX = ("Please provide a self-contained Python script that solves the following problem "
                   "in a markdown code block:")


def suite_evalplus(dataset, limit):
    """EvalPlus's own OpenAI-backend prompt, sanitizer and test runner, with parallel generation."""
    pip(PINS["evalplus"])
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    from evalplus.sanitize import sanitize
    problems = (get_human_eval_plus() if dataset == "humaneval" else get_mbpp_plus())
    tasks = [{"task_id": k, "prompt": v["prompt"], "entry_point": v["entry_point"]} for k, v in problems.items()]
    tasks = tasks[:limit]
    rows = generate(tasks, lambda t: [{"role": "system", "content": EVALPLUS_SYSTEM},
                                      {"role": "user", "content": f"{EVALPLUS_PREFIX}\n```python\n{t['prompt'].strip()}\n```"}],
                    768, top_p=0.95)
    work = os.path.join(TMP, f"evalplus-{dataset}")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    samples = os.path.join(work, "samples.jsonl")
    with open(samples, "w") as f:
        for r in rows:
            r["solution"] = sanitize(r["response"], entrypoint=r["entry_point"])
            f.write(json.dumps({"task_id": r["task_id"], "solution": r["solution"]}) + "\n")
        if limit:   # EvalPlus insists on every problem; unanswered ones get an empty solution
            done = {r["task_id"] for r in rows}
            for k in problems:
                if k not in done:
                    f.write(json.dumps({"task_id": k, "solution": ""}) + "\n")
    out = sh([sys.executable, "-m", "evalplus.evaluate", "--dataset", dataset, "--samples", samples],
             capture_output=True, text=True).stdout
    print(out[-800:])
    results = json.load(open(samples.replace(".jsonl", "_eval_results.json")))["eval"]
    for r in rows:
        res = results[r["task_id"]][0]
        r["base_status"], r["plus_status"] = res["base_status"], res["plus_status"]
    n = len(rows)
    return rows, {"pass@1_base": sum(r["base_status"] == "pass" for r in rows) / n,
                  "pass@1_plus": sum(r["base_status"] == r["plus_status"] == "pass" for r in rows) / n}


def suite_gsm8k(limit):
    pip(PINS["math_verify"])
    from datasets import load_dataset
    docs = list(load_dataset(PINS["gsm8k"][0], "main", split="test", revision=PINS["gsm8k"][1]))[:limit]
    for d in docs:
        d["gold"] = d["answer"].split("####")[-1].strip().replace(",", "")
    rows = generate(docs, lambda d: user(boxed_prompt(d["question"])), 2048)
    for r in rows:
        r["correct"] = math_correct(r["gold"], r["response"])
    return rows, {"accuracy": sum(r["correct"] for r in rows) / len(rows)}


def suite_math500(limit):
    pip(PINS["math_verify"])
    from datasets import load_dataset
    docs = list(load_dataset(PINS["math500"][0], split="test", revision=PINS["math500"][1]))[:limit]
    rows = generate(docs, lambda d: user(boxed_prompt(d["problem"])), 3072)
    for r in rows:
        r["correct"] = math_correct(r["answer"], r["response"])
    return rows, {"accuracy": sum(r["correct"] for r in rows) / len(rows)}


def mmlupro_prompt(d):
    """MMLU-Pro's zero-shot chain-of-thought wording."""
    letters = "ABCDEFGHIJ"
    options = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(d["options"]))
    return (f"The following are multiple choice questions (with answers) about {d['category']}. Think step by "
            f"step and then finish your answer with \"the answer is (X)\" where X is the correct letter choice.\n\n"
            f"Question: {d['question']}\nOptions:\n{options}\nAnswer: Let's think step by step.")


def nested_sample(items, k, seed):
    """The first k of a seeded shuffle, so a smaller sample is always the start of a larger one.
    (random.sample switches method with k, so its 50 are not the first 50 of its 100.)"""
    order = list(items)
    random.Random(seed).shuffle(order)
    return order[:k]


def mmlupro_docs(rows, per_subject):
    by_cat = {}
    for d in sorted(rows, key=lambda d: d["question_id"]):
        by_cat.setdefault(d["category"], []).append(d)
    return [d for cat in sorted(by_cat) for d in nested_sample(by_cat[cat], per_subject, f"mmlupro-{cat}")]


def suite_mmlupro(limit, per_subject=MMLUPRO_FULL, dest=None):
    """Answers already in dest/mmlupro.jsonl (from a smaller sample) are reused; only new questions run."""
    from datasets import load_dataset
    rows = list(load_dataset(PINS["mmlupro"][0], split="test", revision=PINS["mmlupro"][1]))
    docs = mmlupro_docs(rows, per_subject)[:limit]
    old = os.path.join(dest, "mmlupro.jsonl") if dest and not limit else None
    done = {r["question_id"]: r for r in map(json.loads, open(old))} if old and os.path.exists(old) else {}
    new = generate([d for d in docs if d["question_id"] not in done], lambda d: user(mmlupro_prompt(d)), 2048)
    for r in new:
        r["pred"] = extract_choice(r["response"])
        r["correct"] = r["pred"] == r["answer"]
    fresh = {r["question_id"]: r for r in new}
    out = [done.get(d["question_id"]) or fresh[d["question_id"]] for d in docs]
    cats = sorted({r["category"] for r in out})
    summary = {"accuracy": sum(r["correct"] for r in out) / len(out), "per_subject": per_subject,
               "partial": per_subject < MMLUPRO_FULL, "reused_answers": len(out) - len(new),
               "generated_tokens": sum(r["completion_tokens"] for r in new)}
    summary.update({f"acc_{c}": sum(r["correct"] for r in out if r["category"] == c) /
                    sum(r["category"] == c for r in out) for c in cats})
    return out, summary


GPQA_TEMPLATE = ("Answer the following multiple choice question. The last line of your response should be of the "
                 "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by "
                 "step before answering.\n\n{q}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}")


def suite_gpqa(limit):
    """GPQA Diamond with OpenAI simple-evals' prompt; choice order shuffled with a fixed seed per question."""
    import csv
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(PINS["gpqa"][0], "gpqa_diamond.csv", repo_type="dataset", revision=PINS["gpqa"][1])
    except Exception as e:
        print("GPQA is gated and this token has no access; skipping.", type(e).__name__)
        return [], {"skipped": "no access to the gated dataset"}
    docs = []
    for i, d in enumerate(csv.DictReader(open(path))):
        choices = [d["Correct Answer"], d["Incorrect Answer 1"], d["Incorrect Answer 2"], d["Incorrect Answer 3"]]
        order = random.Random(i).sample(range(4), 4)
        docs.append({"id": d["Record ID"], "question": d["Question"],
                     "choices": [choices[j].strip() for j in order], "answer": "ABCD"[order.index(0)]})
    docs = docs[:limit]
    out = generate(docs, lambda d: user(GPQA_TEMPLATE.format(q=d["question"], **dict(zip("ABCD", d["choices"])))), 3072)
    for r in out:
        m = re.findall(r"(?i)Answer\s*:\s*\$?\(?([A-D])\b", r["response"])
        r["pred"] = m[-1].upper() if m else None
        r["correct"] = r["pred"] == r["answer"]
    return out, {"accuracy": sum(r["correct"] for r in out) / len(out)}


MTBENCH_TEMPERATURE = {"writing": 0.7, "roleplay": 0.7, "extraction": 0.0, "math": 0.0, "coding": 0.0,
                       "reasoning": 0.0, "stem": 0.1, "humanities": 0.1}   # FastChat's settings


def suite_mtbench(limit):
    qs = [json.loads(l) for l in urllib.request.urlopen(PINS["mtbench"]).read().decode().splitlines() if l.strip()]
    qs = qs[:limit]

    def two_turns(q):
        temp = MTBENCH_TEMPERATURE[q["category"]]
        msgs = user(q["turns"][0])
        first = chat(msgs, 1024, temperature=temp)
        msgs += [{"role": "assistant", "content": first["response"]}, {"role": "user", "content": q["turns"][1]}]
        second = chat(msgs, 1024, temperature=temp)
        return {**q, "answers": [first["response"], second["response"]],
                "finish_reasons": [first["finish_reason"], second["finish_reason"]],
                "completion_tokens": first["completion_tokens"] + second["completion_tokens"]}
    with ThreadPoolExecutor(SLOTS) as pool:
        rows = list(pool.map(two_turns, qs))
    return rows, {"questions": len(rows), "note": "judged afterwards"}


def suite_eqbench(limit, iterations=3):
    """EQ-Bench Creative Writing v3 generation: temperature 0.7, min_p 0.1, one seed modifier per iteration."""
    prompts = json.loads(urllib.request.urlopen(PINS["eqbench"]).read().decode())
    items = []
    for pid, p in prompts.items():
        for it in range(1, iterations + 1):
            seed = p["seed_modifiers"][(it - 1) % len(p["seed_modifiers"])]
            items.append({"prompt_id": pid, "iteration": it, "title": p["title"], "category": p["category"],
                          "prompt": p["writing_prompt"].replace("<SEED>", seed)})
    items = items[:limit]
    rows = generate(items, lambda d: user(d["prompt"]), 4096, temperature=0.7, min_p=0.1)
    for r in rows:   # EQ-Bench retries pieces under 500 characters
        if len(r["response"].strip()) < 500:
            r.update(chat(user(r["prompt"]), 4096, temperature=0.7, min_p=0.1, seed=4321))
    return rows, {"pieces": len(rows), "note": "judged afterwards"}


RUNNERS = {"ifeval": suite_ifeval, "ifbench": suite_ifbench, "gsm8k": suite_gsm8k, "math500": suite_math500,
           "mmlupro": suite_mmlupro, "gpqa": suite_gpqa, "mtbench": suite_mtbench, "eqbench": suite_eqbench,
           "humaneval": lambda limit: suite_evalplus("humaneval", limit),
           "mbpp": lambda limit: suite_evalplus("mbpp", limit)}


# ---------------------------------------------------------------------------
def sync(label, pull=False):
    """Results live in the scratch repo under bench-results/<label>/."""
    from huggingface_hub import HfApi, snapshot_download
    dest = os.path.join(OUT, label)
    os.makedirs(dest, exist_ok=True)
    if pull:
        try:
            snapshot_download(SCRATCH, allow_patterns=[f"bench-results/{label}/*"], local_dir=os.path.join(OUT, ".pull"))
            for f in glob.glob(os.path.join(OUT, ".pull", "bench-results", label, "*")):
                shutil.copy(f, dest)
        except Exception as e:
            print("nothing to resume:", type(e).__name__)
        return
    HfApi().upload_folder(repo_id=SCRATCH, folder_path=dest, path_in_repo=f"bench-results/{label}",
                          commit_message=f"Benchmark results: {label}")


def mmlupro_sample_size(dest):
    path = os.path.join(dest, "mmlupro.json")
    return json.load(open(path)).get("per_subject", MMLUPRO_FULL) if os.path.exists(path) else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True)
    p.add_argument("--gguf", required=True, help="path inside the scratch repo")
    p.add_argument("--suites", nargs="+", default=SUITES, choices=SUITES)
    p.add_argument("--limit", type=int, help="speed test: only this many items per suite (results not kept)")
    p.add_argument("--slots", type=int, nargs="+",
                   help=f"slot counts to try in order (default: the label's meta.json, else {SLOT_LADDER})")
    p.add_argument("--kv-type", help=f"KV cache type (default: the label's meta.json, else {KV_TYPE})")
    p.add_argument("--mmlupro-per-subject", type=int, default=MMLUPRO_FULL)
    p.add_argument("--no-upload", action="store_true")
    a = p.parse_args()
    from huggingface_hub import hf_hub_download
    label = a.label + ("-speedtest" if a.limit else "")
    dest = os.path.join(OUT, label)
    if not a.limit:
        sync(label, pull=True)
    os.makedirs(dest, exist_ok=True)
    prev = json.load(open(os.path.join(dest, "meta.json"))) if os.path.exists(os.path.join(dest, "meta.json")) else {}
    ladder = a.slots or ([prev["slots"]] if prev.get("slots") else SLOT_LADDER)
    kv_type = a.kv_type or prev.get("kv_type", KV_TYPE)
    todo = [s for s in a.suites if not os.path.exists(os.path.join(dest, f"{s}.json"))]
    smaller = mmlupro_sample_size(dest)
    if "mmlupro" in a.suites and smaller and smaller < a.mmlupro_per_subject:
        for ext in ("json", "jsonl"):   # keep the smaller sample's results beside the larger one
            shutil.copy(os.path.join(dest, f"mmlupro.{ext}"), os.path.join(dest, f"mmlupro-{smaller}.{ext}"))
        os.remove(os.path.join(dest, "mmlupro.json"))
        todo.append("mmlupro")
    print("suites to run:", todo, "| slots", ladder, "| KV", kv_type, flush=True)
    if not todo:
        return
    binary = llama_server()
    t0 = time.time()
    gguf = os.environ.get("QUILL_GGUF_LOCAL") or hf_hub_download(SCRATCH, a.gguf, local_dir=os.path.join(TMP, "models"))
    print(f"model downloaded in {time.time() - t0:.0f}s", flush=True)
    server = start_server(binary, gguf, ladder, kv_type, os.path.join(dest, "llama-server.log"))
    meta = {"label": a.label, "gguf": a.gguf, "llama_cpp": LLAMA_CPP_SHA, "slots": SLOTS, "kv_type": kv_type,
            "ctx_per_slot": CTX_PER_SLOT, "server_cmd": [os.path.basename(server.cmd[0])] + server.cmd[1:],
            "mmlupro_per_subject": a.mmlupro_per_subject, "pins": PINS, "chat_template": CHAT_TEMPLATE}
    meta["server_cmd"][meta["server_cmd"].index("-m") + 1] = a.gguf
    json.dump(meta, open(os.path.join(dest, "meta.json"), "w"), indent=1)
    runners = {**RUNNERS, "mmlupro": lambda limit: suite_mmlupro(limit, a.mmlupro_per_subject, dest)}
    try:
        for s in [s for s in SUITES if s in todo]:
            print(f"=== {s}", flush=True)
            t0 = time.time()
            rows, summary = runners[s](a.limit)
            if "skipped" in summary:   # write nothing, so a later run tries again
                continue
            secs = time.time() - t0
            toks = summary.pop("generated_tokens", None) or sum(r.get("completion_tokens", 0) for r in rows)
            summary.update(n=len(rows), seconds=round(secs), completion_tokens=toks,
                           tokens_per_second=round(toks / max(secs, 1), 1),
                           hit_length_limit=sum(r.get("finish_reason") == "length" for r in rows))
            with open(os.path.join(dest, f"{s}.jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            json.dump(summary, open(os.path.join(dest, f"{s}.json"), "w"), indent=1)
            print(s, json.dumps(summary)[:600], flush=True)
            server.keep_log()
            if not a.no_upload:
                sync(label)
    finally:
        server.stop()
        server.keep_log()
        if not a.no_upload:
            sync(label)


if __name__ == "__main__":
    main()
