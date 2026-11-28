"""Push the Quill notebook to Kaggle with this repo's code embedded, and optionally wait for it.

    python src/kaggle_run.py check                 # CPU only: is the HF_TOKEN secret visible?
    python src/kaggle_run.py smoke --wait          # 2x T4, then download log and outputs
    python src/kaggle_run.py train
    python src/kaggle_run.py status
    python src/kaggle_run.py output                # download the latest run's log and files
    python src/kaggle_run.py token                 # upload your HF token as a private Kaggle dataset
    python src/kaggle_run.py bench --bench-args "--label base --gguf bench-gguf/X.gguf"
                                                   # benchmarks (notebooks/quill_kaggle_bench.ipynb),
                                                   # pushed to <user>/quill-v2-bench, never the training kernel

Kaggle's API cannot set notebook secrets. `token` is the stopgap: it uploads
~/.cache/huggingface/token as the private dataset <you>/quill-hf-token, which
pushes attach when it exists. Prefer the HF_TOKEN secret (Add-ons > Secrets in
the notebook editor); delete the dataset and rotate the token once you switch.

The pushed notebook is notebooks/quill_kaggle_finetune.ipynb with two changes:
STAGE is filled in, and the git clone cell is replaced by a cell that writes
src/, configs/ and evals/prompts.jsonl as they are on disk right now. Each
Kaggle version therefore carries its own code, so a resume can never pick up
different code. Needs the Kaggle CLI logged in (~/.kaggle/access_token).
"""
import argparse, glob, json, os, re, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK = os.path.join(ROOT, "notebooks", "quill_kaggle_finetune.ipynb")
BENCH_NOTEBOOK = os.path.join(ROOT, "notebooks", "quill_kaggle_bench.ipynb")
STAGES = ["check", "smoke", "train", "eval", "abliterate-smoke", "abliterate", "bench"]
EMBED = ["src/*.py", "configs/*.yaml", "evals/prompts.jsonl", "requirements.txt"]
RUNS = os.path.expanduser(os.environ.get("QUILL_RUNS_DIR", "~/quill-runs"))
TOKEN_DATASET = "quill-hf-token"


def kaggle(*args, capture=False):
    cmd = ["kaggle", *args]
    print("+", " ".join(cmd), flush=True)
    if capture:
        return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    subprocess.run(cmd, check=True)


def kaggle_user():
    out = kaggle("config", "view", capture=True)
    match = re.search(r"username:\s*(\S+)", out)
    if not match or match.group(1) == "None":
        sys.exit("Kaggle CLI is not logged in. Put your token in ~/.kaggle/access_token.")
    return match.group(1)


def git_label():
    try:
        sha = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return sha + ("+uncommitted" if dirty else "")
    except OSError:
        return "unknown"


def upload_token(user):
    """Upload the local HF token as a private Kaggle dataset, never printing it."""
    import shutil
    src = os.path.expanduser("~/.cache/huggingface/token")
    if not os.path.isfile(src):
        sys.exit("No Hugging Face token at ~/.cache/huggingface/token. Run `hf auth login` first.")
    with tempfile.TemporaryDirectory(prefix="quill-token-") as d:
        shutil.copy(src, os.path.join(d, "token"))
        os.chmod(os.path.join(d, "token"), 0o600)
        with open(os.path.join(d, "dataset-metadata.json"), "w") as f:
            json.dump({"title": TOKEN_DATASET, "id": f"{user}/{TOKEN_DATASET}", "licenses": [{"name": "other"}]}, f)
        if token_dataset_exists(user):
            kaggle("datasets", "version", "-p", d, "-m", "token update")
        else:
            kaggle("datasets", "create", "-p", d)   # private unless --public is given


def token_dataset_exists(user):
    r = subprocess.run(["kaggle", "datasets", "status", f"{user}/{TOKEN_DATASET}"], capture_output=True, text=True)
    return r.returncode == 0 and "ready" in r.stdout.lower()


def build(stage, kernel_id, workdir, token_dataset=None, bench_args=None):
    files = {}
    for pattern in EMBED:
        for path in sorted(glob.glob(os.path.join(ROOT, pattern))):
            rel = os.path.relpath(path, ROOT)
            with open(path) as f:
                text = f.read()
            if re.search(r"hf_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{10,}", text):
                sys.exit(f"Refusing to push: {rel} looks like it contains a token.")
            files[rel] = text
    code_cell = (
        "# QUILL:CODE (embedded by src/kaggle_run.py)\n"
        f"QUILL_FILES = json.loads({json.dumps(json.dumps(files))})\n"
        "for rel, text in QUILL_FILES.items():\n"
        "    path = os.path.join(CODE, rel)\n"
        "    os.makedirs(os.path.dirname(path), exist_ok=True)\n"
        "    with open(path, 'w') as f:\n"
        "        f.write(text)\n"
        f"print('Code: {len(files)} files from local git {git_label()}')\n"
    )
    nb = json.load(open(BENCH_NOTEBOOK if stage == "bench" else NOTEBOOK))
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if src.startswith("# QUILL:SETTINGS"):
            src, n = re.subn(r'^STAGE\s*=.*$', f'STAGE    = "{stage}"', src, count=1, flags=re.M)
            assert n == 1, "STAGE line not found in the settings cell"
            if stage == "bench":
                assert bench_args, "the bench stage needs --bench-args"
                src, n = re.subn(r'^BENCH_ARGS\s*=.*$', lambda m: f"BENCH_ARGS = {json.dumps(bench_args)}", src,
                                 count=1, flags=re.M)
                assert n == 1, "BENCH_ARGS line not found in the settings cell"
            cell["source"] = src.splitlines(True)
        elif src.startswith("# QUILL:CODE"):
            cell["source"] = ("import json\n" + code_cell).splitlines(True)
    with open(os.path.join(workdir, "quill.ipynb"), "w") as f:
        json.dump(nb, f)
    meta = {"id": kernel_id, "title": kernel_id.split("/")[1], "code_file": "quill.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": stage != "check", "enable_internet": True,
            "dataset_sources": [token_dataset] if token_dataset else [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    with open(os.path.join(workdir, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)


def status(kernel_id):
    out = kaggle("kernels", "status", kernel_id, capture=True).strip()
    print(out)
    return out


def wait(kernel_id, every=60):
    while True:
        out = status(kernel_id).lower()
        if any(s in out for s in ("complete", "error", "cancel")):
            return out
        time.sleep(every)


def download(kernel_id, stage):
    dest = os.path.join(RUNS, f"{stage}-{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(dest, exist_ok=True)
    kaggle("kernels", "output", kernel_id, "-p", dest, "-o")
    for log in glob.glob(os.path.join(dest, "*.log")):
        try:
            text = "".join(e.get("data", "") for e in json.load(open(log)))
        except (json.JSONDecodeError, AttributeError):
            continue
        with open(log[:-4] + ".txt", "w") as f:
            f.write(text)
        print(f"\nLog: {log[:-4]}.txt\n" + "".join(text.splitlines(True)[-40:]))
    print("Output in", dest)
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=STAGES + ["status", "output", "token"])
    p.add_argument("--kernel", help="user/slug (default: <your kaggle user>/quill-v2)")
    p.add_argument("--wait", action="store_true", help="wait for the run, then download its output")
    p.add_argument("--bench-args", help="bench: arguments for src/bench_kaggle.py")
    a = p.parse_args()
    kernel_id = a.kernel or f"{kaggle_user()}/quill-v2" + ("-bench" if a.action == "bench" else "")
    if a.action == "status":
        status(kernel_id)
    elif a.action == "output":
        download(kernel_id, "latest")
    elif a.action == "token":
        upload_token(kernel_id.split("/")[0])
    else:
        user = kernel_id.split("/")[0]
        token_dataset = f"{user}/{TOKEN_DATASET}" if token_dataset_exists(user) else None
        with tempfile.TemporaryDirectory(prefix="quill-kernel-") as workdir:
            build(a.action, kernel_id, workdir, token_dataset, a.bench_args)
            extra = [] if a.action == "check" else ["--accelerator", "NvidiaTeslaT4"]
            kaggle("kernels", "push", "-p", workdir, *extra)
        print(f"https://www.kaggle.com/code/{kernel_id}")
        if a.wait:
            time.sleep(30)
            final = wait(kernel_id)
            download(kernel_id, a.action)
            if "complete" not in final:
                sys.exit(1)


if __name__ == "__main__":
    main()
