"""Turn a trained Quill adapter into release files: LoRA repo and GGUF quants.

UNTESTED END TO END. Run `check` on the smoke adapter first. It tells you
whether the adapter trains the fused MoE expert tensors, which llama.cpp's LoRA
converter may not handle (see README, "Export risk").

Runs on a CPU machine with lots of disk (~400 GB for every quant). It never
loads the whole model into RAM: llama.cpp converts the LoRA, merges it into
ggml-org's BF16 GGUF of the base, then quantizes, all streaming from disk.

    python src/export.py check   --adapter hf://USER/quill-mini-scratch/smoke
    python src/export.py tools                     # build pinned llama.cpp
    python src/export.py base                      # download BF16 base GGUF, mmproj, imatrix
    python src/export.py merge   --adapter hf://USER/quill-mini-scratch/final
    python src/export.py quantize [--types Q4_K_M Q8_0]
    python src/export.py upload  --gguf-repo USER/Quill-Mini-GGUF --lora-repo USER/Quill-Mini-LoRA
"""
import argparse, glob, json, os, shutil, struct, subprocess, sys

LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_CPP_SHA = "8e23278c7c36f4429fb237467d50e2935a91e655"   # master on 2026-11-27, has inkling2_loop
BASE_ID = "thinkingmachines/Inkling-2-Mini"
BASE_GGUF_REPO = "ggml-org/Inkling-2-Mini-GGUF"
BASE_GGUF = "Inkling-2-Mini-BF16.gguf"
MMPROJ = ["mmproj-Inkling-2-Mini-BF16.gguf", "mmproj-Inkling-2-Mini-Q8_0.gguf"]
IMATRIX = "imatrix.gguf"   # computed by ggml-org on the base model; disclosed in the model card
NAME = "Quill-Mini"

# Largest to smallest. IQ1/IQ2 types need an importance matrix.
QUANTS = ["Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q4_0", "IQ4_NL", "IQ4_XS",
          "MXFP4_MOE", "Q3_K_L", "Q3_K_M", "Q3_K_S", "IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS",
          "Q2_K", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S"]

WORK = os.path.expanduser(os.environ.get("QUILL_EXPORT_DIR", "~/quill-export"))
LLAMA = os.path.join(WORK, "llama.cpp")
BIN = os.path.join(LLAMA, "build", "bin")


def run(*cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def fetch_adapter(spec):
    """Accept a local folder or hf://user/repo/subfolder; return a local folder."""
    if not spec.startswith("hf://"):
        return spec
    from huggingface_hub import snapshot_download
    user, repo, *sub = spec[5:].split("/")
    sub = "/".join(sub)
    root = os.path.join(WORK, "adapters", repo)
    snapshot_download(f"{user}/{repo}", allow_patterns=[f"{sub}/*"] if sub else None, local_dir=root)
    return os.path.join(root, sub) if sub else root


def safetensors_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def check(adapter):
    cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
    print("base_model_name_or_path:", cfg.get("base_model_name_or_path"))
    print("r / alpha:", cfg.get("r"), "/", cfg.get("lora_alpha"))
    print("target_modules:", cfg.get("target_modules"))
    print("target_parameters:", cfg.get("target_parameters"))
    header = safetensors_header(os.path.join(adapter, "adapter_model.safetensors"))
    names = [k for k in header if k != "__metadata__"]
    shapes = {}
    for k in names:
        kind = "3D+" if len(header[k]["shape"]) > 2 else "2D"
        tail = ".".join(p for p in k.split(".") if not p.isdigit())[-60:]
        shapes.setdefault((kind, tail), header[k]["shape"])
    print(f"\n{len(names)} tensors. One example per kind:")
    for (kind, tail), shape in sorted(shapes.items()):
        print(f"  {kind:3} {shape}  ...{tail}")
    expert = [k for k in names if "expert" in k.lower() or "w13" in k or "w2_" in k]
    if expert or cfg.get("target_parameters"):
        print("\nThe adapter trains MoE expert weights. Test `merge` on this adapter before a real run;"
              "\nif llama.cpp rejects these tensors, either train with finetune_mlp_modules: false"
              "\nor write a custom GGUF merge for the fused w13/w2 tensors.")
    else:
        print("\nNo expert tensors: the standard llama.cpp LoRA path should apply.")


def tools():
    os.makedirs(WORK, exist_ok=True)
    if not os.path.isdir(LLAMA):
        run("git", "clone", LLAMA_CPP_REPO, LLAMA)
    run("git", "-C", LLAMA, "fetch", "origin", LLAMA_CPP_SHA)
    run("git", "-C", LLAMA, "checkout", "--detach", LLAMA_CPP_SHA)
    run("cmake", "-S", LLAMA, "-B", os.path.join(LLAMA, "build"), "-DCMAKE_BUILD_TYPE=Release")
    run("cmake", "--build", os.path.join(LLAMA, "build"), "-j", os.cpu_count(), "--target",
        "llama-quantize", "llama-export-lora", "llama-server", "llama-cli", "llama-imatrix")
    venv = os.path.join(WORK, "venv")
    if not os.path.isdir(venv):
        run(sys.executable, "-m", "venv", venv)
    run(os.path.join(venv, "bin", "pip"), "install", "-q", "--extra-index-url",
        "https://download.pytorch.org/whl/cpu", "-r", os.path.join(LLAMA, "requirements", "requirements-convert_lora_to_gguf.txt"))


def base():
    from huggingface_hub import hf_hub_download
    for f in [BASE_GGUF, IMATRIX, *MMPROJ]:
        hf_hub_download(BASE_GGUF_REPO, f, local_dir=os.path.join(WORK, "base"))


def merge(adapter):
    py = os.path.join(WORK, "venv", "bin", "python")
    lora_gguf = os.path.join(WORK, f"{NAME}-LoRA-BF16.gguf")
    run(py, os.path.join(LLAMA, "convert_lora_to_gguf.py"), adapter, "--base-model-id", BASE_ID,
        "--outtype", "bf16", "--outfile", lora_gguf)
    out = os.path.join(WORK, "gguf", f"{NAME}-BF16.gguf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    run(os.path.join(BIN, "llama-export-lora"), "-m", os.path.join(WORK, "base", BASE_GGUF),
        "--lora", lora_gguf, "-o", out)
    print("Merged:", out)


def quantize(types):
    src = os.path.join(WORK, "gguf", f"{NAME}-BF16.gguf")
    known = subprocess.run([os.path.join(BIN, "llama-quantize"), "--help"], capture_output=True, text=True)
    listing = known.stdout + known.stderr
    for t in types:
        out = os.path.join(WORK, "gguf", f"{NAME}-{t}.gguf")
        if os.path.exists(out):
            print("exists, skipping:", out)
            continue
        if f" {t} " not in listing and f" {t}:" not in listing:
            print(f"llama-quantize at {LLAMA_CPP_SHA[:8]} does not list {t}; skipping")
            continue
        run(os.path.join(BIN, "llama-quantize"), "--imatrix", os.path.join(WORK, "base", IMATRIX),
            src, out, t, os.cpu_count())


def smoke_test(gguf):
    run(os.path.join(BIN, "llama-cli"), "-m", gguf, "-no-cnv", "-n", "120", "--temp", "0.7",
        "-p", "Write the opening line of a story set in a lighthouse.")


def upload(gguf_repo, lora_repo, adapter, card):
    from huggingface_hub import HfApi
    api = HfApi()
    if lora_repo and adapter:
        api.create_repo(lora_repo, exist_ok=True)
        stage = os.path.join(WORK, "stage-lora")
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(adapter, stage, ignore=shutil.ignore_patterns("checkpoint-*", "*.pt", "rng_state*"))
        shutil.copy(card, os.path.join(stage, "README.md"))
        shutil.copy(os.path.join(os.path.dirname(__file__), "..", "LICENSE"), stage)
        api.upload_folder(repo_id=lora_repo, folder_path=stage, commit_message="Quill LoRA adapter")
    if gguf_repo:
        api.create_repo(gguf_repo, exist_ok=True)
        api.upload_file(path_or_fileobj=card, path_in_repo="README.md", repo_id=gguf_repo)
        for f in MMPROJ:   # vision is not trained, so the base projector is reused as is
            api.upload_file(path_or_fileobj=os.path.join(WORK, "base", f), path_in_repo=f, repo_id=gguf_repo)
        api.upload_large_folder(repo_id=gguf_repo, repo_type="model", folder_path=os.path.join(WORK, "gguf"),
                                allow_patterns=["*.gguf"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["check", "tools", "base", "merge", "quantize", "test", "upload"])
    p.add_argument("--adapter", help="local folder or hf://user/repo/subfolder")
    p.add_argument("--types", nargs="+", default=QUANTS)
    p.add_argument("--gguf", help="test: GGUF file to load")
    p.add_argument("--gguf-repo")
    p.add_argument("--lora-repo")
    p.add_argument("--card", default=os.path.join(os.path.dirname(__file__), "..", "model_card", "README.md"))
    a = p.parse_args()
    if a.step == "check":
        check(fetch_adapter(a.adapter))
    elif a.step == "tools":
        tools()
    elif a.step == "base":
        base()
    elif a.step == "merge":
        merge(fetch_adapter(a.adapter))
    elif a.step == "quantize":
        quantize(a.types)
    elif a.step == "test":
        smoke_test(a.gguf or os.path.join(WORK, "gguf", f"{NAME}-Q4_K_M.gguf"))
    else:
        upload(a.gguf_repo, a.lora_repo, fetch_adapter(a.adapter) if a.adapter else None, a.card)


if __name__ == "__main__":
    main()
