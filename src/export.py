"""Turn a trained Quill adapter into release files: LoRA repo and GGUF quants.

UNTESTED END TO END. Run the whole chain on the smoke adapter before a real
training run (README, "Export risk"). `check` shows whether the adapter trains
the fused MoE expert tensors; `verify` compares the merged GGUF with the base
and fails if the expert deltas were dropped. It cannot tell whether a delta
landed on the wrong rows of the interleaved gate/up tensor; that needs a
per-expert check written once the real adapter layout is known.

Runs on a CPU machine with lots of disk (~400 GB for every quant). It never
loads the whole model into RAM: llama.cpp converts the LoRA, merges it into
ggml-org's BF16 GGUF of the base, then quantizes, all streaming from disk.

    S=hf://USER/quill-v2-scratch
    python src/export.py check   --adapter $S/smoke
    python src/export.py tools                     # build pinned llama.cpp
    python src/export.py base                      # download BF16 base GGUF, mmproj, imatrix
    python src/export.py merge   --adapter $S/final
    python src/export.py verify  --adapter $S/final
    python src/export.py quantize [--types Q4_K_M Q8_0]
    python src/export.py test                      # generate a few lines with the Q4_K_M
    python src/export.py upload  --adapter $S/final --gguf-repo USER/Quill-v2-GGUF --lora-repo USER/Quill-v2-LoRA

The abliterated variant stacks both adapters and uses its own name:

    python src/export.py merge --adapter $S/final --adapter $S/abliteration --name Quill-v2-abliterated
    (then verify / quantize / test / upload with the same --name)
"""
import argparse, json, os, re, shutil, struct, subprocess, sys

LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_CPP_SHA = "8e23278c7c36f4429fb237467d50e2935a91e655"   # master on 2026-11-27, has inkling2_loop
BASE_ID = "thinkingmachines/Inkling-2-Mini"
BASE_GGUF_REPO = "ggml-org/Inkling-2-Mini-GGUF"
BASE_GGUF = "Inkling-2-Mini-BF16.gguf"
MMPROJ = ["mmproj-Inkling-2-Mini-BF16.gguf", "mmproj-Inkling-2-Mini-Q8_0.gguf"]
IMATRIX = "imatrix.gguf"   # computed by ggml-org on the base model; disclosed in the model card
NAME = "Quill-v2"

# Largest to smallest. IQ1/IQ2 types need an importance matrix.
QUANTS = ["Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q4_0", "IQ4_NL", "IQ4_XS",
          "MXFP4_MOE", "Q3_K_L", "Q3_K_M", "Q3_K_S", "IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS",
          "Q2_K", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S"]

MAX_FILE = 45 * 10**9   # split anything bigger before uploading to Hugging Face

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


def adapter_has_experts(adapter):
    cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
    names = safetensors_header(os.path.join(adapter, "adapter_model.safetensors"))
    return bool(cfg.get("target_parameters")) or any(
        "expert" in k.lower() or "w13" in k or "w2_" in k for k in names)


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
    if adapter_has_experts(adapter):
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
    run("cmake", "--build", os.path.join(LLAMA, "build"), "-j", min(6, os.cpu_count()), "--target",   # more jobs can run a 16 GB laptop out of memory
        "llama-quantize", "llama-export-lora", "llama-server", "llama-cli", "llama-imatrix", "llama-gguf-split")
    venv = os.path.join(WORK, "venv")
    if not os.path.isdir(venv):
        run(sys.executable, "-m", "venv", venv)
    run(os.path.join(venv, "bin", "pip"), "install", "-q", "--extra-index-url",
        "https://download.pytorch.org/whl/cpu", "-r", os.path.join(LLAMA, "requirements", "requirements-convert_lora_to_gguf.txt"))


def base():
    from huggingface_hub import hf_hub_download
    for f in [BASE_GGUF, IMATRIX, *MMPROJ]:
        hf_hub_download(BASE_GGUF_REPO, f, local_dir=os.path.join(WORK, "base"))


def out_dir(name):
    return os.path.join(WORK, "gguf", name)


def merge(adapters, name):
    """Convert each adapter to a LoRA GGUF and add them all to the BF16 base in one pass."""
    py = os.path.join(WORK, "venv", "bin", "python")
    loras = []
    for adapter in adapters:
        tag = os.path.basename(os.path.normpath(adapter))
        lora_gguf = os.path.join(WORK, "lora", f"{tag}-LoRA-BF16.gguf")
        os.makedirs(os.path.dirname(lora_gguf), exist_ok=True)
        run(py, os.path.join(LLAMA, "convert_lora_to_gguf.py"), adapter, "--base-model-id", BASE_ID,
            "--outtype", "bf16", "--outfile", lora_gguf)
        loras.append(lora_gguf)
    out = os.path.join(out_dir(name), f"{name}-BF16.gguf")
    os.makedirs(out_dir(name), exist_ok=True)
    run(os.path.join(BIN, "llama-export-lora"), "-m", os.path.join(WORK, "base", BASE_GGUF),
        "--lora", ",".join(loras), "-o", out)
    print("Merged:", out)


def verify(adapters, name):
    """Compare every tensor of the merged BF16 GGUF with the base, byte by byte, via mmap."""
    try:
        import numpy as np
        from gguf import GGUFReader
    except ImportError:   # gguf-py is installed in the export venv by `tools`
        py = os.path.join(WORK, "venv", "bin", "python")
        os.execv(py, [py, os.path.abspath(__file__), *sys.argv[1:]])
    base = {t.name: t for t in GGUFReader(os.path.join(WORK, "base", BASE_GGUF)).tensors}
    merged = GGUFReader(os.path.join(out_dir(name), f"{name}-BF16.gguf")).tensors
    chunk = 1 << 26
    kinds, problems = {}, []
    for t in merged:
        kind = re.sub(r"\.\d+\.", ".N.", t.name)
        b = base.get(t.name)
        if b is None or b.tensor_type != t.tensor_type:
            problems.append(f"{t.name}: missing in base or type changed")
            continue
        x, y = b.data.reshape(-1).view(np.uint8), t.data.reshape(-1).view(np.uint8)
        changed = x.size != y.size or any(
            not np.array_equal(x[i:i + chunk], y[i:i + chunk]) for i in range(0, x.size, chunk))
        stat = kinds.setdefault(kind, [0, 0])
        stat[0] += changed
        stat[1] += 1
    print(f"{'tensor kind':60} changed/total")
    for kind, (c, n) in sorted(kinds.items()):
        print(f"{kind:60} {c}/{n}")
    for p in problems[:20]:
        print("PROBLEM:", p)
    changed_kinds = [k for k, (c, _) in kinds.items() if c]
    if not changed_kinds:
        sys.exit("FAIL: no tensor changed. The adapter was not applied.")
    if any(adapter_has_experts(a) for a in adapters) and not any("exps" in k for k in changed_kinds):
        sys.exit("FAIL: the adapter trains expert weights, but no *exps* tensor changed. "
                 "llama.cpp dropped the expert deltas.")
    print("OK: deltas reached", ", ".join(sorted(changed_kinds)))


def quantize(types, name):
    src = os.path.join(out_dir(name), f"{name}-BF16.gguf")
    known = subprocess.run([os.path.join(BIN, "llama-quantize"), "--help"], capture_output=True, text=True)
    listing = known.stdout + known.stderr
    for t in types:
        out = os.path.join(out_dir(name), f"{name}-{t}.gguf")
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


def upload(gguf_repo, lora_repo, adapter, card, name):
    from huggingface_hub import HfApi
    api = HfApi()
    if lora_repo and adapter:
        api.create_repo(lora_repo, exist_ok=True)
        stage = os.path.join(WORK, f"stage-{name}-lora")
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(adapter, stage, ignore=shutil.ignore_patterns("checkpoint-*", "*.pt", "rng_state*"))
        shutil.copy(card, os.path.join(stage, "README.md"))
        shutil.copy(os.path.join(os.path.dirname(__file__), "..", "LICENSE"), stage)
        api.upload_folder(repo_id=lora_repo, folder_path=stage, commit_message="Quill LoRA adapter")
    if gguf_repo:
        api.create_repo(gguf_repo, exist_ok=True)
        stage = os.path.join(WORK, f"stage-{name}")   # hard links, so no extra disk space
        shutil.rmtree(stage, ignore_errors=True)
        os.makedirs(stage)
        with open(card) as f:
            text = f.read().replace("library_name: peft", "library_name: gguf", 1)
        with open(os.path.join(stage, "README.md"), "w") as f:
            f.write(text)
        files = [os.path.join(out_dir(name), f) for f in sorted(os.listdir(out_dir(name))) if f.endswith(".gguf")]
        files += [os.path.join(WORK, "base", f) for f in MMPROJ]   # vision is not trained: base projector as is
        for path in files:
            if os.path.getsize(path) > MAX_FILE:
                prefix = os.path.join(stage, os.path.basename(path)[:-5])
                run(os.path.join(BIN, "llama-gguf-split"), "--split", "--split-max-size", "45G", path, prefix)
            else:
                os.link(path, os.path.join(stage, os.path.basename(path)))
        api.upload_large_folder(repo_id=gguf_repo, repo_type="model", folder_path=stage)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["check", "tools", "base", "merge", "verify", "quantize", "test", "upload"])
    p.add_argument("--adapter", action="append", default=[],
                   help="local folder or hf://user/repo/subfolder; repeat to stack adapters")
    p.add_argument("--name", default=NAME, help="release name, e.g. Quill-v2-abliterated")
    p.add_argument("--types", nargs="+", default=QUANTS)
    p.add_argument("--gguf", help="test: GGUF file to load")
    p.add_argument("--gguf-repo")
    p.add_argument("--lora-repo")
    p.add_argument("--card", default=os.path.join(os.path.dirname(__file__), "..", "model_card", "README.md"))
    a = p.parse_args()
    if a.step == "check":
        for adapter in a.adapter:
            check(fetch_adapter(adapter))
    elif a.step == "tools":
        tools()
    elif a.step == "base":
        base()
    elif a.step == "merge":
        merge([fetch_adapter(x) for x in a.adapter], a.name)
    elif a.step == "verify":
        verify([fetch_adapter(x) for x in a.adapter], a.name)
    elif a.step == "quantize":
        quantize(a.types, a.name)
    elif a.step == "test":
        smoke_test(a.gguf or os.path.join(out_dir(a.name), f"{a.name}-Q4_K_M.gguf"))
    else:
        upload(a.gguf_repo, a.lora_repo, fetch_adapter(a.adapter[0]) if a.adapter else None, a.card, a.name)


if __name__ == "__main__":
    main()
