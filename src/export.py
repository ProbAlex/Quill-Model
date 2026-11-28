"""Turn a trained Quill adapter into release files: LoRA repo and GGUF quants.

llama.cpp's LoRA converter has no mapping for the MoE expert LoRA that Unsloth
trains through PEFT target_parameters (mlp.experts.lora_A/B, shaped
[r*E, in] and [out, r*E]). So `merge` converts only the attention half with
llama.cpp, then adds each expert's delta B_e @ A_e * alpha/r straight into the
merged BF16 GGUF, in place. `verify` checks those expert tensors numerically
against the adapter math, not just that some bytes changed.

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
BASE_REV = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"   # config files the LoRA converter reads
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
THREADS = int(os.environ.get("QUILL_THREADS", os.cpu_count()))
LLAMA = os.path.join(WORK, "llama.cpp")
BIN = os.environ.get("QUILL_LLAMA_BIN") or os.path.join(LLAMA, "build", "bin")   # e.g. a CUDA build
# Extra flags for llama-imatrix and llama-perplexity, e.g. "-ngl 99 --n-cpu-moe 99" to put attention on
# the GPU and stream the experts from RAM.
GPU_ARGS = os.environ.get("QUILL_GPU_ARGS", "").split()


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
    # 6 jobs fit a 16 GB laptop; a bigger machine can set QUILL_BUILD_JOBS.
    jobs = int(os.environ.get("QUILL_BUILD_JOBS", min(6, os.cpu_count())))
    run("cmake", "--build", os.path.join(LLAMA, "build"), "-j", jobs, "--target",
        "llama-quantize", "llama-export-lora", "llama-server", "llama-cli", "llama-completion", "llama-imatrix",
        "llama-perplexity",
        "llama-gguf-split")
    venv = os.path.join(WORK, "venv")
    if not os.path.isdir(venv):
        run(sys.executable, "-m", "venv", venv)
    run(os.path.join(venv, "bin", "pip"), "install", "-q", "--extra-index-url",
        "https://download.pytorch.org/whl/cpu", "-r", os.path.join(LLAMA, "requirements", "requirements-convert_lora_to_gguf.txt"))
    # llama.cpp's requirements pin a transformers release that predates inkling2_loop
    run(os.path.join(venv, "bin", "pip"), "install", "-q", "transformers==5.24.0")


def base():
    from huggingface_hub import hf_hub_download
    base_config()
    for f in [BASE_GGUF, IMATRIX, *MMPROJ]:
        hf_hub_download(BASE_GGUF_REPO, f, local_dir=os.path.join(WORK, "base"))


def base_config():
    """config.json and hf_quant_config.json only. Given --base-model-id instead, the converter
    streams the base model's NVFP4 experts over the network for nothing."""
    from huggingface_hub import hf_hub_download
    dest = os.path.join(WORK, "base-config")
    for f in ("config.json", "hf_quant_config.json"):
        hf_hub_download(BASE_ID, f, revision=BASE_REV, local_dir=dest)
    return dest


def out_dir(name):
    return os.path.join(WORK, "gguf", name)


def in_venv():
    """Re-run this script in the export venv (torch CPU, safetensors, gguf-py) if needed."""
    try:
        import numpy, torch, safetensors, gguf  # noqa: F401
    except ImportError:
        py = os.path.join(WORK, "venv", "bin", "python")
        os.execv(py, [py, os.path.abspath(__file__), *sys.argv[1:]])


EXPERT_KEY = re.compile(r"layers\.(\d+)\.mlp\.experts\.((?:base_layer\.)*)lora_([AB])\.weight$")


def lora_scale(adapter):
    cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("use_dora"):
        sys.exit(f"{adapter}: rank_pattern, alpha_pattern and DoRA are not supported by the expert merge")
    r = cfg["r"]
    return cfg["lora_alpha"] / (r ** 0.5 if cfg.get("use_rslora") else r)


def expert_pairs(adapter):
    """{layer: [(A, B), ...]} for the PEFT target_parameters expert LoRA, as float32 numpy arrays."""
    from safetensors.torch import load_file
    found = {}
    for k, v in load_file(os.path.join(adapter, "adapter_model.safetensors")).items():
        m = EXPERT_KEY.search(k)
        if m:
            found.setdefault((int(m[1]), m[2]), {})[m[3]] = v.float().numpy()
    pairs = {}
    for (layer, _), ab in sorted(found.items()):
        pairs.setdefault(layer, []).append((ab["A"], ab["B"]))
    return pairs


def attention_only(adapter, dest):
    """Copy an adapter without its expert tensors, for llama.cpp's converter."""
    from safetensors.torch import load_file, save_file
    tensors = load_file(os.path.join(adapter, "adapter_model.safetensors"))
    kept = {k: v for k, v in tensors.items() if not EXPERT_KEY.search(k)}
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest)
    save_file(kept, os.path.join(dest, "adapter_model.safetensors"))
    cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
    cfg["target_parameters"] = None
    json.dump(cfg, open(os.path.join(dest, "adapter_config.json"), "w"), indent=2)
    print(f"{adapter}: {len(tensors) - len(kept)} expert tensors set aside for the direct merge")
    return dest


def bf16_to_f32(u16):
    import numpy as np
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(f32):
    import numpy as np
    u = f32.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)   # round to nearest even


def expert_tensors(reader, layer):
    """{name: uint16 view [E, d1, d2]} for one layer's BF16 expert tensors in a GGUF."""
    from gguf import GGMLQuantizationType
    out = {}
    for t in reader.tensors:
        if t.name in (f"blk.{layer}.ffn_gate_up_exps.weight", f"blk.{layer}.ffn_down_exps.weight"):
            if t.tensor_type != GGMLQuantizationType.BF16:
                sys.exit(f"{t.name} is {t.tensor_type.name}; the expert merge needs a BF16 GGUF")
            e, d1, d2 = (int(n) for n in reversed(t.shape))   # GGUF lists ne0 first
            out[t.name] = t.data.view("uint16").reshape(e, d1, d2)
    return out


def match_pair(tensors, A, B):
    """Find the expert tensor whose [d1, d2] equals [out, in] of this LoRA pair."""
    hits = [(n, w) for n, w in tensors.items() if (w.shape[1], w.shape[2]) == (B.shape[0], A.shape[1])
            and A.shape[0] % w.shape[0] == 0 and B.shape[1] == A.shape[0]]
    if len(hits) != 1:
        sys.exit(f"cannot place expert LoRA A{list(A.shape)} B{list(B.shape)} among "
                 f"{ {n: list(w.shape) for n, w in tensors.items()} }")
    return hits[0]


def expert_delta(A, B, n_experts, e, scale):
    """PEFT ParamWrapper.get_delta_weight for one expert: A is expert-major, B expert-minor."""
    r = A.shape[0] // n_experts
    a = A.reshape(n_experts, r, A.shape[1])[e]          # [r, in]
    b = B.reshape(B.shape[0], r, n_experts)[:, :, e]     # [out, r]
    return (b @ a) * scale


def merge_experts(adapters, gguf_path):
    import numpy as np
    from gguf import GGUFReader
    reader = GGUFReader(gguf_path, "r+")
    for adapter in adapters:
        pairs, scale = expert_pairs(adapter), lora_scale(adapter)
        for layer, layer_pairs in pairs.items():
            tensors = expert_tensors(reader, layer)
            for A, B in layer_pairs:
                name, w = match_pair(tensors, A, B)
                for e in range(w.shape[0]):
                    w[e] = f32_to_bf16(bf16_to_f32(w[e]) + expert_delta(A, B, w.shape[0], e, scale))
                print(f"  {name}: added {w.shape[0]} expert deltas (rank {A.shape[0] // w.shape[0]}, scale {scale:g})")
    reader.data.flush()


def merge(adapters, name):
    """Attention LoRA through llama.cpp, then the expert deltas directly into the BF16 GGUF."""
    in_venv()
    py = os.path.join(WORK, "venv", "bin", "python")
    loras = []
    for adapter in adapters:
        tag = os.path.basename(os.path.normpath(adapter))
        converted = attention_only(adapter, os.path.join(WORK, "lora", f"{tag}-attention"))
        lora_gguf = os.path.join(WORK, "lora", f"{tag}-LoRA-BF16.gguf")
        run(py, os.path.join(LLAMA, "convert_lora_to_gguf.py"), converted, "--base", base_config(),
            "--outtype", "bf16", "--outfile", lora_gguf)
        loras.append(lora_gguf)
    out = os.path.join(out_dir(name), f"{name}-BF16.gguf")
    os.makedirs(out_dir(name), exist_ok=True)
    run(os.path.join(BIN, "llama-export-lora"), "-m", os.path.join(WORK, "base", BASE_GGUF),
        "--lora", ",".join(loras), "-o", out)
    if any(expert_pairs(a) for a in adapters):
        print("Adding expert deltas to", out)
        merge_experts(adapters, out)
    print("Merged:", out)


def check_experts(adapters, base_path, merged_path, layers=(0, 12, 23), experts=(0, 63, 127)):
    """(merged - base) must equal the summed adapter deltas, to BF16 rounding, on sampled experts."""
    import numpy as np
    from gguf import GGUFReader
    base_r, merged_r = GGUFReader(base_path), GGUFReader(merged_path)
    pairs = [(expert_pairs(a), lora_scale(a)) for a in adapters]
    ok = True
    for layer in layers:
        bt, mt = expert_tensors(base_r, layer), expert_tensors(merged_r, layer)
        want = {}
        for p, scale in pairs:
            for A, B in p.get(layer, []):
                name, w = match_pair(bt, A, B)
                for e in experts:
                    if e < w.shape[0]:
                        d = expert_delta(A, B, w.shape[0], e, scale)
                        want[(name, e)] = want.get((name, e), 0) + d
        for (name, e), d in sorted(want.items()):
            b, m = bf16_to_f32(bt[name][e]), bf16_to_f32(mt[name][e])
            got = m - b
            err = np.abs(got - d)
            bound = 2.0 ** -8 * np.abs(b + d) + 1e-30          # one BF16 rounding of the sum
            cos = float((got * d).sum() / (np.linalg.norm(got) * np.linalg.norm(d) + 1e-30))
            within = float((err <= bound).mean())
            # deltas far below the BF16 step of the weight vanish in rounding; only then is cos noisy
            visible = float((np.abs(d) > 2.0 ** -8 * np.abs(b)).mean())
            good = within > 0.999 and (cos > 0.5 or visible < 0.01)   # a transposed delta scores ~40% and ~0
            ok &= good
            print(f"  {name} expert {e}: within BF16 rounding {within:.4%}, cosine {cos:.4f}, "
                  f"visible {visible:.1%} {'ok' if good else 'MISMATCH'}")
    return ok


def verify(adapters, name):
    """Compare every tensor of the merged BF16 GGUF with the base, byte by byte, via mmap."""
    in_venv()
    import numpy as np
    from gguf import GGUFReader
    base_path, merged_path = os.path.join(WORK, "base", BASE_GGUF), os.path.join(out_dir(name), f"{name}-BF16.gguf")
    base = {t.name: t for t in GGUFReader(base_path).tensors}
    merged = GGUFReader(merged_path).tensors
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
        sys.exit("FAIL: the adapter trains expert weights, but no *exps* tensor changed.")
    if any(expert_pairs(a) for a in adapters):
        print("Expert deltas against the adapter math:")
        if not check_experts(adapters, base_path, merged_path):
            sys.exit("FAIL: the merged expert weights do not match the adapter.")
    print("OK: deltas reached", ", ".join(sorted(changed_kinds)))


def quantize(types, name, imatrix=None, source=None):
    """imatrix defaults to ggml-org's matrix for the base model; source to <name>-BF16.gguf."""
    src = source or os.path.join(out_dir(name), f"{name}-BF16.gguf")
    imatrix = imatrix or os.path.join(WORK, "base", IMATRIX)
    os.makedirs(out_dir(name), exist_ok=True)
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
        run(os.path.join(BIN, "llama-quantize"), "--imatrix", imatrix, src, out, t, THREADS)


def make_imatrix(gguf, calib, out, chunks):
    """Importance matrix from calibration text. --parse-special reads the chat tokens as tokens."""
    run(os.path.join(BIN, "llama-imatrix"), "-m", gguf, "-f", calib, "-o", out, "--parse-special",
        "-c", "512", "--chunks", chunks, "-t", THREADS, "--no-repack", *GPU_ARGS)


KLD_LINES = {"mean_kld": r"Mean\s+KLD:\s+([-\d.]+)", "kld_99": r"99\.0%\s+KLD:\s+([-\d.]+)",
             "same_top_p": r"Same top p:\s+([\d.]+)", "ppl": r"Mean\s+PPL\(Q\)\s*:\s+([\d.]+)",
             "ppl_ref": r"Mean\s+PPL\(base\)\s*:\s+([\d.]+)"}


def kld(name, text, chunks, ref=None, quants=None):
    """For each quant: size, KL divergence and top-token agreement against the reference (BF16)
    on held-out text. Writes eval/<name>-kld.json and a markdown table."""
    ref = ref or os.path.join(out_dir(name), f"{name}-BF16.gguf")
    ev = os.path.join(WORK, "eval")
    os.makedirs(ev, exist_ok=True)
    # Keyed by reference file and chunk count, so quant sets that share a reference (e.g. an imatrix A/B
    # under another --name) reuse one reference pass.
    logits = os.path.join(ev, f"{os.path.basename(ref)[:-5]}-{chunks}ch-logits.bin")
    common = ["-f", text, "-c", "512", "--chunks", chunks, "-t", THREADS, "--no-repack", *GPU_ARGS]
    if not os.path.exists(logits):
        run(os.path.join(BIN, "llama-perplexity"), "-m", ref, *common, "--kl-divergence-base", logits)
    files = [os.path.join(out_dir(name), f) for f in sorted(os.listdir(out_dir(name)))
             if f.endswith(".gguf") and "BF16" not in f and "imatrix" not in f]
    if quants:   # quant types to measure, e.g. ["Q4_K_M", "IQ2_M"]; default is every quant in the folder
        files = [f for f in files if os.path.basename(f)[len(name) + 1:-5] in quants]
    table_path = os.path.join(ev, f"{name}-kld.json")
    rows = json.load(open(table_path)) if os.path.exists(table_path) else {}
    for q in files:
        tag = os.path.basename(q)[:-5]
        if tag in rows:
            continue
        log = os.path.join(ev, f"{tag}-kld.log")
        with open(log, "w") as f:
            subprocess.run([os.path.join(BIN, "llama-perplexity"), "-m", q, *map(str, common),
                            "--kl-divergence-base", logits, "--kl-divergence"],
                           stdout=f, stderr=subprocess.STDOUT, check=True)
        out = open(log).read()
        row = {"size_gb": round(os.path.getsize(q) / 1e9, 2)}
        for key, pattern in KLD_LINES.items():
            m = re.search(pattern, out)
            row[key] = float(m.group(1)) if m else None
        rows[tag] = row
        json.dump(rows, open(table_path, "w"), indent=1)
        print(tag, row, flush=True)
    lines = ["| Quant | Size (GB) | Mean KLD | 99th pct KLD | Same top token | PPL |", "|---|---|---|---|---|---|"]
    for tag, r in sorted(rows.items(), key=lambda kv: -kv[1]["size_gb"]):
        lines.append(f"| {tag} | {r['size_gb']} | {r['mean_kld']} | {r['kld_99']} | {r['same_top_p']}% | {r['ppl']} |")
    open(os.path.join(ev, f"{name}-kld.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


# The Inkling 2 chat format with reasoning effort "none", written out so no template engine is involved.
TEST_PROMPT = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
               "<|message_user|><|content_text|>Write the opening line of a story set in a lighthouse.<|end_message|>"
               "<|message_model|><|content_text|>")


def smoke_test(gguf):
    """Greedy, so the result can be compared with the smoke probe's output on Kaggle.
    --no-repack keeps the weights memory-mapped; repacking copies them all into RAM."""
    run(os.path.join(BIN, "llama-completion"), "-m", gguf, "-no-cnv", "--no-repack", "--no-warmup", "--special",
        "-n", "40", "--temp", "0", "-c", "512", "-p", TEST_PROMPT, stdin=subprocess.DEVNULL)


def upload(gguf_repo, lora_repo, adapter, card, name, public=False, types=None):
    """types: quant types to upload (default all). A free account has 100 GB of private storage,
    so a private release carries a subset; the rest can follow once the repo is public."""
    from huggingface_hub import HfApi
    api = HfApi()
    if lora_repo and adapter:
        api.create_repo(lora_repo, private=not public, exist_ok=True)   # private unless --public
        stage = os.path.join(WORK, f"stage-{name}-lora")
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(adapter, stage, ignore=shutil.ignore_patterns("checkpoint-*", "*.pt", "rng_state*"))
        shutil.copy(card, os.path.join(stage, "README.md"))
        shutil.copy(os.path.join(os.path.dirname(__file__), "..", "LICENSE"), stage)
        api.upload_folder(repo_id=lora_repo, folder_path=stage, commit_message="Quill LoRA adapter")
    if gguf_repo:
        api.create_repo(gguf_repo, private=not public, exist_ok=True)
        stage = os.path.join(WORK, f"stage-{name}")   # hard links, so no extra disk space
        shutil.rmtree(stage, ignore_errors=True)
        os.makedirs(stage)
        with open(card) as f:
            text = f.read().replace("library_name: peft", "library_name: gguf", 1)
        with open(os.path.join(stage, "README.md"), "w") as f:
            f.write(text)
        files = [os.path.join(out_dir(name), f) for f in sorted(os.listdir(out_dir(name))) if f.endswith(".gguf")
                 and (types is None or "imatrix" in f or f[len(name) + 1:-5] in types)]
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
    p.add_argument("step", choices=["check", "tools", "base", "merge", "verify", "imatrix", "quantize", "kld", "test",
                                     "upload"])
    p.add_argument("--adapter", action="append", default=[],
                   help="local folder or hf://user/repo/subfolder; repeat to stack adapters")
    p.add_argument("--name", default=NAME, help="release name, e.g. Quill-v2-abliterated")
    p.add_argument("--types", nargs="+", default=QUANTS)
    p.add_argument("--gguf", help="test / imatrix: GGUF file to load; quantize: source instead of <name>-BF16; "
                                  "kld: reference model instead of <name>-BF16")
    p.add_argument("--imatrix", help="quantize: importance matrix (default ggml-org's, for the base model); "
                                     "imatrix: output file")
    p.add_argument("--calib", help="imatrix: calibration text; kld: held-out text")
    p.add_argument("--chunks", default="400", help="imatrix / kld: number of 512-token chunks (pass it for kld; "
                                                     "400 is sized for imatrix)")
    p.add_argument("--gguf-repo")
    p.add_argument("--lora-repo")
    p.add_argument("--public", action="store_true", help="upload: create new repos as public (default private)")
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
    elif a.step == "imatrix":
        make_imatrix(a.gguf or os.path.join(out_dir(a.name), f"{a.name}-Q8_0.gguf"), a.calib,
                     a.imatrix or os.path.join(out_dir(a.name), f"{a.name}-imatrix.gguf"), a.chunks)
    elif a.step == "quantize":
        quantize(a.types, a.name, a.imatrix, a.gguf)
    elif a.step == "kld":
        kld(a.name, a.calib, a.chunks, a.gguf, a.types if a.types != QUANTS else None)
    elif a.step == "test":
        smoke_test(a.gguf or os.path.join(out_dir(a.name), f"{a.name}-Q4_K_M.gguf"))
    else:
        upload(a.gguf_repo, a.lora_repo, fetch_adapter(a.adapter[0]) if a.adapter else None, a.card, a.name, a.public,
               a.types if a.types != QUANTS else None)


if __name__ == "__main__":
    main()
