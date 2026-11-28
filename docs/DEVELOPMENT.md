# Development guide

How to run each part of the Quill pipeline yourself. The [README](../README.md) describes what Quill is and how it was made; this file covers the mechanics.

## Accounts and tokens

| Token | Where the scripts look for it | Used for |
|---|---|---|
| Hugging Face (write) | `~/.cache/huggingface/token` (from `hf auth login`), or the Kaggle notebook secret `HF_TOKEN` | checkpoints, resuming, adapters, releases, benchmark results |
| Kaggle API | `~/.kaggle/access_token` | `src/kaggle_run.py` pushes notebooks and downloads their output |
| GitHub | `gh auth login` | pushing this repository |

Keep tokens out of the repository; `.env` is git-ignored, and `kaggle_run.py` refuses to push any file that looks like it holds a token. Kaggle only lets a notebook read a secret after you attach it in the web UI (Add-ons > Secrets). Until then, `python src/kaggle_run.py token` uploads your local Hugging Face token as a private Kaggle dataset that the notebooks read instead; delete that dataset and rotate the token once you switch to the secret.

## Training on Kaggle

`src/kaggle_run.py <stage>` takes `notebooks/quill_kaggle_finetune.ipynb`, fills in the stage, embeds the current `src/`, `configs/` and `evals/prompts.jsonl`, and pushes it as the private notebook `<you>/quill-v2` on 2x T4. Each Kaggle version carries its own copy of the code, so a resumed run never mixes code versions. With `--wait` it polls until the run ends and downloads the log and outputs to `~/quill-runs/`.

| Stage | Config | What it does |
|---|---|---|
| `check` | | reports whether the token is visible, without a GPU |
| `smoke` | `smoke.yaml` | 10 training steps and a generation test, under an hour |
| `train` | `sft_v1.yaml` | the real run; checkpoints every 50 steps to the scratch repo and resumes from there |
| `eval` | `sft_v1.yaml` | base vs tuned answers to `evals/prompts.jsonl` |
| `abliterate-smoke`, `abliterate` | `abliterate*.yaml` | experimental refusal removal (see below) |
| `bench` | | benchmarks; see "Benchmarks" |

Kaggle gives about 30 GPU hours a week, reset at 00:00 UTC on Saturdays. In our runs a second GPU notebook waited in Kaggle's queue until the first one finished. A session that reaches the configured `max_hours` saves and stops; pushing the same stage again resumes from the last checkpoint. Changing the data, the code or the hyperparameters after the first checkpoint makes resuming refuse to continue, so start a new scratch repo or run name instead.

Measured in the smoke run (Unsloth 2026.11.12, transformers 5.24.0, torch 2.11): the 4-bit model takes 7.3 GB on one T4 and 6.9 GB on the other, peak memory is 13.45 GB of the 14 GB usable per card, and layers 6 to 17 run three passes per token. The full run took about 28 to 31 seconds per optimizer step.

## Building the GGUF files

The export needs a Linux machine with about 400 GB of free disk. 16 GB of RAM is enough because llama.cpp streams from disk and the expert merge works one expert at a time. A GPU is optional and speeds up the importance matrix and the KL-divergence measurements. `docker/export.Dockerfile` is a small image with the build tools if you would rather not install them on the host.

```sh
S=hf://<you>/<scratch-repo>
python src/export.py tools          # builds llama.cpp at the pinned commit and a Python venv
python src/export.py base           # BF16 base GGUF, vision projector and base importance matrix
python src/export.py check   --adapter $S/final
python src/export.py merge   --adapter $S/final
python src/export.py verify  --adapter $S/final      # must print OK
python src/export.py quantize --types Q8_0
python src/calibration.py --config configs/sft_v1.yaml --tokenizer <tokenizer dir> --out calib/
python src/export.py imatrix --calib calib/calibration.txt --chunks 200
python src/export.py quantize --imatrix <work>/gguf/Quill-v2/Quill-v2-imatrix.gguf
python src/export.py kld --calib calib/wiki.test.raw --chunks 50 --types Q8_0 Q4_K_M IQ2_M
python src/export.py test
```

Environment variables: `QUILL_EXPORT_DIR` sets the work folder (default `~/quill-export`), `QUILL_THREADS` the thread count, `QUILL_LLAMA_BIN` points at another llama.cpp build such as a CUDA one, and `QUILL_GPU_ARGS` adds flags to `llama-imatrix` and `llama-perplexity` (for example `-ngl 99 --n-cpu-moe 99` keeps the experts in RAM and the rest on the GPU).

`export.py upload` creates the Hugging Face repos as private unless `--public` is given, and `--types` limits which quantizations go up (a free account has 100 GB of private storage). Files over 45 GB are split with `llama-gguf-split`.

### How the expert LoRA reaches the GGUF

Inkling 2 Mini stores its 128 experts per layer as fused 3D tensors. Unsloth trains LoRA on them through PEFT's `target_parameters`, which saves each expert tensor's LoRA as one 2D pair: `lora_A` is `[r*128, in]` and `lora_B` is `[out, r*128]`. llama.cpp's LoRA converter has no mapping for these, so `export.py merge` works in two parts:

1. It strips the expert tensors from a copy of the adapter, converts the attention LoRA with llama.cpp, and merges it into the BF16 base GGUF with `llama-export-lora`.
2. It adds each expert's delta, `B_e @ A_e * alpha / r`, straight into `ffn_gate_up_exps` and `ffn_down_exps` of the merged GGUF, in place. Both tensors have the same layout in the GGUF as in transformers, so no transposes are involved.

`export.py verify` compares sampled experts in three layers against the adapter math, value by value. It was tested on a real adapter's tensors against PEFT's own `get_delta_weight` formula, and on a synthetic GGUF with a deliberately transposed delta, which it caught.

There are no BF16 safetensors of the base model and a 16-bit merge would need about 60 GB of RAM, so Quill ships as an adapter and as GGUF files, including a BF16 GGUF.

## Benchmarks

`src/bench_kaggle.py` runs the ten benchmark suites against one GGUF on Kaggle's two T4s, using a CUDA build of llama-server that it compiles once and caches in the scratch repo. Push it with:

```sh
python src/kaggle_run.py bench --bench-args "--label base --gguf bench-gguf/Inkling-2-Mini-Q4_K_M.gguf"
python src/kaggle_run.py bench --bench-args "--label quill --gguf bench-gguf/Quill-v2-cmp-Q4_K_M.gguf"
```

The GGUF path is inside the scratch repo. `--suites` picks a subset and `--limit N` runs a quick speed test. Results upload to the scratch repo under `bench-results/<label>/` after every suite, so a session that stops early resumes where it left off. Each benchmark is pinned to a dataset revision and scored with its own published code; the list and the pins are at the top of the script.

The server tries 24 parallel slots first, then 16, then 12, and keeps the first count that fits in the two cards' memory. The KV cache is 8-bit (`q8_0`). The chosen count, the KV type and the full server command go into `meta.json`. A resumed session reads them from there, and `--slots N` pins the count, which keeps the second model on the first model's settings. The suites run with the four that test Quill's training (IFEval, IFBench, MT-Bench, EQ-Bench) first and MMLU-Pro last.

In our measurements two T4s produced about 28 to 35 tokens per second at 12 slots, and one model's full run is about two million tokens, so both models do not fit in one week's quota. `--mmlupro-per-subject` shrinks MMLU-Pro, the largest suite. The sample is nested: each subject's questions are shuffled with a fixed seed and the first N are taken, so the 50-per-subject questions are the first half of the 100-per-subject ones. Rerunning with a larger number answers only the new questions and keeps the smaller sample's results as `mmlupro-<n>.json(l)`, and the report shows both. Quill v2 was benchmarked this way over two weeks:

```sh
# week 1: everything except GPQA, MMLU-Pro at 50 per subject
python src/kaggle_run.py bench --bench-args "--label base --gguf bench-gguf/Inkling-2-Mini-Q4_K_M.gguf \
    --suites ifeval ifbench mtbench eqbench humaneval mbpp gsm8k math500 mmlupro --mmlupro-per-subject 50"
python src/kaggle_run.py bench --bench-args "--label quill --gguf bench-gguf/Quill-v2-cmp-Q4_K_M.gguf --slots <base's> \
    --suites ifeval ifbench mtbench eqbench humaneval mbpp gsm8k math500 mmlupro --mmlupro-per-subject 50"
# week 2: GPQA Diamond and the other 50 MMLU-Pro questions per subject, for each label
python src/kaggle_run.py bench --bench-args "--label base --gguf bench-gguf/Inkling-2-Mini-Q4_K_M.gguf --suites gpqa mmlupro"
```

Both models use a chat template that opens the answer channel at thinking effort 0. With the stock template the base model writes hidden reasoning first even at effort 0, which would turn every comparison into a comparison of reasoning budgets.

Then, locally:

```sh
python src/bench_report.py pull --labels base quill
python src/bench_report.py judge-prep --labels base quill
# judges write evals/bench/judge/out/<task>.txt
python src/bench_report.py report --labels base quill
```

MT-Bench and EQ-Bench Creative Writing need a language-model judge. `judge-prep` writes one task file per answer with the benchmark's own judging prompt, shuffles both models' tasks together, and keeps the mapping back to models in `key.json`, which judges must not read. `report` parses the judgments the way each benchmark does, computes paired bootstrap intervals, and writes `evals/bench/report/results.md`, `results.json` and a chart.

## Abliteration (experimental)

`src/abliterate.py` applies directional ablation (Arditi et al., 2024) to the attention output projections, searching over the source layer of the refusal direction, the window of edited layers and the strength, and saves the winning rank-1 edit as a LoRA. On Inkling 2 Mini it has not worked yet: in a 16-prompt test, refusals stayed at 100% even with the mixture-of-experts outputs ablated as well. One likely reason is Inkling's attention residuals, which read earlier layers through learned queries, so the residual stream is not the plain sum that directional ablation assumes. The Thinking Machines acceptable use policy asks users not to remove the model's safety measures; read it before publishing an abliterated variant.

## Tests

```sh
pip install pytest pyyaml jinja2
pytest tests/
```

The tests cover the dataset converters, the configs, the evaluation checks, the Kaggle notebook builder, the benchmark answer extraction and the benchmark chat template. They need no GPU and no network.
