# Quill

Quill v2 is a fine-tune of [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines, Apache-2.0) that aims to write better stories, hold a more natural conversation, and follow instructions more closely. It is trained with QLoRA on Kaggle's free 2x T4 GPUs, then abliterated (refusal direction removed) in a second Kaggle run, and released as LoRA adapters and as GGUF files for llama.cpp at every common quant size.

Status: the pipeline is built and unit tested. The smoke run has been done on Kaggle (see "Measured on Kaggle"); the real training run has not.

## Layout

```
README.md          goal, setup, results
LICENSE            Apache-2.0 for this repo's code
LICENSES/          LGPL-3.0 and GPL-3.0 texts for the Unsloth-derived files
NOTICE             credits and license exceptions
requirements.txt   pinned training libraries
notebooks/         one Kaggle notebook that runs every stage
configs/           smoke.yaml, sft_v1.yaml (training), abliterate_smoke.yaml, abliterate.yaml
data/              DATASETS.md (sources, licenses) and samples/ (shareable rows)
src/               prepare_data.py, train.py, evaluate.py, abliterate.py, export.py, kaggle_run.py
evals/             prompts.jsonl (fixed test set) and results/ (base vs tuned vs abliterated)
model_card/        README.md copied to Hugging Face
tests/             converter, config, eval-check and reply-parsing tests
```

## Keys

| Key | Where it lives | Used for |
|---|---|---|
| Hugging Face token (write) | `~/.cache/huggingface/token` (from `hf auth login`), `.env`, and the Kaggle notebook secret `HF_TOKEN` | Checkpoints, resume, adapters, releases |
| Kaggle API token | `~/.kaggle/access_token` and `.env` | `src/kaggle_run.py` pushes notebooks and downloads their output |
| GitHub | `gh auth login` | Pushing this repo |

`.env` is git-ignored, and `kaggle_run.py` refuses to push any file that looks like it contains a token. Kaggle only lets a notebook read a secret after you attach it in the web UI: open the `quill-v2` notebook once, go to Add-ons > Secrets, and attach `HF_TOKEN`. `python src/kaggle_run.py check` confirms it worked without using GPU time.

## How a run works

Everything that needs a GPU runs on Kaggle. `src/kaggle_run.py <stage>` takes `notebooks/quill_kaggle_finetune.ipynb`, fills in the stage, embeds the current `src/`, `configs/` and `evals/prompts.jsonl` into it, and pushes it as the private notebook `quill-v2` on 2x T4. Each Kaggle version carries its own copy of the code, so a resumed run can never mix code versions. With `--wait` it polls until the run ends and downloads the log and outputs to `~/quill-runs/`.

| Stage | Config | What it does | GPU time |
|---|---|---|---|
| `check` | | Is the `HF_TOKEN` secret visible? | none |
| `smoke` | `smoke.yaml` | 10 steps, uploads `smoke/`, prints module names, reply format and speed | under 1 h |
| `train` | `sft_v1.yaml` | The real SFT run; checkpoints to Hugging Face and resumes | 2 sessions |
| `abliterate-smoke` | `abliterate_smoke.yaml` | One candidate on the smoke adapter, to test the export | under 1 h |
| `abliterate` | `abliterate.yaml` | Finds the refusal edit on `final/`, saves it as a rank-1 LoRA | one session |
| `eval` | `sft_v1.yaml` | Base, tuned and abliterated answers to `evals/prompts.jsonl` | 1 to 2 h |

A session that hits the 11-hour limit saves and stops. Pushing the same stage again resumes from the last checkpoint on Hugging Face.

The GGUF export runs locally, because it needs about 400 GB of disk and no GPU (see "Export").

## Plan

You have 30 Kaggle GPU hours a week. The quota resets at 00:00 UTC on Saturdays; the next reset is 2026-12-05.

Week 1:
1. `python src/kaggle_run.py check` after attaching the secret.
2. `python src/kaggle_run.py smoke --wait`, then `abliterate-smoke --wait`.
3. Locally, run the whole export chain on both smoke adapters (see "Export"). `verify` must print OK.
4. `python src/kaggle_run.py train`, pushed again when the first session stops.

Week 2:
5. `abliterate`, then `eval`.
6. Export both variants locally and upload them.

## Abliteration

`src/abliterate.py` uses directional ablation (Arditi et al., 2024) on the attention output projections only (`attn.wo_ud`), as the published Inkling 2 Mini abliterations did. It compares Quill's hidden states on harmful and harmless prompts to get a refusal direction, then searches over the layer the direction comes from, the window of layers to edit, and the strength. Each candidate is scored on held-out harmful prompts (refusal rate) and on harmless prompts (KL divergence from the unedited model's first reply token). The winning edit is rank 1, so it is saved as a tiny LoRA computed from the exact BF16 checkpoint weights plus the SFT delta. It then merges into the GGUF with the same llama.cpp path as the fine-tune. Before uploading, the script reloads the saved adapter and checks that it refuses as often as the search did.

The Thinking Machines [acceptable use policy](https://thinkingmachines.ai/model-acceptable-use-policy/) says "Do not attempt to circumvent, disable, or remove measures implemented in the Model Materials", and it covers modified versions. It does not say whether refusals count as such measures. Read it before publishing the abliterated variant.

## Export

On a machine with about 400 GB free disk per variant. 16 GB of RAM is enough: llama.cpp streams from disk, and the expert merge works one expert at a time.

```
S=hf://leafyalex/quill-v2-scratch
python src/export.py tools && python src/export.py base        # once
python src/export.py check  --adapter $S/smoke
python src/export.py merge  --adapter $S/smoke --name smoke-test
python src/export.py verify --adapter $S/smoke --name smoke-test
python src/export.py quantize --types Q4_K_M --name smoke-test && python src/export.py test --name smoke-test
```

Tested on 2026-11-27 with the smoke adapter: merge took 5 minutes and 4.6 GB of RAM, verify passed on every sampled expert, Q4_K_M took 5 minutes, and `test` reproduced the smoke probe's greedy output from Kaggle ("The lighthouse keeper's lantern flickered, casting long shadows across the creaking wooden floorboards...") where the base model writes a different line.

For the release, use `--adapter $S/final` and the default name `Quill-v2`, run `quantize` with no `--types` to build every size, then:

```
python src/export.py upload --adapter $S/final --lora-repo leafyalex/Quill-v2-LoRA --gguf-repo leafyalex/Quill-v2-GGUF
```

The abliterated variant stacks both adapters: `--adapter $S/final --adapter $S/abliteration --name Quill-v2-abliterated`. Each full set of quants is about 350 GB, so upload and delete the first variant's quants before building the second. A shorter list (`--types Q8_0 Q6_K Q5_K_M Q4_K_M IQ4_XS Q3_K_M IQ2_M`) may suit the second variant.

## How the expert LoRA reaches the GGUF

Inkling 2 Mini stores its 128 experts per layer as fused 3D tensors. Unsloth trains LoRA on them through PEFT's `target_parameters`, which saves each expert tensor's LoRA as one 2D pair (`lora_A` is `[r*128, in]`, `lora_B` is `[out, r*128]`). llama.cpp's LoRA converter has no mapping for these, so `export.py merge` works in two parts:

1. It strips the expert tensors from a copy of the adapter, converts the attention LoRA with llama.cpp, and merges it into the BF16 base GGUF with `llama-export-lora`.
2. It adds each expert's delta, `B_e @ A_e * alpha / r`, straight into `ffn_gate_up_exps` and `ffn_down_exps` of the merged GGUF, in place. Both tensors have the same layout in the GGUF as in transformers, so no transposes are involved.

`export.py verify` then compares sampled experts in three layers against the adapter math, value by value. This was tested on the smoke adapter's real tensors against PEFT's own `get_delta_weight` formula, and on a synthetic GGUF where a deliberately transposed delta was caught.

No BF16 safetensors of the base exist, and a 16-bit merge would need about 60 GB of RAM, so there is no 16-bit safetensors release. The GGUF repo includes a BF16 GGUF instead, split by `upload` into parts under 45 GB.

## Hugging Face layout

```
leafyalex/
  quill-v2-scratch/        private: checkpoints, smoke/, final/, abliteration/, evals/
  Quill-v2-LoRA/           SFT adapter, tokenizer, model card, LICENSE
  Quill-v2-GGUF/           BF16 and Q8_0 down to IQ1_S, mmproj, model card
  Quill-v2-abliterated-GGUF/   only if an abliterated variant is made
```

`export.py upload` creates these repos as private. Pass `--public` to create them public, or change the visibility later in the repo settings.

## Training data

4,726 examples, or 1,182 optimizer steps: about 20% human-written fiction (Gutenberg chapters and top-voted WritingPrompts stories), 42% instruction following with checkable constraints, and 38% conversation. Sources and licenses are in [data/DATASETS.md](data/DATASETS.md).

## Measured on Kaggle

From the smoke run on 2026-11-27 (Unsloth 2026.11.12, transformers 5.24.0, torch 2.11):

| | |
|---|---|
| Model placement | 7.3 GB on GPU 0, 6.9 GB on GPU 1 (4-bit) |
| Training speed | 45.3 s per optimizer step (4 examples of up to 2,048 tokens) |
| Peak memory | 13.45 GB of 14.0 GB usable per T4 |
| Generation | 1.6 to 1.8 tokens/s for one prompt; the eval batches 8 at a time |
| Loops | layers 6 to 17 run 3 passes, the rest once |

So the full run of 1,182 steps needs about 15 GPU hours: one 11-hour session and a second of about 5 hours.

The abliteration smoke test (16 prompts, one direction from layer 12, base model) ran end to end, and the saved adapter reproduced the hooks. But refusals stayed at 100%, even when the MoE outputs were ablated too (KL 0.11). So the method does not work yet on this model with that little data. One suspect is Inkling's attention residuals: each layer reads earlier layers through learned queries (`ffn_res_query`, `output_res_query`), so the residual stream is not the plain sum that directional ablation assumes. The full search tries six directions with 256 prompts each, which may be enough; if not, abliteration needs more work before it can ship.

## Results

None yet. `evals/results/` will hold base, tuned and abliterated answers and the scores from `python src/evaluate.py score`.

## License

The code is Apache-2.0. `notebooks/quill_kaggle_finetune.ipynb` and `src/train.py` are adapted from Unsloth's LGPL-3.0 notebook and stay under LGPL-3.0. See `NOTICE` for details and credits.
