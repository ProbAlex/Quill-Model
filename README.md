# Quill

Quill is a fine-tune of [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines, Apache-2.0) that aims to write better stories, hold a more natural conversation, and follow instructions more closely. It is trained with QLoRA on Kaggle's free 2x T4 GPUs and released as a LoRA adapter and as GGUF files for llama.cpp at every common quant size.

Status: the pipeline is built and unit tested, but nothing has been trained yet.

## Layout

```
README.md          goal, setup, results
LICENSE            Apache-2.0 for this repo's code
LICENSES/          LGPL-3.0 and GPL-3.0 texts for the Unsloth-derived files
NOTICE             credits and license exceptions
requirements.txt   pinned training libraries
notebooks/         Kaggle notebook: installs, clones this repo, runs src/train.py
configs/           smoke.yaml (10-step test) and sft_v1.yaml (the real run)
data/              DATASETS.md (sources, licenses) and samples/ (shareable rows)
src/               prepare_data.py, train.py, evaluate.py, export.py
evals/             prompts.jsonl (fixed test set) and results/ (base vs tuned)
model_card/        README.md copied to Hugging Face
tests/             converter, config and eval-check tests
```

## What you need

| Key | Where it goes | Used for |
|---|---|---|
| Hugging Face token with write access | Kaggle notebook secret `HF_TOKEN`, and `hf auth login` on the export machine | Checkpoints, resume, and publishing the LoRA and GGUF repos |
| Kaggle account with phone verification | kaggle.com settings | Kaggle only allows GPUs and internet access after phone verification |
| Kaggle API token (optional) | `~/.kaggle/kaggle.json` | Pushing the notebook and pulling outputs from the command line |
| GitHub | `gh auth login` | Already set up for this repo |

## Workflow

1. Run the tests locally: `pip install pytest pyyaml && pytest -q`.
2. Dry-run the data on your own machine. This needs no GPU and takes about a minute:
   `python src/prepare_data.py --config configs/sft_v1.yaml`
3. Upload `notebooks/quill_kaggle_finetune.ipynb` to Kaggle, attach the `HF_TOKEN` secret, and run it with `configs/smoke.yaml`. It trains 10 steps at a deliberately high learning rate and uploads the adapter to `<your-hf-user>/quill-mini-scratch/smoke`. Note the seconds per step and peak GPU memory it prints.
4. Run the whole export chain on the smoke adapter before spending a real session (see "Export risk" below). This needs about 130 GB of disk:
   ```
   A=hf://<your-hf-user>/quill-mini-scratch/smoke
   python src/export.py check --adapter $A
   python src/export.py tools && python src/export.py base
   python src/export.py merge --adapter $A
   python src/export.py verify --adapter $A
   python src/export.py quantize --types Q4_K_M && python src/export.py test
   ```
   `verify` must print OK. Delete `~/quill-export/gguf/` afterwards.
5. Run `configs/sft_v1.yaml` with Save Version > Save & Run All. It takes one or two sessions. When a session stops, run the same version again and it resumes from the last checkpoint. Set `GIT_REF` to a commit SHA first, because resume refuses to continue if the code changed.
6. In a new session, set `RUN_EVAL = True`, run notebook sections 1 to 3 and 5 (skip training). It downloads the final adapter and answers `evals/prompts.jsonl` with the base and tuned model. Commit the output to `evals/results/sft_v1/`.
7. Export on a machine with about 400 GB free disk. RAM matters little, because llama.cpp streams from disk:
   ```
   python src/export.py merge --adapter hf://<your-hf-user>/quill-mini-scratch/final
   python src/export.py verify --adapter hf://<your-hf-user>/quill-mini-scratch/final
   python src/export.py quantize
   python src/export.py test
   python src/export.py upload --adapter hf://<your-hf-user>/quill-mini-scratch/final \
       --lora-repo <your-hf-user>/Quill-Mini-LoRA --gguf-repo <your-hf-user>/Quill-Mini-GGUF
   ```

## Export risk

Inkling 2 Mini stores its 128 experts per layer as fused 3D tensors, and the official weights are NVFP4. Unsloth trains LoRA on those experts when `finetune_mlp_modules` is true. llama.cpp's LoRA converter expects ordinary 2D layers, so it may refuse the expert part of the adapter. `export.py check` prints what the adapter contains, and `export.py verify` fails if the merged GGUF has no changed expert tensors. `verify` cannot tell whether a delta landed on the wrong rows of the interleaved gate/up tensor; a per-expert check against `B @ A * alpha / r` can be added once the smoke adapter shows the real tensor layout. If the merge fails on the smoke adapter, there are two ways forward: train with `finetune_mlp_modules: false` (attention only, cheaper but weaker), or write a merge that applies the expert deltas directly to the BF16 GGUF.

No BF16 safetensors of the base exist, and merging in 16-bit would need about 60 GB of RAM, so the plan has no 16-bit safetensors release. The GGUF repo includes a BF16 GGUF instead. `upload` splits any file over 45 GB with `llama-gguf-split`, so the 52 GB BF16 merge goes up in two parts.

## Hugging Face layout

```
<your-hf-user>/
  quill-mini-scratch/   private: checkpoints, smoke/ and final/ adapters
  Quill-Mini-LoRA/      public: adapter, tokenizer, model card, LICENSE
  Quill-Mini-GGUF/      public: BF16 and Q8_0 down to IQ1_S, mmproj, model card
```

## Training budget

v1 has 4,226 examples, or 1,057 optimizer steps. Unsloth measured about 28 seconds per step on 2x T4 at 1024 tokens; Quill uses 2048, so expect 30 to 45 seconds. That is 9 to 13 hours, which fits in one or two of Kaggle's 12-hour sessions. Kaggle gives about 30 GPU hours a week.

## Roadmap

1. v1 SFT (this config).
2. More fiction: split long Gutenberg chapters into scenes, or run DPO on all 1,211 Gutenberg pairs (see `data/DATASETS.md`).
3. Ablation step, to be decided.
4. Release LoRA and GGUFs.

## Results

None yet. `evals/results/` will hold base vs tuned answers and the scores from `python src/evaluate.py score`.

## License

The code is Apache-2.0. `notebooks/quill_kaggle_finetune.ipynb` and `src/train.py` are adapted from Unsloth's LGPL-3.0 notebook and stay under LGPL-3.0. See `NOTICE` for details and credits.
