---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
library_name: peft
pipeline_tag: text-generation
language:
- en
datasets:
- jondurbin/gutenberg-dpo-v0.1
- nbeerbower/gutenberg2-dpo
- euclaise/WritingPrompts_curated
- allenai/tulu-3-sft-personas-instruction-following
- HuggingFaceTB/smoltalk
- HuggingFaceH4/ultrachat_200k
tags:
- creative-writing
- instruction-following
- conversational
- lora
- unsloth
- gguf
---

# Quill v2

Quill v2 is a LoRA fine-tune of [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B parameters, 3.4B active) aimed at three things: better fiction, more natural conversation, and closer instruction following. It was trained on Kaggle's free 2x T4 GPUs.

Code, configs and eval prompts: [github.com/ProbAlex/Quill-Model](https://github.com/ProbAlex/Quill-Model)

<!-- Fill in after the release: date, steps trained, link to the abliterated variant if released. -->

## Files

| Repo | Contents |
|---|---|
| `leafyalex/Quill-v2-LoRA` | The adapter (`adapter_model.safetensors`, `adapter_config.json`) and tokenizer files. Load it on top of the base model. |
| `leafyalex/Quill-v2-GGUF` | The adapter merged into the base and quantized for llama.cpp, plus the base model's vision projector (`mmproj`). |

GGUF sizes, smallest to largest (fill in after quantizing):

| Quant | Size | Notes |
|---|---|---|
| IQ1_S, IQ1_M | | Lowest quality. Only for very small machines. |
| IQ2_XXS to IQ2_M, Q2_K | | |
| IQ3_XXS to IQ3_M, Q3_K_S to Q3_K_L | | |
| IQ4_XS, IQ4_NL, Q4_0, Q4_K_S, Q4_K_M, MXFP4_MOE | | Q4_K_M is the usual choice. |
| Q5_K_S, Q5_K_M, Q6_K | | |
| Q8_0 | | Close to the BF16 merge. |
| BF16 | | The unquantized merge, in two parts. |

The importance matrix used for the IQ quants is the one ggml-org computed on the base model ([ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)). It was not recomputed on Quill.

## How to run it

With llama.cpp (a build that supports `inkling2_loop`):

```bash
llama-server -m Quill-v2-Q4_K_M.gguf --mmproj mmproj-Inkling-2-Mini-BF16.gguf \
  --jinja --chat-template-kwargs '{"reasoning_effort": "none"}' -c 16384
```

Quill was trained with reasoning effort set to `none`. Higher effort settings still work, but the fine-tune has not seen them, so writing quality may drift back toward the base model.

With the adapter in Python (Unsloth):

```python
from unsloth import FastModel
model, tokenizer = FastModel.from_pretrained("leafyalex/Quill-v2-LoRA", load_in_4bit=True)
```

## Training

QLoRA on the 4-bit base: rank 8, alpha 8, attention and MoE expert layers, learning rate 2e-5, 2048-token examples, loss on the model's replies only. Full settings are in `configs/sft_v1.yaml` in the GitHub repo.

| Source | Purpose | Rows |
|---|---|---|
| Gutenberg DPO v0.1 and Gutenberg2 DPO, human-written side only | Fiction | 213 chapters, each used twice |
| WritingPrompts curated, comment score 50 or more | Fiction | 500 |
| Tulu 3 personas instruction following | Rule following | 1,200 |
| SmolTalk smol-constraints | Rule following | 800 |
| SmolTalk smol-magpie-ultra (writing, editing, advice, role-play, brainstorming) | Conversation | 600 |
| SmolTalk everyday-conversations | Conversation | 600 |
| UltraChat 200k | Conversation | 600 |

## Evaluation

34 fixed prompts in `evals/prompts.jsonl`: 12 writing, 8 conversation and 14 rule-following prompts with automatic checks. Base and Quill answers are in `evals/results/`.

<!-- Paste the table from `python src/evaluate.py score ...` here. -->

## Limitations

Quill inherits the base model's limits: it can state wrong facts with confidence, and its knowledge stops at the base model's training cutoff. The fine-tune was small (about 1,200 steps), so expect a shift in style and instruction following, not new knowledge. Vision was not trained; image input behaves like the base model. Read the [base model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) for its full list of risks.

## License and credits

Apache-2.0, like the base model. Use is also subject to the [Thinking Machines Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/). Training data licenses are listed in `data/DATASETS.md` in the GitHub repo: the Gutenberg DPO data is CC-BY-4.0 (Jon Durbin), WritingPrompts curated is MIT (euclaise), and the Tulu 3 data is ODC-BY (Allen Institute for AI). Two SmolTalk subsets were generated with Llama 3.1. Trained with [Unsloth](https://github.com/unslothai/unsloth); quantized with [llama.cpp](https://github.com/ggml-org/llama.cpp).
