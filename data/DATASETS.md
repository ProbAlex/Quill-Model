# Datasets

These are the sources used by `configs/sft_v1.yaml`. Licenses were read from each dataset card on 2026-11-27. Check the card again before adding a source or publishing a new version, since cards change.

Kept rows come from a local dry run (`python src/prepare_data.py --config configs/sft_v1.yaml`) with the Inkling 2 Mini chat template and a 2048-token limit. Rows longer than the limit are dropped, not cut.

| Dataset | Used for | License | Kept rows | Notes |
|---|---|---|---|---|
| [jondurbin/gutenberg-dpo-v0.1](https://huggingface.co/datasets/jondurbin/gutenberg-dpo-v0.1) | Writing | CC-BY-4.0 | 157 of 918, used twice | Human-written chapters from public domain Project Gutenberg books. We train on `prompt` to `chosen`. Attribution: Jon Durbin. |
| [nbeerbower/gutenberg2-dpo](https://huggingface.co/datasets/nbeerbower/gutenberg2-dpo) | Writing | Apache-2.0 | 56 of 293, used twice | Same idea, different books. Attribution: nbeerbower. |
| [allenai/tulu-3-sft-personas-instruction-following](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) | Rule following | ODC-BY | 1,200 | Prompts with checkable constraints (word limits, banned words, formats). Synthetic; see the card for how it was generated. Attribution: Allen Institute for AI. |
| [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk), `smol-constraints` | Rule following | Apache-2.0 | 800 | The card lists this subset under Apache-2.0. |
| [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk), `everyday-conversations` | Conversation | Check the card | 600 | The card gives Apache-2.0 for its new subsets and points to the original source for the rest. Confirm this subset before publishing samples from it. |
| [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), `train_sft` | Conversation | MIT | 800 | Multi-turn chats generated with ChatGPT. |
| [mlabonne/FineTome-100k](https://huggingface.co/datasets/mlabonne/FineTome-100k) | General | Not stated | 400 | Small general slice so other skills do not drift. The card states no license. Replace it before a public release if that matters to you. |

The total is 4,226 training examples, or 1,057 optimizer steps at `grad_accum: 4`.

## Considered and left out

| Dataset | Reason |
|---|---|
| [euclaise/writingprompts](https://huggingface.co/datasets/euclaise/writingprompts) | 252 of 300 sampled stories still carry the original tokenizer's spacing (`do n't`, `word ,`). The model would learn it. |
| [Gryphe/ChatGPT-4o-Writing-Prompts](https://huggingface.co/datasets/Gryphe/ChatGPT-4o-Writing-Prompts) | License is listed as unknown. |

## Writing data is the weak spot

Only 213 Gutenberg chapters fit in 2048 tokens, so fiction is about 10% of v1 even with each chapter used twice. Ways to grow it for v2:

1. Split long chapters into scenes at paragraph breaks, with a prompt that asks to continue the story.
2. Run a DPO stage on all 1,211 Gutenberg pairs. The `rejected` side is model-written prose, which is exactly what Quill should learn to avoid.
3. Raise `max_seq_length` to 4096, if the smoke run shows enough free memory on the T4s.

## samples/

Five converted rows from each dataset whose license allows sharing (`shareable: true` in the config). Each row keeps the license of its source dataset.
