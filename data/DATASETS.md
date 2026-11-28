# Datasets

These are the sources used by `configs/sft_v1.yaml` for Quill v2. Licenses were read from each dataset card on 2026-11-27, and each dataset is pinned to the commit listed in the config. Check the card again before adding a source or publishing a new version.

Kept rows come from a local dry run (`python src/prepare_data.py --config configs/sft_v1.yaml`) with the Inkling 2 Mini chat template and a 2048-token limit. Rows longer than the limit are dropped, not cut.

| Dataset | Used for | License | Kept rows | Notes |
|---|---|---|---|---|
| [jondurbin/gutenberg-dpo-v0.1](https://huggingface.co/datasets/jondurbin/gutenberg-dpo-v0.1) | Fiction | CC-BY-4.0 | 157 of 918, used twice | Human-written chapters from public domain Project Gutenberg books. We train on `prompt` to `chosen`. Attribution: Jon Durbin. |
| [nbeerbower/gutenberg2-dpo](https://huggingface.co/datasets/nbeerbower/gutenberg2-dpo) | Fiction | Apache-2.0 | 56 of 293, used twice | Same idea, different books. Attribution: nbeerbower. |
| [euclaise/WritingPrompts_curated](https://huggingface.co/datasets/euclaise/WritingPrompts_curated) | Fiction | MIT | 500 | Human-written Reddit stories with a comment score of 50 or more (about the top quarter). Rows that kept the original tokenizer's spacing (`do n't`) are dropped. Attribution: euclaise. |
| [allenai/tulu-3-sft-personas-instruction-following](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) | Rule following | ODC-BY | 1,200 | Prompts with checkable constraints (word limits, banned words, formats). Synthetic; see the card for how it was generated. Attribution: Allen Institute for AI. |
| [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk), `smol-constraints` | Rule following | Apache-2.0 | 800 | |
| [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk), `smol-magpie-ultra` | Conversation | Apache-2.0 | 600 | Three-turn chats rated good or excellent, limited to creative writing, editing, advice, role-play and brainstorming. Generated with Llama 3.1 405B Instruct (see below). |
| [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk), `everyday-conversations` | Conversation | See card | 600 | Comes from [everyday-conversations-llama3.1-2k](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k), also generated with Llama 3.1. |
| [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), `train_sft` | Conversation | MIT | 600 | Multi-turn chats generated with ChatGPT. |

The total is 4,726 training examples, or 1,182 optimizer steps at `grad_accum: 4`. Fiction is 926 rows (about 20%), rule following 2,000 (42%) and conversation 1,800 (38%).

## Llama 3.1 outputs

`smol-magpie-ultra` and `everyday-conversations` were generated with Llama 3.1. The datasets themselves are tagged Apache-2.0, but the Llama 3.1 license asks that a model trained on Llama outputs and then distributed include "Llama" at the start of its name. Whether that binds people who only use a third party's dataset is not settled. If you want to avoid the question, replace these two subsets with human-written conversation such as [OpenAssistant/oasst_top1_2023-08-25](https://huggingface.co/datasets/OpenAssistant/oasst_top1_2023-08-25) (Apache-2.0).

## Considered and left out

| Dataset | Reason |
|---|---|
| [mlabonne/FineTome-100k](https://huggingface.co/datasets/mlabonne/FineTome-100k) | The card states no license. Replaced by `smol-magpie-ultra`. |
| [euclaise/writingprompts](https://huggingface.co/datasets/euclaise/writingprompts) | 252 of 300 sampled stories carry the original tokenizer's spacing. The curated version above is clean. |
| [Gryphe/ChatGPT-4o-Writing-Prompts](https://huggingface.co/datasets/Gryphe/ChatGPT-4o-Writing-Prompts), [Gryphe/Opus-WritingPrompts](https://huggingface.co/datasets/Gryphe/Opus-WritingPrompts) | License listed as unknown. |
| Claude- and GPT-written fiction sets | Quill is meant to sound less like an assistant, so the fiction is human-written. |

## Abliteration prompts

`src/abliterate.py` reads [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors) and [mlabonne/harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca) to find the refusal direction. They are not used for training and are not redistributed here.

## Growing the fiction later

1. Split long Gutenberg chapters into scenes at paragraph breaks, with a prompt that asks to continue the story.
2. Run a DPO stage on all 1,211 Gutenberg pairs. The `rejected` side is model-written prose, which is what Quill should learn to avoid.
3. Raise `max_seq_length` to 4096, if the smoke run shows enough free memory on the T4s.

## samples/

Five converted rows from each dataset whose license allows sharing (`shareable: true` in the config). Each row keeps the license of its source dataset.
