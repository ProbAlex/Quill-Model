# Quill

Quill is a fine-tune of [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), a 26.4B-parameter mixture-of-experts language model with 3.4B active parameters, trained to write better fiction, hold a more natural conversation and follow explicit instructions more closely. It was trained on Kaggle's free pair of NVIDIA T4 GPUs and converted to GGUF on a home server, so it runs locally in llama.cpp and the tools built on it.

This repository has everything needed to reproduce it: data preparation, training, the GGUF conversion, the benchmark harness, every raw benchmark output, and the technical report.

Status, November 29, 2026: Quill v2 is trained and converted to GGUF. Both models have finished this week's benchmarks, and the judged benchmarks are scored. Quill v2 scores below its base model on most of them; see Results. **The benchmark results are partial until the week of December 5.** Full runs for both models take about 23 GPU hours, and after training and speed tests about 19 of Kaggle's 30 weekly hours were left, so this week's runs leave out two things:

- MMLU-Pro gets 50 questions per subject (700 in total) instead of 100 (1,400).
- GPQA Diamond does not run.

Both models run these in the week of December 5, after the quota resets, with the same settings. The 100-per-subject MMLU-Pro sample starts with the same 50 questions, so the second run only answers the other 50. The final report keeps both MMLU-Pro results, the 50-question sample and the full 100. The model repositories open when the results are in.

| | |
|---|---|
| Model files (GGUF) | [leafyalex/Quill-v2-GGUF](https://huggingface.co/leafyalex/Quill-v2-GGUF) |
| LoRA adapter | [leafyalex/Quill-v2-LoRA](https://huggingface.co/leafyalex/Quill-v2-LoRA) |
| Technical report | [paper/quill-v2.tex](paper/quill-v2.tex) (PDF with the release) |
| Author | Alexander Dial |

## Results

Quill and the base model were compared on ten established benchmarks, each with its published prompts and scoring, at the same 4-bit quantization (Q4_K_M) in the same llama.cpp build. Changes come with 95% confidence intervals from a paired bootstrap over items.

| Skill | Benchmark | Items | Base | Quill | Change (95% CI) |
|---|---|---|---|---|---|
| Instruction following | IFEval (prompt-level strict) | 541 | 72.3 | 72.6 | +0.4 [−3.5, +4.3] |
| | IFEval (instruction-level loose) | 541 | 83.0 | 82.9 | −0.1 |
| | IFBench (prompt-level loose) | 300 | 28.0 | 23.7 | −4.3 [−9.0, +0.3] |
| Creative writing | EQ-Bench Creative Writing v3 (0-100) | 96 | 50.5 | 34.8 | **−15.7** [−18.6, −12.8] |
| Conversation | MT-Bench (1-10) | 80 | 6.6 | 5.9 | **−0.7** [−1.1, −0.3] |
| Coding | HumanEval+ (pass@1) | 164 | 87.8 | 79.9 | **−7.9** [−12.8, −3.0] |
| | MBPP+ (pass@1) | 378 | 76.7 | 70.6 | **−6.1** [−9.8, −2.6] |
| Math | GSM8K | 1,319 | 96.1 | 93.9 | **−2.2** [−3.3, −1.1] |
| | MATH-500 | 500 | 93.2 | 81.6 | **−11.6** [−15.2, −8.2] |
| Knowledge | MMLU-Pro (50 per subject, partial) | 700 | 74.4 | 70.1 | **−4.3** [−7.3, −1.4] |
| | MMLU-Pro (100 per subject) | 1,400 | week of Dec 5 | week of Dec 5 | |
| | GPQA Diamond | 198 | week of Dec 5 | week of Dec 5 | |

Scores are percentages unless marked. Changes are Quill minus base, with a 95% paired-bootstrap interval; bold marks a change whose interval excludes zero. Both models ran at Q4_K_M with thinking effort 0, on 2x T4 with 24 parallel requests and an 8-bit KV cache.

Quill v2 did not improve on its base model. It matches the base model on IFEval, is slightly behind on IFBench, and scores lower on everything else, including creative writing and conversation, the two skills it was trained for. In EQ-Bench, 39 of Quill's 96 stories ran to the 4,096-token limit, most of them repeating the same passage at the end, against 15 for the base model. The stories that finished on their own also scored lower (40.1 against 53.8 on the 54 prompts where neither model hit the limit). The training data had no math or code, which fits the drops there.

EQ-Bench and MT-Bench are scored by a language-model judge by design. Ours was Claude Haiku 5.5, reading one answer at a time without knowing which model wrote it. Because those benchmarks' leaderboards use other judges, our numbers compare Quill with its base model and not with the leaderboards. Every prompt, answer and score is in [evals/bench/](evals/bench/).

## Running Quill

The GGUF repository has 24 quantizations, from Q8_0 (28 GB) down to IQ1_S, plus the base model's vision projector. Q4_K_M (17.5 GB) is a good default. Because only 3.4B parameters are active per token, Quill runs at usable speed with the experts in system RAM and the rest on a modest GPU, or entirely on a CPU.

With llama.cpp:

```sh
llama-server -hf leafyalex/Quill-v2-GGUF:Q4_K_M --jinja \
    --chat-template-kwargs '{"reasoning_effort": "none"}'
```

Quill was trained with Inkling's thinking effort set to 0, so it answers directly. Setting `reasoning_effort` to `none` reproduces that. Higher effort levels still work but were not part of the training.

To use the adapter with the original model in Python, load [leafyalex/Quill-v2-LoRA](https://huggingface.co/leafyalex/Quill-v2-LoRA) with PEFT on top of `thinkingmachines/Inkling-2-Mini`.

## How it was made

### Data

4,726 examples from seven public datasets, about 20% fiction, 42% instruction following and 38% conversation. The fiction is human-written: chapters from Project Gutenberg novels and top-voted stories from Reddit's WritingPrompts. Conversations come from the human-written OpenAssistant dataset and UltraChat, and the instruction-following data from the Tulu 3 persona set and SmolTalk's constraint subset. No Llama-generated data was used. Sources, licenses and pinned revisions are in [data/DATASETS.md](data/DATASETS.md).

### Training

QLoRA through Unsloth, rank 8, on the attention projections, the attention output gate and both fused expert tensors in every layer (all 128 experts), with the loss on the model's replies only. One epoch of 1,182 steps at a learning rate of 2e-5 took 9 hours 45 minutes on two T4 GPUs, with the base model loaded in 4 bits and split across both cards. Training loss fell from 1.50 over the first 50 steps to 1.29 over the last 50 (1.34 on average). Every step's loss, gradient norm and learning rate is in [evals/training/quill-v2-loss.csv](evals/training/quill-v2-loss.csv), and the configuration is [configs/sft_v1.yaml](configs/sft_v1.yaml).

### Converting expert LoRA to GGUF

llama.cpp can convert and merge LoRA for ordinary layers, but it has no path for LoRA trained on fused expert tensors, which is how PEFT and Unsloth train mixture-of-experts models. [src/export.py](src/export.py) handles that in two stages. It merges the attention LoRA with llama.cpp's own tools, then adds each expert's update, `B_e @ A_e * alpha / r`, directly into the expert tensors of the merged GGUF, one expert at a time so it needs under 5 GB of RAM. A verification step reads sampled experts back from both files and checks that the change matches the adapter value by value. Both the indexing and the check were tested against PEFT's own merge formula and against a deliberately corrupted file.

### Quantization

The low-bit quantizations use an importance matrix computed on Quill itself, from calibration text that mixes Quill-style conversations in Inkling's chat format with general English. Each quantization's KL divergence from the BF16 model shows what each size gives up. Measured on 20 chunks of 512 tokens of WikiText-2 test text:

| Quantization | Size (GB) | Mean KL divergence | Same top token as BF16 | Perplexity |
|---|---|---|---|---|
| BF16 | 52.2 | 0 | 100% | 7.752 |
| Q8_0 | 27.82 | 0.0025 | 97.6% | 7.752 |
| Q6_K | 23.49 | 0.0037 | 97.4% | 7.756 |
| Q5_K_M | 19.91 | 0.0062 | 96.3% | 7.780 |
| Q4_K_M | 17.48 | 0.0129 | 94.7% | 7.812 |
| IQ4_XS | 14.38 | 0.0173 | 94.3% | 7.824 |
| Q3_K_M | 13.72 | 0.0293 | 92.5% | 7.943 |
| IQ3_XXS | 11.75 | 0.0618 | 89.4% | 8.073 |
| Q2_K | 10.86 | 0.1008 | 86.4% | 8.453 |
| IQ2_M | 10.73 | 0.1918 | 79.4% | 9.263 |
| IQ2_XXS | 9.60 | 0.2107 | 80.3% | 9.457 |
| IQ1_M | 8.95 | 0.3103 | 75.7% | 10.413 |
| IQ1_S | 8.56 | 0.3752 | 73.1% | 11.022 |

At the four smallest sizes, Quill's own importance matrix gave 2 to 4% lower KL divergence than the base model's matrix. That difference is within one to two standard errors. The full table, with the 99th-percentile KL divergence and both importance matrices, and the raw llama.cpp logs are in [evals/kld/](evals/kld/).

## Reproducing it

Training and benchmarks run on Kaggle (free 2x T4, about 30 GPU hours a week); the GGUF build needs a Linux machine with about 400 GB of disk and no GPU, although a GPU speeds up the importance matrix.

```sh
pip install -r requirements.txt
python src/kaggle_run.py train                      # fine-tune on Kaggle; resumes across sessions
python src/export.py tools && python src/export.py base
python src/export.py merge  --adapter hf://<you>/<scratch-repo>/final
python src/export.py verify --adapter hf://<you>/<scratch-repo>/final
python src/export.py quantize
python src/kaggle_run.py bench --bench-args "--label quill --gguf <path-to-Q4_K_M>"
python src/bench_report.py report
```

[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) covers the details: tokens, Kaggle stages and quotas, resuming, the export steps and the judging workflow. The unit tests run with `pytest tests/`.

## Repository layout

```
src/            data preparation, training, export, benchmarks and the Kaggle driver
configs/        training configurations (sft_v1.yaml is Quill v2)
notebooks/      the Kaggle notebooks for training and for benchmarks
data/           dataset list with licenses, and sample rows
evals/          benchmark outputs (bench/) and the earlier fixed prompt set
paper/          the technical report (LaTeX)
model_card/     the Hugging Face model card
docker/         the image used for the GGUF build
tests/          unit tests
```

## Limitations

The training set is small and the hyperparameters were not tuned. Quill inherits the base model's knowledge, its refusals and its English focus; it was not trained on other languages. Benchmarks were run with thinking disabled for both models, so they understate what the base model reaches with reasoning turned on. A version with refusals removed (abliteration) is planned as separate work; [src/abliterate.py](src/abliterate.py) is an experiment toward it and does not yet work on this architecture.

## License and credits

The code is Apache-2.0, except `notebooks/quill_kaggle_finetune.ipynb` and `src/train.py`, which are adapted from Unsloth's notebook and stay under LGPL-3.0. Quill's weights follow the base model's Apache-2.0 license and the Thinking Machines [acceptable use policy](https://thinkingmachines.ai/model-acceptable-use-policy/). Each dataset keeps its own license. Full credits are in [NOTICE](NOTICE).

Built with [Unsloth](https://github.com/unslothai/unsloth), [llama.cpp](https://github.com/ggml-org/llama.cpp), [PEFT](https://github.com/huggingface/peft), and the benchmark suites cited in the report.

## Citation

```bibtex
@techreport{dial2026quill,
  title  = {Quill v2: Fine-Tuning a Looped Mixture-of-Experts Model for Fiction,
            Conversation and Instruction Following on Two Free T4 GPUs},
  author = {Dial, Alexander},
  year   = {2026},
  url    = {https://github.com/ProbAlex/Quill-Model}
}
```
