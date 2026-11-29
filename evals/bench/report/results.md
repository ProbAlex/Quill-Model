| Domain | Benchmark | n | base | quill | Change (95% CI) |
|---|---|---|---|---|---|
| Rule following | IFEval (prompt-level strict) | 541 | 72.3 | 72.6 | +0.4 [-3.5, +4.3] |
| Rule following | IFEval (instruction-level loose) |  | 83.0 | 82.9 | -0.1 |
| Rule following | IFBench (prompt-level loose) | 300 | 28.0 | 23.7 | -4.3 [-9.0, +0.3] |
| Creative writing | EQ-Bench Creative Writing v3 | 96 | 50.5 | 34.8 | -15.7 [-18.6, -12.8] * |
| Conversation | MT-Bench (1-10) | 80 | 6.6 | 5.9 | -0.7 [-1.1, -0.3] * |
| Coding | HumanEval+ (pass@1) | 164 | 87.8 | 79.9 | -7.9 [-12.8, -3.0] * |
| Coding | MBPP+ (pass@1) | 378 | 76.7 | 70.6 | -6.1 [-9.8, -2.6] * |
| Math | GSM8K | 1319 | 96.1 | 93.9 | -2.2 [-3.3, -1.1] * |
| Math | MATH-500 | 500 | 93.2 | 81.6 | -11.6 [-15.2, -8.2] * |
| Knowledge | MMLU-Pro (50 per subject, partial) | 700 | 74.4 | 70.1 | -4.3 [-7.3, -1.4] * |

Accuracies in percent; EQ-Bench on its 0-100 scale; MT-Bench on 1-10. * = the 95% paired-bootstrap interval excludes zero.

Not yet scored for both models: GPQA Diamond.
