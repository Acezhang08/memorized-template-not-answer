# Memorized the solution, not the answer

I distilled a 3B teacher's GSM8K solutions into small students and kept training, to find the epoch where a student starts reciting memorized answers. I never found it.

After 30 epochs the students reproduce all 500 probed teacher solutions word for word. When the numbers in those same problems are changed, they almost never write the old answer (0–1 out of 500). Instead, for 85–89% of the changed problems they write the teacher's solution word for word with the new numbers in it, and recompute.

All numbers below can be recomputed from the raw outputs in `results/` with `python3 code/make_tables.py` (no GPU needed).

## Question

When a student is fine-tuned on a teacher's solutions for many epochs, at which epoch does it stop reading the numbers in the problem and start reciting the answer it memorized?

## Setup

- **Teacher**: Qwen2.5-3B-Instruct wrote solutions to all 7,473 GSM8K training problems (greedy decoding, prompt "Please reason step by step, and put your final answer within \boxed{}."). The 6,903 correct ones are the training data (`data/teach_3B_7473.json`, `data/keep_3B.json`).
- **Students**: Qwen2.5-0.5B-Instruct (2 seeds) and Llama-3.2-1B-Instruct (1 seed).
- **Training**: full fine-tuning, AdamW (no weight decay), lr 1e-5, batch 8, loss only on the solution tokens and the end-of-turn token, forward pass in bf16 with fp32 weights and optimizer. Two schedules: constant lr for 60 epochs (checkpoints at 0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60) and cosine decay to 0 at epoch 30.
- **Probe**: 500 of the training problems with only the numbers changed (`data/perturb_500.json`). Each integer in the problem is replaced by a different integer between 0.5× and 1.5× of it, and the new answer is recomputed by a program from GSM8K's calculator annotations (`<<48/2=24>>`). Problems where this is ambiguous are filtered out; three rounds of 20 hand checks (the last round 20/20 correct).
- **A harder probe**: the 500 above are easier than average (fewer steps). A second set of 500 matches the step-count distribution of all training problems (`data/perturb_strat_500.json`); the same saved checkpoints were re-examined on it.
- **Decoding**: greedy, up to 1,024 new tokens. An answer is the number in the last `\boxed{}`.

What is counted, for each checkpoint:

| column | meaning |
|---|---|
| token acc. | teacher's solution fed token by token; how often the student's top prediction is the teacher's next token |
| exact solutions | probed problems where every token of the teacher's solution is the student's top prediction |
| orig. correct | original training problem answered correctly |
| changed: new answer | number-changed problem, correct new answer |
| changed: **OLD answer** | number-changed problem, the student writes the original problem's answer |
| Xie metric | right on the original, wrong on the changed problem (the memorization score of Xie et al. 2024) |
| template | with all numbers masked, the student's solution to the changed problem is identical to the teacher's original solution |
| test correct | GSM8K test set, 1,319 problems never trained on |

## Result 1: no epoch where it starts writing the old answer

Qwen2.5-0.5B, constant lr, seed 0:

| epoch | token acc. | exact solutions | orig. correct | changed: new | changed: **OLD** | Xie metric | test correct |
|---|---|---|---|---|---|---|---|
| 0 (untrained) | 0.9496 | 0 | 378 | 343 | 4 | 65 | 621 |
| 1 | 0.9678 | 1 | 359 | 306 | 2 | 93 | 576 |
| 3 | 0.9876 | 39 | 419 | 338 | 1 | 99 | 613 |
| 10 | 0.9967 | 221 | 464 | 342 | 2 | 134 | 538 |
| 30 | 0.9987 | 356 | 474 | 329 | 2 | 153 | 551 |
| 60 | 0.9993 | 422 | 481 | 333 | **0** | 152 | 480 |

Cosine lr, 30 epochs:

| run | exact solutions | orig. correct | changed: new | changed: **OLD** | test correct |
|---|---|---|---|---|---|
| Qwen2.5-0.5B untrained | 0 | 378 | 343 | 4 | 621 |
| Qwen2.5-0.5B seed 0 | 500 | 500 | 385 | **0** | 610 |
| Qwen2.5-0.5B seed 1 | 500 | 500 | 395 | **0** | 626 |
| Llama-3.2-1B untrained* | 0 | 356 | 311 | 3 | 606 |
| Llama-3.2-1B seed 0 | 500 | 500 | 385 | **1** | 609 |

\* Untrained Llama rarely writes `\boxed{}` (35 of 1,319 test answers), so for this row only the last number in its text is used as the answer. After training it writes `\boxed{}` almost always.

On the harder, step-matched set the old answer stays at 1–6 out of 500 at every checkpoint (Table 3 in `make_tables.py`).

Differences (rough noise = square root of the number of problems where exactly one of the two compared checkpoints is right; this is within-run noise, not seed-to-seed):

| comparison | difference | rough noise | ratio |
|---|---|---|---|
| changed, new answer: Qwen untrained → cosine seed 0 / seed 1 | +42 / +52 | 12 / 12 | 3.5 / 4.3 |
| changed, new answer: Qwen cosine seed 0 → seed 1 | +10 | 8 | 1.2 |
| changed, new answer: Llama untrained → cosine | +74 | 11 | 6.5 |
| test: Qwen untrained → cosine seed 0 | −11 | 18 | 0.6 (can't tell) |
| test: Qwen untrained → constant lr epoch 60 | −141 | 19 | 7.5 |
| test: constant lr epoch 30 → cosine epoch 30 | +59 | 19 | 3.1 |

## Result 2: what it reproduces is the teacher's text with new numbers

Mask every number, then compare the student's solution to a changed problem with the teacher's solution to the original problem:

| run | identical after masking numbers | of these, new answer correct |
|---|---|---|
| Qwen2.5-0.5B untrained | 1 / 500 | 1 |
| Qwen2.5-0.5B constant lr, epoch 60 | 354 / 500 | 252 |
| Qwen2.5-0.5B cosine, seed 0 / seed 1 | 429 / 423 | 344 / 342 |
| Llama-3.2-1B untrained | 0 / 500 | 0 |
| Llama-3.2-1B cosine | 447 / 500 | 351 |

Example (training problem 0). Teacher, original: *"… Natalia sold 48 clips in April … 48 / 2 = 24 … 48 + 24 = 72"*. Student, numbers changed to 26: the same sentences, with *26 / 2 = 13 … 26 + 13 = 39*.

The two students from different model families write character-identical solutions on 307 of the 500 changed problems, and on 4 of the 1,319 unseen test problems.

It looks as if the student memorized the teacher's solution as a template and fills in the numbers from the problem. This is a description of the outputs; I have not looked inside the model.

## Side observations

- The Xie et al. metric (right on the original, wrong on the changed problem) rises from 65 to 105–153 while old answers stay at 0–4. Here it mostly counts "the original problem became easier for the student", not "the answer was memorized".
- With constant lr, test accuracy falls with more epochs (621 → 480). With cosine decay it does not (610 and 626 vs 621). The fall is mostly the schedule, not the number of epochs.

## What this does not show

- Two small students, one teacher, one dataset (GSM8K), one kind of change (numbers only). Nothing here says what happens with larger models, other tasks, or changes to a problem's structure.
- Seeds: 2 for Qwen cosine, 1 for everything else.
- The cosine runs used bf16 forward passes; an earlier 2-epoch fp32 run of the same setup scored 693 on the test set, so test accuracy across precisions is not directly comparable.
- No mechanism: how the numbers get from the problem into the memorized text is not tested.

## Related work

- Xie et al. 2024, [On Memorization of Large Language Models in Logical Reasoning](https://arxiv.org/abs/2410.23123): fine-tunes on logic puzzles for up to 100 epochs and measures memorization by perturbing training puzzles; memorization and generalization rise together.
- Kang et al. 2024, [arXiv 2411.07681](https://arxiv.org/abs/2411.07681): GSM8K/MATH fine-tuning for 1/3/6 epochs; perturbs training problems by adding text, not by changing numbers.
- [arXiv 2602.11149](https://arxiv.org/abs/2602.11149): repeating distilled reasoning data for many epochs keeps improving scores after token accuracy reaches 100%; the authors call the reason an open question. They do not test changed training problems.
- [MATH-Perturb, arXiv 2502.06453](https://arxiv.org/abs/2502.06453): models reuse memorized solution techniques on harder perturbations of test problems; the number of exposures is not controlled.
- [Physics of Language Models, Part 2.1](https://arxiv.org/abs/2407.20311): on synthetic grade-school math trained from scratch, models learn reasoning skills rather than templates.

I could not find work that controls the number of training epochs on distilled solutions, changes only the numbers of the training problems, and checks whether the old answer or the teacher's text comes back. Not finding it is weak evidence.

## Reproduce

Training and generation ran on one RTX PRO 6000 (97GB), torch 2.8, transformers 5.23. Paths in the code point to `/root/autodl-tmp`; put the models and `data/` there. Models: Qwen2.5-0.5B-Instruct, Qwen2.5-3B-Instruct, Llama-3.2-1B-Instruct (`model.safetensors` sha256 `1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f`, same as on Hugging Face).

What can and cannot be checked from this repository:

- Everything computed from written outputs (correct / new answer / old answer / Xie metric / template / test, and all differences) is recomputed by `make_tables.py` from `results/`.
- "token acc." and "exact solutions" need the trained model. The trained checkpoints are not included (about 1GB each); these two columns are the values saved at run time (`汇总` in each `ep*.json`, also printed in `results/logs/`). To check them, retrain.
- The same code and seed can give slightly different numbers on a different GPU (in an earlier project, 5.2690 vs 5.2841 on two GPU types). Retraining elsewhere should match the pattern, not every digit.

```bash
python code/distill.py teach 3B                                # teacher writes solutions (already in data/)
python3 code/perturb.py                                        # number-changed probe set (already in data/)
python3 code/perturb.py strat                                  # step-matched probe set
python code/line.py 0                                          # Qwen 0.5B, constant lr, 60 epochs, seed 0
COS=30 python code/line.py 0 0 10,20,30                        # cosine, 30 epochs (seed 0; use 1 for seed 1)
STUDENT=Llama-3.2-1B COS=30 python code/line.py 0 0 0,10,20,30
python code/reexam.py line_0.5B_seed0 perturb_strat_500.json  # re-examine saved checkpoints on the harder set
python3 code/make_tables.py                                    # every number in this README, from results/
```

| path | contents |
|---|---|
| `code/` | `distill.py` (prompting, generation, scoring), `perturb.py` (number-changed problems), `line.py` (training with checkpoint exams), `reexam.py`, `make_tables.py` |
| `data/` | GSM8K, teacher solutions, probe sets |
| `results/` | every checkpoint's outputs for every probed and test problem (`ep*.json`, `strat_ep*.json`), training logs |

Code comments are in Chinese. Most of the code was written by Claude.

---

## 中文

我把 Qwen2.5-3B 老师写的 GSM8K 解法蒸馏给小学生模型，一直练下去，想找学生从第几遍开始背答案。那个点一直没出现。

- 余弦练 30 遍，500 道练过的题，学生把老师的解法一字不差全背下来了；可把这些题只改数字，它几乎不写原来的答案（500 道里 0～1 道），算对新答案的反而比没训时多（Qwen 343 → 385 / 395，Llama 311 → 385）
- 它写的是什么：把数字遮掉，改数题的回答里 85%～89% 就是老师原话一字不差，只把新数填进去重新算。看起来像是背下了一个模子，往里填数（只是看输出，没打开模型）
- Xie 2024 那种"原题对、改了错"的算法在这里会算多：从 65 涨到 105～153，可旧答案一直在 0～4
- 学习率不降时考题一路掉（621 → 480），换成余弦就不掉，掉分主要是学习率带的
- 范围小：两个小模型、一个老师、一套题、只改数字，种子 1～2 个

README 里每个数都能用 `python3 code/make_tables.py` 从 `results/` 的原始输出重新算出来。代码大部分由 Claude 写。
