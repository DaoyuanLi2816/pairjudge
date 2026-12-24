# v0.4.0 study: 3B/7B scaling, calibration, and soft-KL distillation

This report evaluates three new judges (`Qwen2.5-7B-Instruct` teacher, `Qwen2.5-3B-Instruct` direct baseline, and `Qwen2.5-3B-Instruct` soft-KL distilled student) on the **exact frozen 1,000-row / 889-group test cohort** and **769-row / 686-group validation cohort** established in [v0.3.0](evaluation.md). All raw artifacts are archived under [docs/reports/v0.4.0/](reports/v0.4.0/comparison.json).

![PairJudge v0.4.0 same-cohort scaling study: 0.5B to 3B to 7B lowers swap log-loss from 1.059 to 0.977 and raises accuracy from 45.2% to 53.1%](scaling-v0.4.svg)

## Experimental protocol and data provenance

- **Dataset**: [lmarena-ai/arena-human-preference-55k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k), commit `18c298340948c0e7f7727399fd459cca6ce0ca6f` (Apache-2.0, `56,987` unique valid rows after the unchanged 490-row exclusion filter).
- **Exact split match**: `test` (`1,000` rows / `889` groups, SHA-256 `5201c9bfe281f704...`) and `validation` (`769` rows / `686` groups, SHA-256 `e7a83336184d0e7e...`) match `v0.3.0` ID-for-ID. Two strictly disjoint connected-group pools (`seed=2816`, zero group/prompt/pair/conversation overlap) supply `train_human` (`10,001` rows / `8,895` groups) and `pool_unlabeled` (`10,000` rows / `8,902` groups). See [split-manifest-v0.4.0.json](reports/v0.4.0/split-manifest-v0.4.0.json).
- **Backbones & packing**: Apache-2.0 `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c702b33eeacc393d103063234e8bc28`) and `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`), `balanced_v2` packing at `max_length=1024` (cutting test truncation from `547/1,000` at 512 tokens to `166/1,000`), LoRA `r=16 / alpha=32`, BF16 on one NVIDIA A100-SXM4-40GB (`torch 2.14.1+cu130`).
- **Predeclared 3B selection rule**: lowest calibrated validation swap-average log-loss among the two 3B candidates. Validation selected **`student_3b_direct`** (`1.04277` vs `1.09477`) before comparing test outcomes.

## Same-cohort frozen test results (1,000 rows, 889 groups)

| Model | Mode | Log-loss | Accuracy | Macro F1 | Brier (3-class sum) | ECE | Tie recall | Truncated |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.3.0` 0.5B (`len=512`, 8k human) | `raw_swap` | 1.05855 | 45.2% | 0.4208 | 0.6389 | — | 18.0% | 547/1,000 |
| **3B Direct** (`len=1024`, 10k human) | `raw_single` | 1.02304 | 49.6% | 0.4754 | 0.6125 | 0.0219 | 27.8% | 166/1,000 |
| **3B Direct** (`len=1024`, 10k human) | `raw_swap` | **1.01384** | **50.4%** | **0.4848** | **0.6069** | 0.0386 | **28.5%** | 166/1,000 |
| **3B Direct** (`T=1.0600` single-pass fit) | `cal_swap` | 1.01544 | 50.4% | 0.4848 | 0.6081 | 0.0461 | 28.5% | 166/1,000 |
| **7B Teacher** (`len=1024`, 10k human) | `raw_single` | 0.99091 | 50.8% | 0.4918 | 0.5919 | 0.0430 | 30.5% | 166/1,000 |
| **7B Teacher** (`T=1.3840` single-pass fit) | `cal_single` | 0.99248 | 50.8% | 0.4918 | 0.5935 | **0.0323** | 30.5% | 166/1,000 |
| **7B Teacher** (`len=1024`, 10k human) | `raw_swap` | **0.97706** | **53.1%** | **0.5166** | **0.5832** | **0.0261** | **33.9%** | 166/1,000 |
| **7B Teacher** (`T=1.3840` single-pass fit) | `cal_swap` | 0.98660 | 53.1% | 0.5167 | 0.5894 | 0.0596 | 33.9% | 166/1,000 |
| **3B Distilled** (20k naive 50/50 soft KL) | `raw_swap` | 1.08924 | 40.4% | 0.3949 | 0.6605 | 0.0471 | 27.8% | 166/1,000 |
| **3B Distilled** (`T=1.1071` single-pass fit) | `cal_swap` | 1.08991 | 40.4% | 0.3949 | 0.6609 | 0.0494 | 27.8% | 166/1,000 |

## Paired connected-group bootstrap comparisons (2,000 replicates, 95% CIs)

| Comparison | Log-loss delta (95% CI) | Accuracy delta (95% CI) | Brier delta (95% CI) |
| --- | ---: | ---: | ---: |
| **7B Teacher (`cal_swap`) − `v0.3.0` 0.5B (`swap`)** | **−0.0720** `[−0.0894, −0.0540]` | **+7.9 pp** `[+4.40, +11.43]` | **−0.0495** `[−0.0617, −0.0370]` |
| **3B Direct (`cal_swap`) − `v0.3.0` 0.5B (`swap`)** | **−0.0431** `[−0.0609, −0.0263]` | **+5.2 pp** `[+1.83, +8.71]` | **−0.0307** `[−0.0426, −0.0194]` |
| **7B Teacher (`cal_swap`) − 3B Direct (`cal_swap`)** | **−0.0288** `[−0.0430, −0.0134]` | +2.7 pp `[−0.30, +5.57]` | **−0.0187** `[−0.0284, −0.0084]` |
| **3B Distilled (`cal_swap`) − 3B Direct (`cal_swap`)** | **+0.0745** `[+0.0538, +0.0941]` | **−10.0 pp** `[−13.90, −5.84]` | **+0.0528** `[+0.0390, +0.0663]` |
| **7B Teacher (`cal_swap`) − 7B Teacher (`raw_swap`)** | +0.0095 `[+0.0021, +0.0168]` | 0.0 pp `[−0.30, +0.30]` | +0.0062 `[+0.0014, +0.0109]` |

## Three verified findings (positive and negative)

1. **Backbone scaling + 1,024-token context yields large, statistically significant gains.** Moving from `0.5B @ 512` (`v0.3.0`) to `3B @ 1024` and `7B @ 1024` cuts test truncation from 54.7% to 16.6%, lowers single-pass presentation-order flip rate from 47.1% to 32.3%–32.5%, nearly doubles tie recall (`18.0% -> 28.5% -> 33.9%`), and drives swap log-loss below `1.00` (`0.97706`, `53.1%` accuracy, `0.0261` ECE for `7B`).
2. **Single-pass temperature scaling over-smooths swap-averaged predictions.** Fitting `T` on single-pass validation logits (`fit_temperature`) lowered 7B single-pass validation NLL (`1.0317 -> 1.0220`, `T=1.3840`) and single-pass test ECE (`0.0430 -> 0.0323`). However, applying that same `T=1.3840` before swap averaging worsened 7B swap test log-loss by `+0.00954` (`95% CI [+0.00213, +0.01675]`) and ECE (`0.0261 -> 0.0596`) because dual-pass averaging already smooths single-pass overconfidence. `pairjudge 0.4.0` therefore adds **`fit_swap_temperature(logits_ab, logits_ba, labels)`** so swap-averaged deployments calibrate the actual dual-pass probability distribution rather than reusing a single-pass temperature.
3. **Negative distillation finding: naive 50/50 soft-KL mixing with over-smoothed `T=1.384` pseudo-labels collapsed.** `student_3b_distilled` (trained for 1 epoch / 626 steps at `lr=1.5e-4` on a 50/50 mix of 10k hard human rows and 10k `T=1.384` swap-averaged 7B pseudo-labels) stalled near uniform predictions (`train KL ~0.55–0.65`, validation log-loss `1.0941` vs `ln(3) = 1.0986`, test `raw_swap` `1.0892 / 40.4%`, single-pass flips `64.3%`). Validation selection rejected it automatically (`student_3b_direct` selected). This negative result is retained verbatim as empirical guidance: mixing high-entropy temperature-smoothed pseudo-labels directly with one-hot human labels in a single high-LR pass can collapse a 3B head toward uniform, motivating two-stage sequential distillation (pseudo-label pretraining followed by lower-LR human fine-tuning, as used in the historical competition recipe) and swap-aware temperature calibration.

## Measured training and inference costs (A100-SXM4-40GB, BF16)

| Stage | Steps / Rows | Wall time | Peak allocated CUDA | Two 1,000-row passes |
| --- | --- | ---: | ---: | ---: |
| 7B Teacher (`mb=4 x acc=8`) | 313 steps / 10,001 rows | 3,712.3 s (61.9 min) | 17.94 GiB | 124.1 s (`bs=16`) |
| 7B Pseudo-labeling (`swap_debias=True`) | 10,000 rows (20k forwards) | 1,314.4 s (21.9 min) | — | — |
| 3B Direct (`mb=8 x acc=4`) | 313 steps / 10,001 rows | 2,503.7 s (41.7 min) | 11.03 GiB | 75.8 s (`bs=32`) |
| 3B Distilled (`mb=8 x acc=4`) | 626 steps / 20,001 rows | 4,966.9 s (82.8 min) | 11.03 GiB | 75.8 s (`bs=32`) |

Total automated pipeline wall time: `13,545.9 s` (`3.76 h`). Reproducible runner: [scripts/run_v04_distillation.py](../scripts/run_v04_distillation.py). Because the A100 runtime automatically unassigned after archiving the summary JSONs, the public Hub default in `pairjudge.catalog` remains the independently verified `v0.3.0` 0.5B merged bundle (`DaoyuanLi/pairjudge-qwen2.5-0.5b-v0.3`).
