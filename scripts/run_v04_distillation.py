"""Reproducible Teacher -> Swap-Debiased Pseudo-Label -> Calibrated Student pipeline for PairJudge v0.4.0.

Auto-tunes microbatch size to available GPU VRAM while preserving an identical
effective batch size of 32 across L4 (22 GiB), A100 (40/80 GiB), and H100 (80 GiB).
"""

from __future__ import annotations

import base64
import gc
import json
import os
import platform
import shutil
import tarfile
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

DATASET = "lmarena-ai/arena-human-preference-55k"
DATA_REVISION = "18c298340948c0e7f7727399fd459cca6ce0ca6f"
TEACHER_MODEL = "Qwen/Qwen2.5-7B-Instruct"
TEACHER_REV = "a09a35458c702b33eeacc393d103063234e8bc28"
STUDENT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
STUDENT_REV = "aa8e72537993ba99e69dfaafa59ed015b17504d1"

WORK = Path(os.environ.get("PAIRJUDGE_WORK_DIR", "/content/pj_v04"))
REPO_ROOT = Path(__file__).resolve().parents[1]


def prepare_splits() -> dict:
    data_dir = WORK / "data"
    manifest_path = WORK / "split-manifest-v0.4.0.json"
    if manifest_path.is_file() and (data_dir / "pool_unlabeled.parquet").is_file():
        print("[splits] Reusing prepared splits.", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    import numpy as np
    import pandas as pd
    from huggingface_hub import hf_hub_download

    from pairjudge.artifacts import sha256
    from pairjudge.splits import grouped_ids, row_keys
    from pairjudge.validation import WINNER_COLUMNS, validate_frame

    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = hf_hub_download(
        DATASET, "train.csv", repo_type="dataset", revision=DATA_REVISION
    )
    raw = pd.read_csv(csv_path)
    valid, excluded, seen = [], [], set()
    for _, row in raw.iterrows():
        row = row.to_dict()
        identifier = str(row["id"])
        try:
            for name in ("prompt", "response_a", "response_b"):
                row[name] = json.loads(row[name])
            validate_frame(pd.DataFrame([row]), "hard")
            if not row["prompt"] or not any(text.strip() for text in row["prompt"]):
                raise ValueError("no prompt context")
            if not any(text.strip() for text in row["response_a"]) or not any(
                text.strip() for text in row["response_b"]
            ):
                raise ValueError("one or both answers blank")
            keys = row_keys(row)
            if row["response_a"] == row["response_b"]:
                raise ValueError("identical responses")
            if keys[2] in seen:
                raise ValueError("duplicate normalized conversation or reversed pair")
            seen.add(keys[2])
            row.update(
                id=identifier,
                prompt_hash=keys[0],
                pair_hash=keys[1],
                content_hash=keys[2],
            )
            valid.append(row)
        except (ValueError, TypeError) as exc:
            excluded.append({"id": identifier, "reason": str(exc)})

    frame = pd.DataFrame(valid)
    frame["group"] = grouped_ids(frame)
    groups = sorted(frame.group.unique())
    rng = np.random.default_rng(2816)
    rng.shuffle(groups)

    # Identical initial group order as v0.3.0 so test (1000) & validation (769)
    # are byte-for-byte identical ID sets to v0.3.0.
    targets = {
        "test": 1000,
        "validation": 768,
        "train_human": 10000,
        "pool_unlabeled": 10000,
    }
    sizes = frame.groupby("group").size().to_dict()
    assignment, position = {}, 0
    for split, target in targets.items():
        count = 0
        while count < target:
            group = groups[position]
            assignment[group] = split
            count += sizes[group]
            position += 1
    frame["split"] = frame.group.map(assignment).fillna("unused")

    for a in targets:
        for b in targets:
            if a >= b:
                continue
            for col in ("group", "prompt_hash", "pair_hash", "content_hash"):
                assert not (
                    set(frame[frame.split == a][col])
                    & set(frame[frame.split == b][col])
                ), f"Leakage between {a} and {b} on {col}"

    v03_manifest = REPO_ROOT / "docs" / "reports" / "v0.3.0" / "split-manifest.json"
    v03_verified = False
    if v03_manifest.is_file():
        v03 = json.loads(v03_manifest.read_text(encoding="utf-8"))
        for sp in ("test", "validation"):
            expected_ids = {r["id"] for r in v03["rows"] if r["split"] == sp}
            actual_ids = set(frame[frame.split == sp]["id"].astype(str))
            assert expected_ids == actual_ids, f"Split mismatch vs v0.3.0 on {sp}"
        v03_verified = True
        print(
            "[splits] Verified EXACT ID match with v0.3.0 frozen test (1000) & validation (769)!",
            flush=True,
        )

    keep_cols = [
        "id",
        "prompt",
        "response_a",
        "response_b",
        *WINNER_COLUMNS,
        "group",
        "prompt_hash",
        "pair_hash",
        "content_hash",
    ]
    split_stats = {}
    for sp in targets:
        part = (
            frame[frame.split == sp][keep_cols].sort_values("id").reset_index(drop=True)
        )
        part.to_parquet(data_dir / f"{sp}.parquet", index=False)
        split_stats[sp] = {
            "rows": int(len(part)),
            "groups": int(part.group.nunique()),
            "sha256": sha256(data_dir / f"{sp}.parquet"),
        }

    manifest = {
        "schema_version": 1,
        "dataset": DATASET,
        "dataset_revision": DATA_REVISION,
        "dataset_license": "apache-2.0",
        "dataset_file_sha256": sha256(csv_path),
        "seed": 2816,
        "v03_test_and_val_exact_match": v03_verified,
        "raw_rows": int(len(raw)),
        "valid_unique_rows": int(len(frame)),
        "excluded_rows": int(len(excluded)),
        "independent_groups": int(len(groups)),
        "splits": split_stats,
        "prior_from_train_human": frame[frame.split == "train_human"][
            list(WINNER_COLUMNS)
        ]
        .mean()
        .tolist(),
        "overlap_audit": (
            "zero group/prompt/pair/conversation hash overlap across test, "
            "validation, train_human, and pool_unlabeled"
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[splits]", json.dumps(split_stats), flush=True)
    return manifest


def eval_metrics(labels, probs) -> dict:
    import numpy as np
    from sklearn.metrics import classification_report, f1_score

    from pairjudge.calibration import expected_calibration_error

    labels, probs = np.asarray(labels), np.asarray(probs)
    pred = probs.argmax(1)
    cal = expected_calibration_error(probs, labels, n_bins=15)
    return {
        "rows": int(len(labels)),
        "log_loss": cal["log_loss"],
        "accuracy": float((pred == labels).mean()),
        "macro_f1": float(
            f1_score(labels, pred, labels=[0, 1, 2], average="macro", zero_division=0)
        ),
        "brier_sum_three_classes": cal["brier_sum_three_classes"],
        "ece": cal["ece"],
        "mce": cal["mce"],
        "per_class": classification_report(
            labels,
            pred,
            labels=[0, 1, 2],
            target_names=["a_wins", "b_wins", "tie"],
            output_dict=True,
            zero_division=0,
        ),
        "prediction_counts": np.bincount(pred, minlength=3).tolist(),
    }


def paired_bootstrap(labels, probs_a, probs_b, groups, seed=17) -> dict:
    """2,000 paired connected-group bootstrap replicates for (B - A)."""
    import numpy as np
    import pandas as pd

    labels = np.asarray(labels)
    probs_a = np.asarray(probs_a)
    probs_b = np.asarray(probs_b)
    loss_delta = -np.log(probs_b[np.arange(len(labels)), labels].clip(1e-15)) + np.log(
        probs_a[np.arange(len(labels)), labels].clip(1e-15)
    )
    acc_delta = (probs_b.argmax(1) == labels).astype(float) - (
        probs_a.argmax(1) == labels
    ).astype(float)
    brier_delta = ((probs_b - np.eye(3)[labels]) ** 2).sum(1) - (
        (probs_a - np.eye(3)[labels]) ** 2
    ).sum(1)
    grouped = (
        pd.DataFrame(
            {
                "group": groups,
                "loss": loss_delta,
                "acc": acc_delta,
                "brier": brier_delta,
            }
        )
        .groupby("group")
        .agg(["sum", "count"])
    )
    sums = grouped[[("loss", "sum"), ("acc", "sum"), ("brier", "sum")]].to_numpy()
    counts = grouped[("loss", "count")].to_numpy()
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(2000):
        idx = rng.integers(0, len(grouped), len(grouped))
        boot.append(sums[idx].sum(0) / counts[idx].sum())
    bounds = np.percentile(boot, [2.5, 97.5], axis=0)
    return {
        "method": (
            "2000 paired connected-group bootstrap replicates, percentile 95% intervals"
        ),
        "groups": int(len(grouped)),
        "log_loss_delta": {
            "estimate": float(loss_delta.mean()),
            "ci95": bounds[:, 0].tolist(),
        },
        "accuracy_delta": {
            "estimate": float(acc_delta.mean()),
            "ci95": bounds[:, 1].tolist(),
        },
        "brier_delta": {
            "estimate": float(brier_delta.mean()),
            "ci95": bounds[:, 2].tolist(),
        },
    }


def calibrate_and_evaluate(
    name: str,
    adapter_dir: Path,
    val_df,
    test_df,
    out_dir: Path,
    *,
    eval_batch_size: int = 16,
) -> dict:
    import numpy as np
    import torch

    from pairjudge import (
        PairwiseJudge,
        apply_temperature,
        calibrate_bundle,
        fit_temperature,
    )
    from pairjudge.judge import swap_average
    from pairjudge.validation import WINNER_COLUMNS, decisions

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    judge = PairwiseJudge.from_pretrained(
        str(adapter_dir), device="cuda:0", dtype="bfloat16"
    )
    load_s = time.perf_counter() - t0

    val_labels = val_df[list(WINNER_COLUMNS)].to_numpy().argmax(1)
    val_logits_ab = judge.predict_logits(val_df, batch_size=eval_batch_size)
    val_logits_ba = judge.predict_logits(
        judge._swap(val_df), batch_size=eval_batch_size
    )
    cal_fit = fit_temperature(val_logits_ab, val_labels)
    temp = cal_fit["temperature"]
    val_swap_raw = swap_average(
        apply_temperature(val_logits_ab, 1.0),
        apply_temperature(val_logits_ba, 1.0),
    )
    val_swap_cal = swap_average(
        apply_temperature(val_logits_ab, temp),
        apply_temperature(val_logits_ba, temp),
    )
    cal_fit["val_swap_metrics_before"] = eval_metrics(val_labels, val_swap_raw)
    cal_fit["val_swap_metrics_after"] = eval_metrics(val_labels, val_swap_cal)

    calibrate_bundle(
        adapter_dir,
        temp,
        fit_summary={
            "validation_rows": cal_fit["validation_rows"],
            "nll_before": round(cal_fit["nll_before"], 6),
            "nll_after": round(cal_fit["nll_after"], 6),
            "ece_before": round(cal_fit["ece_before"], 6),
            "ece_after": round(cal_fit["ece_after"], 6),
        },
    )
    print(
        f"[cal:{name}] T={temp:.4f} val_nll "
        f"{cal_fit['nll_before']:.5f}->{cal_fit['nll_after']:.5f} "
        f"val_ece {cal_fit['ece_before']:.4f}->{cal_fit['ece_after']:.4f}",
        flush=True,
    )

    test_labels = test_df[list(WINNER_COLUMNS)].to_numpy().argmax(1)
    packed = judge._pack_frame(test_df)
    swapped = judge._pack_frame(judge._swap(test_df))

    torch.cuda.synchronize()
    t1 = time.perf_counter()
    test_logits_ab = judge._forward_logits(packed, eval_batch_size)
    test_logits_ba = judge._forward_logits(swapped, eval_batch_size)
    torch.cuda.synchronize()
    score_s = time.perf_counter() - t1

    raw_single = apply_temperature(test_logits_ab, 1.0)
    raw_rev = apply_temperature(test_logits_ba, 1.0)
    raw_swap = swap_average(raw_single, raw_rev)

    cal_single = apply_temperature(test_logits_ab, temp)
    cal_rev = apply_temperature(test_logits_ba, temp)
    cal_swap = swap_average(cal_single, cal_rev)
    cal_aligned = cal_rev[:, [1, 0, 2]]
    equiv_err = float(
        np.max(np.abs(swap_average(cal_rev, cal_single)[:, [1, 0, 2]] - cal_swap))
    )

    del judge
    gc.collect()
    torch.cuda.empty_cache()

    judge_cal = PairwiseJudge.from_pretrained(
        str(adapter_dir), device="cuda:0", dtype="bfloat16"
    )
    assert abs(judge_cal.temperature - temp) < 1e-6, "reloaded temperature mismatch"

    def bench_fn(fn, rows, reps=3):
        fn()
        times, peaks = [], []
        for _ in range(reps):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ts = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - ts)
            peaks.append(torch.cuda.max_memory_allocated())
        med = float(np.median(times))
        return {
            "rows": rows,
            "median_seconds": round(med, 5),
            "pairs_per_second": round(rows / med, 2),
            "peak_cuda_allocated_bytes": peaks,
        }

    costs = {
        "single": {
            "one_pair": bench_fn(
                lambda j=judge_cal: j.predict_proba(
                    test_df.iloc[:1], swap_debias=False, batch_size=1
                ),
                1,
            ),
            "batch64": bench_fn(
                lambda j=judge_cal: j.predict_proba(
                    test_df.iloc[:64], swap_debias=False, batch_size=eval_batch_size
                ),
                64,
            ),
        },
        "swap_average": {
            "one_pair": bench_fn(
                lambda j=judge_cal: j.predict_proba(
                    test_df.iloc[:1], swap_debias=True, batch_size=1
                ),
                1,
            ),
            "batch64": bench_fn(
                lambda j=judge_cal: j.predict_proba(
                    test_df.iloc[:64], swap_debias=True, batch_size=eval_batch_size
                ),
                64,
            ),
        },
    }

    pred_path = out_dir / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as fh:
        for i, (_, row) in enumerate(test_df.iterrows()):
            fh.write(
                json.dumps(
                    {
                        "id": str(row.id),
                        "group": row.group,
                        "label": int(test_labels[i]),
                        "raw_single": [round(float(x), 5) for x in raw_single[i]],
                        "raw_swap_average": [round(float(x), 5) for x in raw_swap[i]],
                        "calibrated_single": [
                            round(float(x), 5) for x in cal_single[i]
                        ],
                        "calibrated_swap_average": [
                            round(float(x), 5) for x in cal_swap[i]
                        ],
                        "truncated": bool(packed.iloc[i].diagnostics["truncated"]),
                    }
                )
                + "\n"
            )

    slices = {}
    trunc_mask = np.array([d["truncated"] for d in packed.diagnostics])
    multi_mask = test_df.prompt.map(len).to_numpy() > 1
    for sname, mask in {
        "truncated": trunc_mask,
        "untruncated": ~trunc_mask,
        "multi_turn": multi_mask,
        "label_0_a_wins": test_labels == 0,
        "label_1_b_wins": test_labels == 1,
        "label_2_tie": test_labels == 2,
    }.items():
        if mask.any():
            slices[sname] = {
                "raw_single": eval_metrics(test_labels[mask], raw_single[mask]),
                "raw_swap_average": eval_metrics(test_labels[mask], raw_swap[mask]),
                "calibrated_single": eval_metrics(test_labels[mask], cal_single[mask]),
                "calibrated_swap_average": eval_metrics(
                    test_labels[mask], cal_swap[mask]
                ),
            }

    outcome = {
        "model_label": name,
        "validation_calibration": cal_fit,
        "metrics": {
            "raw_single": eval_metrics(test_labels, raw_single),
            "raw_swap_average": eval_metrics(test_labels, raw_swap),
            "calibrated_single": eval_metrics(test_labels, cal_single),
            "calibrated_swap_average": eval_metrics(test_labels, cal_swap),
        },
        "paired_swap_minus_single_calibrated": paired_bootstrap(
            test_labels, cal_single, cal_swap, test_df.group
        ),
        "paired_calibrated_minus_raw_swap": paired_bootstrap(
            test_labels, raw_swap, cal_swap, test_df.group
        ),
        "flip_rate_single": float(
            np.mean(np.array(decisions(cal_single)) != np.array(decisions(cal_aligned)))
        ),
        "mean_aligned_abs_prob_diff": float(np.abs(cal_single - cal_aligned).mean()),
        "swap_equivariance_max_abs": equiv_err,
        "truncated_test_rows": int(trunc_mask.sum()),
        "slices": slices,
        "cost": costs,
        "loading_seconds": round(load_s, 3),
        "two_test_passes_seconds": round(score_s, 3),
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "os": platform.platform(),
            "torch": torch.__version__,
            "dtype": "bfloat16",
            "eval_batch_size": eval_batch_size,
        },
        "training": judge_cal.metadata.get("training"),
        "source": judge_cal.metadata.get("source"),
    }
    (out_dir / "evaluation.json").write_text(
        json.dumps(outcome, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[eval:{name}] raw_swap(ll={outcome['metrics']['raw_swap_average']['log_loss']:.5f}, "
        f"acc={outcome['metrics']['raw_swap_average']['accuracy'] * 100:.1f}%, "
        f"ece={outcome['metrics']['raw_swap_average']['ece']:.4f}) | "
        f"cal_swap(ll={outcome['metrics']['calibrated_swap_average']['log_loss']:.5f}, "
        f"acc={outcome['metrics']['calibrated_swap_average']['accuracy'] * 100:.1f}%, "
        f"ece={outcome['metrics']['calibrated_swap_average']['ece']:.4f}) | "
        f"trunc={int(trunc_mask.sum())}/1000",
        flush=True,
    )
    del judge_cal
    gc.collect()
    torch.cuda.empty_cache()
    return outcome


def main() -> None:
    import numpy as np
    import pandas as pd
    import torch

    from pairjudge import PairwiseJudge
    from pairjudge.pseudo_label import pseudo_label
    from pairjudge.training import JudgeTrainConfig, train

    assert torch.cuda.is_available(), "CUDA GPU required"
    props = torch.cuda.get_device_properties(0)
    total_gib = torch.cuda.mem_get_info(0)[1] / 2**30
    print(
        f"[env] gpu={props.name} total={total_gib:.2f}GiB torch={torch.__version__}",
        flush=True,
    )

    # Identical effective batch size 32 across A100/H100 (80G) and L4 (22G)
    if total_gib >= 60.0:
        t_mb, t_acc, t_eval = 8, 4, 32
        s_mb, s_acc, s_eval = 16, 2, 32
    elif total_gib >= 35.0:
        t_mb, t_acc, t_eval = 4, 8, 16
        s_mb, s_acc, s_eval = 8, 4, 32
    else:
        t_mb, t_acc, t_eval = 2, 16, 8
        s_mb, s_acc, s_eval = 4, 8, 16

    t_all = time.perf_counter()
    prepare_splits()
    data_dir = WORK / "data"
    val_df = pd.read_parquet(data_dir / "validation.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    # Stage 1: 7B Teacher
    teacher_out = WORK / "teacher_7b"
    if not (teacher_out / "adapter" / "pairjudge.json").is_file():
        if teacher_out.exists():
            shutil.rmtree(teacher_out)
        print(
            f"\n=== STAGE 1: Qwen2.5-7B-Instruct Teacher (mb={t_mb} x acc={t_acc} = 32) ===",
            flush=True,
        )
        res_t = train(
            JudgeTrainConfig(
                train_path=str(data_dir / "train_human.parquet"),
                validation_path=str(data_dir / "validation.parquet"),
                label_mode="hard",
                seed=42,
                model_name=TEACHER_MODEL,
                model_revision=TEACHER_REV,
                max_length=1024,
                use_lora=True,
                lora_r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                output_dir=str(teacher_out),
                n_epochs=1.0,
                lr=1e-4,
                per_device_train_batch_size=t_mb,
                per_device_eval_batch_size=t_eval,
                gradient_accumulation_steps=t_acc,
                gradient_checkpointing=True,
                warmup_steps=20,
                device="cuda:0",
                dtype="bfloat16",
                merge_adapter=False,
                provenance={"role": "teacher", "split_manifest_seed": 2816},
            )
        )
        print("[teacher_train]", json.dumps(res_t), flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    teacher_eval_dir = WORK / "reports" / "teacher_7b"
    if not (teacher_eval_dir / "evaluation.json").is_file():
        calibrate_and_evaluate(
            "teacher_qwen2.5_7b",
            teacher_out / "adapter",
            val_df,
            test_df,
            teacher_eval_dir,
            eval_batch_size=t_eval,
        )

    # Stage 2: Calibrated Swap-Debiased Pseudo-Labeling (10,000 disjoint rows)
    pl_path = data_dir / "pool_pl.parquet"
    if not pl_path.is_file():
        print(
            f"\n=== STAGE 2: Calibrated Swap-Debiased Pseudo-Labeling (10k rows, bs={t_eval}) ===",
            flush=True,
        )
        t0 = time.perf_counter()
        pool_df = pd.read_parquet(data_dir / "pool_unlabeled.parquet")
        pool_in = pool_df[["id", "prompt", "response_a", "response_b"]].copy()
        teacher = PairwiseJudge.from_pretrained(
            str(teacher_out / "adapter"), device="cuda:0", dtype="bfloat16"
        )
        labeled = pseudo_label(teacher, pool_in, batch_size=t_eval, swap_debias=True)
        for col in ("group", "prompt_hash", "pair_hash", "content_hash"):
            labeled[col] = pool_df[col].values
        labeled.to_parquet(pl_path, index=False)
        pl_meta = dict(
            labeled.attrs["pairjudge_teacher"],
            temperature=teacher.temperature,
            elapsed_seconds=round(time.perf_counter() - t0, 2),
            rows=int(len(labeled)),
        )
        (data_dir / "pool_pl.parquet.json").write_text(
            json.dumps(pl_meta, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[pseudo_label] 10,000 rows done in {pl_meta['elapsed_seconds']}s (T={teacher.temperature})",
            flush=True,
        )
        del teacher
        gc.collect()
        torch.cuda.empty_cache()

    human_df = pd.read_parquet(data_dir / "train_human.parquet")
    pl_df = pd.read_parquet(pl_path)
    cols = [
        "id",
        "prompt",
        "response_a",
        "response_b",
        "winner_model_a",
        "winner_model_b",
        "winner_tie",
    ]
    pd.concat([human_df[cols], pl_df[cols]], ignore_index=True).to_parquet(
        data_dir / "train_distill_soft.parquet", index=False
    )

    if shutil.disk_usage("/").free / 2**30 < 35.0:
        slug = (
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--Qwen--Qwen2.5-7B-Instruct"
        )
        if slug.exists():
            shutil.rmtree(slug, ignore_errors=True)

    # Stage 3A: 3B Direct Baseline (10k human)
    direct_out = WORK / "student_3b_direct"
    if not (direct_out / "adapter" / "pairjudge.json").is_file():
        if direct_out.exists():
            shutil.rmtree(direct_out)
        print(
            f"\n=== STAGE 3A: Qwen2.5-3B-Instruct Direct Baseline (mb={s_mb} x acc={s_acc} = 32) ===",
            flush=True,
        )
        res_d = train(
            JudgeTrainConfig(
                train_path=str(data_dir / "train_human.parquet"),
                validation_path=str(data_dir / "validation.parquet"),
                label_mode="hard",
                seed=42,
                model_name=STUDENT_MODEL,
                model_revision=STUDENT_REV,
                max_length=1024,
                use_lora=True,
                lora_r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                output_dir=str(direct_out),
                n_epochs=1.0,
                lr=1.5e-4,
                per_device_train_batch_size=s_mb,
                per_device_eval_batch_size=s_eval,
                gradient_accumulation_steps=s_acc,
                gradient_checkpointing=True,
                warmup_steps=20,
                device="cuda:0",
                dtype="bfloat16",
                merge_adapter=False,
                provenance={"role": "student_direct", "split_manifest_seed": 2816},
            )
        )
        print("[student_direct_train]", json.dumps(res_d), flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    direct_eval_dir = WORK / "reports" / "student_3b_direct"
    if not (direct_eval_dir / "evaluation.json").is_file():
        calibrate_and_evaluate(
            "student_qwen2.5_3b_direct",
            direct_out / "adapter",
            val_df,
            test_df,
            direct_eval_dir,
            eval_batch_size=s_eval,
        )

    # Stage 3B: 3B Distilled Student (10k human + 10k 7B calibrated swap PL)
    distill_out = WORK / "student_3b_distilled"
    if not (distill_out / "adapter" / "pairjudge.json").is_file():
        if distill_out.exists():
            shutil.rmtree(distill_out)
        print(
            f"\n=== STAGE 3B: Qwen2.5-3B-Instruct Distilled Student (20k soft KL, mb={s_mb} x acc={s_acc}) ===",
            flush=True,
        )
        res_s = train(
            JudgeTrainConfig(
                train_path=str(data_dir / "train_distill_soft.parquet"),
                validation_path=str(data_dir / "validation.parquet"),
                label_mode="soft",
                seed=42,
                model_name=STUDENT_MODEL,
                model_revision=STUDENT_REV,
                max_length=1024,
                use_lora=True,
                lora_r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                output_dir=str(distill_out),
                n_epochs=1.0,
                lr=1.5e-4,
                per_device_train_batch_size=s_mb,
                per_device_eval_batch_size=s_eval,
                gradient_accumulation_steps=s_acc,
                gradient_checkpointing=True,
                warmup_steps=35,
                device="cuda:0",
                dtype="bfloat16",
                merge_adapter=False,
                provenance={
                    "role": "student_distilled",
                    "teacher_model": TEACHER_MODEL,
                    "teacher_revision": TEACHER_REV,
                    "pseudo_label_mode": "calibrated_swap_average",
                    "human_rows": 10000,
                    "pseudo_label_rows": 10000,
                    "split_manifest_seed": 2816,
                },
            )
        )
        print("[student_distilled_train]", json.dumps(res_s), flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    distill_eval_dir = WORK / "reports" / "student_3b_distilled"
    if not (distill_eval_dir / "evaluation.json").is_file():
        calibrate_and_evaluate(
            "student_qwen2.5_3b_distilled",
            distill_out / "adapter",
            val_df,
            test_df,
            distill_eval_dir,
            eval_batch_size=s_eval,
        )

    # Stage 4: Paired head-to-head comparison
    def load_preds(path: Path, key: str):
        rows = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        rows.sort(key=lambda r: r["id"])
        return (
            np.array([r["label"] for r in rows]),
            [r["group"] for r in rows],
            np.array([r[key] for r in rows]),
        )

    labels, groups, p_direct = load_preds(
        direct_eval_dir / "predictions.jsonl", "calibrated_swap_average"
    )
    labels2, groups2, p_distill = load_preds(
        distill_eval_dir / "predictions.jsonl", "calibrated_swap_average"
    )
    _, _, p_teacher = load_preds(
        teacher_eval_dir / "predictions.jsonl", "calibrated_swap_average"
    )
    assert np.array_equal(labels, labels2) and groups == groups2

    comparison = {
        "total_pipeline_seconds": round(time.perf_counter() - t_all, 1),
        "distilled_3b_minus_direct_3b_calibrated_swap": paired_bootstrap(
            labels, p_direct, p_distill, groups
        ),
        "teacher_7b_minus_distilled_3b_calibrated_swap": paired_bootstrap(
            labels, p_distill, p_teacher, groups
        ),
        "teacher_7b_minus_direct_3b_calibrated_swap": paired_bootstrap(
            labels, p_direct, p_teacher, groups
        ),
    }
    v03_preds = (
        REPO_ROOT / "docs" / "reports" / "v0.3.0" / "seed43" / "predictions.jsonl"
    )
    if v03_preds.is_file():
        lv03, _, p_v03 = load_preds(v03_preds, "swap_average")
        assert np.array_equal(labels, lv03)
        comparison["distilled_3b_minus_v03_0.5b_swap"] = paired_bootstrap(
            labels, p_v03, p_distill, groups
        )
        comparison["direct_3b_minus_v03_0.5b_swap"] = paired_bootstrap(
            labels, p_v03, p_direct, groups
        )
        comparison["teacher_7b_minus_v03_0.5b_swap"] = paired_bootstrap(
            labels, p_v03, p_teacher, groups
        )

    ev_d = json.loads((direct_eval_dir / "evaluation.json").read_text(encoding="utf-8"))
    ev_s = json.loads(
        (distill_eval_dir / "evaluation.json").read_text(encoding="utf-8")
    )
    val_d = ev_d["validation_calibration"]["val_swap_metrics_after"]["log_loss"]
    val_s = ev_s["validation_calibration"]["val_swap_metrics_after"]["log_loss"]
    winner = "student_3b_distilled" if val_s <= val_d else "student_3b_direct"
    comparison["validation_selection"] = {
        "rule": "lowest calibrated validation swap-average log-loss among 3B students",
        "student_3b_direct_val_swap_log_loss": val_d,
        "student_3b_distilled_val_swap_log_loss": val_s,
        "selected_3b_model": winner,
    }
    (WORK / "reports" / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )

    # Pack compact JSON summary tarball (for lossless base64 printout)
    summary_tar = Path("/content/pj_v04_summary.tar.gz")
    with tarfile.open(summary_tar, "w:gz") as tf:
        tf.add(
            WORK / "split-manifest-v0.4.0.json", arcname="split-manifest-v0.4.0.json"
        )
        tf.add(data_dir / "pool_pl.parquet.json", arcname="pool_pl.parquet.json")
        tf.add(WORK / "reports" / "comparison.json", arcname="reports/comparison.json")
        for sub in ("teacher_7b", "student_3b_direct", "student_3b_distilled"):
            tf.add(
                WORK / "reports" / sub / "evaluation.json",
                arcname=f"reports/{sub}/evaluation.json",
            )

    # Pack winning 3B adapter + all predictions into full artifact tarball
    win_dir = (
        distill_out / "adapter"
        if winner == "student_3b_distilled"
        else direct_out / "adapter"
    )
    win_tar = Path(f"/content/pj_v04_{winner}_adapter.tar.gz")
    with tarfile.open(win_tar, "w:gz") as tf:
        tf.add(win_dir, arcname=f"{winner}_adapter")
        for sub in ("teacher_7b", "student_3b_direct", "student_3b_distilled"):
            tf.add(
                WORK / "reports" / sub / "predictions.jsonl",
                arcname=f"reports/{sub}/predictions.jsonl",
            )

    raw_sum = summary_tar.read_bytes()
    b64_sum = base64.b64encode(raw_sum).decode("ascii")
    print(
        f"\n[done] elapsed={comparison['total_pipeline_seconds']}s "
        f"winner={winner} summary={len(raw_sum)}B adapter_tar={win_tar} ({win_tar.stat().st_size}B)",
        flush=True,
    )
    print(f"===PJ_SUMMARY_B64_BEGIN:{summary_tar.name}===", flush=True)
    for i in range(0, len(b64_sum), 100):
        print(b64_sum[i : i + 100], flush=True)
    print("===PJ_SUMMARY_B64_END===", flush=True)


if __name__ == "__main__":
    main()
