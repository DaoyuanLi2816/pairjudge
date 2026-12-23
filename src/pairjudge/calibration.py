"""Post-hoc temperature scaling calibration and calibration error diagnostics.

Pure NumPy implementation (zero heavy dependencies) so calibration fits and
diagnostics work in both core and ``pairjudge[judge]`` / ``pairjudge[train]``
environments. Scalar temperature scaling divides logits by ``T > 0`` before
softmax, preserving exact swap equivariance and argmax verdict ordering while
improving probability calibration (log-loss, Brier score, and ECE).
"""

from __future__ import annotations

import json
import math
import os
import uuid
from pathlib import Path

import numpy as np

from .validation import probabilities

TEMPERATURE_MIN = 0.05
TEMPERATURE_MAX = 20.0


def validate_temperature(temperature: float) -> float:
    """Validate a scalar temperature parameter."""
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError("temperature must be a finite positive number")
    value = float(temperature)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("temperature must be a finite positive number")
    return value


def apply_temperature(logits, temperature: float = 1.0) -> np.ndarray:
    """Return calibrated 3-class probabilities ``softmax(logits / temperature)``."""
    temp = validate_temperature(temperature)
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
        raise ValueError("logits must be a finite (N, 3) array")
    scaled = arr / temp
    shifted = scaled - scaled.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32)
    probabilities(probs, "calibrated probabilities")
    return probs


def _nll(logits: np.ndarray, targets: np.ndarray, log_temp: float) -> float:
    temp = math.exp(log_temp)
    scaled = logits / temp
    shifted = scaled - scaled.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    return float(-(targets * log_probs).sum(axis=-1).mean())


def expected_calibration_error(probs, labels, n_bins: int = 15) -> dict:
    """Compute top-label ECE, MCE, Brier score (3-class sum), and log-loss."""
    if not isinstance(n_bins, int) or n_bins <= 0:
        raise ValueError("n_bins must be a positive integer")
    p = probabilities(probs, "probabilities").astype(np.float64)
    y = np.asarray(labels)
    if y.ndim == 2:
        if y.shape != p.shape:
            raise ValueError("soft labels shape must match probabilities")
        hard = y.argmax(axis=1)
        targets = y.astype(np.float64)
    else:
        if y.ndim != 1 or len(y) != len(p):
            raise ValueError("labels must be 1D with the same length as probabilities")
        hard = y.astype(int)
        if np.any((hard < 0) | (hard >= 3)):
            raise ValueError("hard labels must be in {0, 1, 2}")
        targets = np.eye(3, dtype=np.float64)[hard]
    if len(p) == 0:
        raise ValueError("calibration diagnostics require at least one row")

    confidences = p.max(axis=1)
    correctness = (p.argmax(axis=1) == hard).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    n = len(p)
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (confidences >= lo) & (
            confidences <= hi if idx == n_bins - 1 else confidences < hi
        )
        count = int(mask.sum())
        if count == 0:
            continue
        gap = abs(float(correctness[mask].mean()) - float(confidences[mask].mean()))
        ece += (count / n) * gap
        mce = max(mce, gap)

    nll = float(-(targets * np.log(np.clip(p, 1e-15, 1.0))).sum(axis=1).mean())
    brier = float(((p - targets) ** 2).sum(axis=1).mean())
    return {
        "rows": n,
        "n_bins": n_bins,
        "ece": float(ece),
        "mce": float(mce),
        "brier_sum_three_classes": brier,
        "log_loss": nll,
    }


def _swap_probs(
    logits_ab: np.ndarray, logits_ba: np.ndarray, temp: float
) -> np.ndarray:
    p_ab = apply_temperature(logits_ab, temp).astype(np.float64)
    p_ba = apply_temperature(logits_ba, temp).astype(np.float64)
    return 0.5 * (p_ab + p_ba[:, [1, 0, 2]])


def _swap_nll(
    logits_ab: np.ndarray,
    logits_ba: np.ndarray,
    targets: np.ndarray,
    log_temp: float,
) -> float:
    probs = _swap_probs(logits_ab, logits_ba, math.exp(log_temp))
    return float(-(targets * np.log(np.clip(probs, 1e-15, 1.0))).sum(axis=-1).mean())


def _optimize_log_temp(loss_fn, lo_t: float, hi_t: float) -> float:
    lo_x, hi_x = math.log(lo_t), math.log(hi_t)
    grid = np.linspace(lo_x, hi_x, 201)
    losses = [loss_fn(float(x)) for x in grid]
    best_idx = int(np.argmin(losses))
    a = float(grid[max(0, best_idx - 1)])
    b = float(grid[min(len(grid) - 1, best_idx + 1)])

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = loss_fn(c)
    fd = loss_fn(d)
    for _ in range(80):
        if abs(b - a) < 1e-10:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = loss_fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = loss_fn(d)
    return math.exp(0.5 * (a + b))


def _coerce_targets(labels, n_rows: int) -> np.ndarray:
    y = np.asarray(labels)
    if y.ndim == 2:
        if y.shape != (n_rows, 3):
            raise ValueError("soft labels shape must match logits")
        return probabilities(y, "labels").astype(np.float64)
    if y.ndim == 1 and len(y) == n_rows:
        hard = y.astype(int)
        if np.any((hard < 0) | (hard >= 3)):
            raise ValueError("hard labels must be in {0, 1, 2}")
        return np.eye(3, dtype=np.float64)[hard]
    raise ValueError("labels must be 1D hard indices or (N, 3) soft probabilities")


def fit_temperature(
    logits,
    labels,
    *,
    min_temp: float = TEMPERATURE_MIN,
    max_temp: float = TEMPERATURE_MAX,
    n_bins: int = 15,
) -> dict:
    """Fit scalar temperature ``T`` minimizing validation negative log-loss.

    Uses deterministic coarse log-grid search followed by golden-section
    refinement (NLL is smooth and unimodal in ``1/T`` for temperature scaling).
    Always fit on a held-out validation split, never on test data.
    """
    lo_t = validate_temperature(min_temp)
    hi_t = validate_temperature(max_temp)
    if lo_t >= hi_t:
        raise ValueError("min_temp must be strictly less than max_temp")

    arr = np.asarray(logits, dtype=np.float64)
    if (
        arr.ndim != 2
        or arr.shape[1] != 3
        or len(arr) == 0
        or not np.isfinite(arr).all()
    ):
        raise ValueError("logits must be a non-empty finite (N, 3) array")
    targets = _coerce_targets(labels, len(arr))

    best_temp = _optimize_log_temp(lambda x: _nll(arr, targets, x), lo_t, hi_t)
    before = expected_calibration_error(
        apply_temperature(arr, 1.0), labels, n_bins=n_bins
    )
    after = expected_calibration_error(
        apply_temperature(arr, best_temp), labels, n_bins=n_bins
    )
    return {
        "method": "temperature_scaling",
        "temperature": round(float(best_temp), 6),
        "validation_rows": len(arr),
        "nll_before": before["log_loss"],
        "nll_after": after["log_loss"],
        "brier_before": before["brier_sum_three_classes"],
        "brier_after": after["brier_sum_three_classes"],
        "ece_before": before["ece"],
        "ece_after": after["ece"],
    }


def fit_swap_temperature(
    logits_ab,
    logits_ba,
    labels,
    *,
    min_temp: float = TEMPERATURE_MIN,
    max_temp: float = TEMPERATURE_MAX,
    n_bins: int = 15,
) -> dict:
    """Fit scalar temperature ``T`` directly for swap-averaged inference.

    Minimizes validation NLL of ``0.5 * (softmax(z_ab / T) + swap(softmax(z_ba / T)))``.
    Because swap averaging already reduces variance and softens extreme single-pass
    probabilities, fitting ``T`` on single-pass logits alone can over-smooth
    swap-averaged outputs; this function calibrates the deployed swap-average path.
    """
    lo_t = validate_temperature(min_temp)
    hi_t = validate_temperature(max_temp)
    if lo_t >= hi_t:
        raise ValueError("min_temp must be strictly less than max_temp")

    ab = np.asarray(logits_ab, dtype=np.float64)
    ba = np.asarray(logits_ba, dtype=np.float64)
    if (
        ab.ndim != 2
        or ab.shape[1] != 3
        or len(ab) == 0
        or ba.shape != ab.shape
        or not np.isfinite(ab).all()
        or not np.isfinite(ba).all()
    ):
        raise ValueError(
            "logits_ab and logits_ba must be matching finite (N, 3) arrays"
        )
    targets = _coerce_targets(labels, len(ab))

    best_temp = _optimize_log_temp(lambda x: _swap_nll(ab, ba, targets, x), lo_t, hi_t)
    before = expected_calibration_error(_swap_probs(ab, ba, 1.0), labels, n_bins=n_bins)
    after = expected_calibration_error(
        _swap_probs(ab, ba, best_temp), labels, n_bins=n_bins
    )
    return {
        "method": "swap_temperature_scaling",
        "temperature": round(float(best_temp), 6),
        "validation_rows": len(ab),
        "nll_before": before["log_loss"],
        "nll_after": after["log_loss"],
        "brier_before": before["brier_sum_three_classes"],
        "brier_after": after["brier_sum_three_classes"],
        "ece_before": before["ece"],
        "ece_after": after["ece"],
    }


def calibrate_bundle(
    bundle_dir, temperature: float, *, fit_summary: dict | None = None
) -> dict:
    """Persist validated temperature-scaling metadata into a saved judge bundle."""
    from .artifacts import MANIFEST, read_manifest

    folder = Path(bundle_dir).resolve()
    metadata = read_manifest(folder)
    temp = validate_temperature(temperature)
    calibration = {"method": "temperature_scaling", "temperature": round(temp, 6)}
    if fit_summary:
        for key, value in fit_summary.items():
            if key not in ("method", "temperature"):
                calibration[key] = value
    metadata = dict(metadata)
    inference = dict(metadata.get("inference", {}))
    inference["calibration"] = calibration
    metadata["inference"] = inference

    tmp = folder / f".{MANIFEST}.tmp-{uuid.uuid4().hex}"
    tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(tmp, folder / MANIFEST)
    return read_manifest(folder)
