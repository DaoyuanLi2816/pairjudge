"""Tests for temperature scaling calibration and calibration error diagnostics."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pairjudge import (
    apply_temperature,
    calibrate_bundle,
    expected_calibration_error,
    fit_swap_temperature,
    fit_temperature,
)
from pairjudge.artifacts import read_manifest
from pairjudge.judge import swap_average


def test_fit_temperature_recovers_overconfident_scale():
    rng = np.random.default_rng(7)
    n = 400
    true_logits = rng.normal(0.0, 1.0, size=(n, 3))
    true_probs = apply_temperature(true_logits, 1.0)
    labels = np.array([rng.choice(3, p=row) for row in true_probs])

    # Overconfident logits scaled up by 2.5x
    overconfident = true_logits * 2.5
    fit = fit_temperature(overconfident, labels)
    assert 1.8 < fit["temperature"] < 3.4
    assert fit["nll_after"] < fit["nll_before"]
    assert fit["ece_after"] < fit["ece_before"]
    assert fit["validation_rows"] == n


def test_apply_temperature_preserves_argmax_and_swap_equivariance():
    logits_ab = np.array([[1.2, -0.3, 0.1], [-0.4, 0.9, 0.2]], dtype=np.float32)
    logits_ba = logits_ab[:, [1, 0, 2]]
    t = 1.75
    p_ab = apply_temperature(logits_ab, t)
    p_ba = apply_temperature(logits_ba, t)
    assert np.array_equal(p_ab.argmax(1), apply_temperature(logits_ab, 1.0).argmax(1))
    avg_1 = swap_average(p_ab, p_ba)
    avg_2 = swap_average(p_ba, p_ab)[:, [1, 0, 2]]
    assert np.max(np.abs(avg_1 - avg_2)) == 0.0


def test_expected_calibration_error_bounds_and_validation():
    probs = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    labels = np.array([0, 1, 2])
    diag = expected_calibration_error(probs, labels, n_bins=10)
    assert 0.0 <= diag["ece"] <= 1.0
    assert 0.0 <= diag["mce"] <= 1.0
    assert diag["rows"] == 3
    with pytest.raises(ValueError):
        apply_temperature(np.zeros((2, 3)), temperature=0.0)
    with pytest.raises(ValueError):
        apply_temperature(np.zeros((2, 3)), temperature=-1.0)


@pytest.mark.parametrize(
    "bad_labels",
    [
        [1.9],
        [-0.1],
        [np.nan],
        [np.inf],
        [True],
        [False],
        ["1"],
        [1 + 0j],
    ],
)
def test_calibration_rejects_invalid_hard_labels(bad_labels):
    logits = np.array([[0.0, 2.0, 1.0]])
    probs = apply_temperature(logits)
    with pytest.raises(ValueError, match="hard labels"):
        expected_calibration_error(probs, bad_labels)
    with pytest.raises(ValueError, match="hard labels"):
        fit_temperature(logits, bad_labels)
    with pytest.raises(ValueError, match="hard labels"):
        fit_swap_temperature(logits, logits[:, [1, 0, 2]], bad_labels)


@pytest.mark.parametrize(
    "bad_soft_labels",
    [
        [[0.5, 0.5, 0.5]],
        [[-0.2, 1.0, 0.2]],
        [[np.nan, 0.5, 0.5]],
        [[0.5, 0.5]],
    ],
)
def test_calibration_rejects_invalid_soft_labels(bad_soft_labels):
    logits = np.array([[0.0, 2.0, 1.0]])
    probs = apply_temperature(logits)
    with pytest.raises(ValueError, match="labels"):
        expected_calibration_error(probs, bad_soft_labels)
    with pytest.raises(ValueError, match="labels"):
        fit_temperature(logits, bad_soft_labels)
    with pytest.raises(ValueError, match="labels"):
        fit_swap_temperature(logits, logits[:, [1, 0, 2]], bad_soft_labels)


def test_calibration_accepts_integral_float_and_valid_soft_labels():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    diag_int = expected_calibration_error(probs, [0, 1])
    diag_flt = expected_calibration_error(probs, [0.0, 1.0])
    diag_soft = expected_calibration_error(probs, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert diag_int == diag_flt == diag_soft


def test_calibrate_bundle_persists_manifest_and_validates(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"fake-safetensors")
    from pairjudge.artifacts import sha256

    manifest = {
        "format_version": 1,
        "library_version": "0.4.0",
        "author": "Daoyuan Li",
        "artifact_type": "full",
        "packer": {"max_length": 256, "packing_format": "balanced_v2"},
        "label_order": ["a_wins", "b_wins", "tie"],
        "tokenizer": {"pad_token_id": 0},
        "model_config": {},
        "inference": {"dtype": "float32", "heuristics": "none", "calibration": None},
        "training": {"optimizer_steps": 5, "head_changed": True},
        "source": {},
        "dependencies": {},
        "files": {"model.safetensors": sha256(weights)},
    }
    (tmp_path / "pairjudge.json").write_text(json.dumps(manifest), encoding="utf-8")

    updated = calibrate_bundle(
        tmp_path,
        1.42,
        fit_summary={"validation_rows": 769, "nll_before": 1.0, "nll_after": 0.95},
    )
    assert updated["inference"]["calibration"]["method"] == "temperature_scaling"
    assert updated["inference"]["calibration"]["temperature"] == pytest.approx(1.42)
    assert read_manifest(tmp_path)["inference"]["calibration"]["validation_rows"] == 769


def test_fit_swap_temperature_avoids_oversmoothing_dual_pass_predictions():
    rng = np.random.default_rng(19)
    n = 500
    true_logits = rng.normal(0.0, 1.0, size=(n, 3))
    true_probs = apply_temperature(true_logits, 1.0)
    labels = np.array([rng.choice(3, p=row) for row in true_probs])

    # Add opposing presentation-order bias + noise so single-pass logits appear
    # overconfident while swap averaging already cancels much of the variance.
    order_bias = np.array([0.8, -0.8, 0.0])
    logits_ab = true_logits * 1.4 + order_bias + rng.normal(0.0, 0.6, size=(n, 3))
    logits_ba = (
        true_logits[:, [1, 0, 2]] * 1.4 + order_bias + rng.normal(0.0, 0.6, size=(n, 3))
    )

    single_fit = fit_temperature(logits_ab, labels)
    swap_fit = fit_swap_temperature(logits_ab, logits_ba, labels)
    assert swap_fit["method"] == "swap_temperature_scaling"
    assert swap_fit["nll_after"] <= swap_fit["nll_before"]
    assert swap_fit["temperature"] < single_fit["temperature"]
