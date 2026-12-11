"""Test des métriques sur un petit exemple dont la réponse est connue à la main."""
import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    check_labels, choose_threshold_on_validation, compute_metrics,
    metrics_by_group, metrics_from_dataframe, scores_to_preds,
)

# 10 images : 5 real (0), 5 fake (1)
Y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
S = [0.1, 0.2, 0.3, 0.6, 0.4, 0.9, 0.8, 0.7, 0.4, 0.2]
# seuil 0.5 -> pred = 0,0,0,1,0, 1,1,1,0,0  => TN=4 FP=1 FN=2 TP=3


def test_known_example():
    pred = scores_to_preds(S, 0.5)
    m = compute_metrics(Y, pred, S)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (4, 1, 2, 3)
    assert m["accuracy"] == pytest.approx(0.7)
    assert m["precision"] == pytest.approx(3 / 4)
    assert m["recall"] == pytest.approx(3 / 5)
    assert m["f1"] == pytest.approx(2 * 0.75 * 0.6 / (0.75 + 0.6))
    # AUC calculée à la main : paires (fake, real) bien ordonnées / 25
    wins = sum((f > r) + 0.5 * (f == r) for f in S[5:] for r in S[:5])
    assert m["roc_auc"] == pytest.approx(wins / 25)


def test_auc_nan_if_single_class():
    m = compute_metrics([1, 1, 1], [1, 0, 1], [0.9, 0.2, 0.8])
    assert math.isnan(m["roc_auc"])


def test_bad_labels():
    with pytest.raises(ValueError):
        check_labels([0, 1, 2])


def test_perfect_and_inverted():
    assert compute_metrics([0, 1], [0, 1], [0.1, 0.9])["roc_auc"] == 1.0
    assert compute_metrics([0, 1], [1, 0], [0.9, 0.1])["roc_auc"] == 0.0


def test_threshold_on_validation_only():
    t = choose_threshold_on_validation(Y, S, "youden")
    assert 0 <= t <= 1


def test_group_and_recompute():
    df = pd.DataFrame({"label": Y, "score": S, "pred": scores_to_preds(S),
                       "source": ["real"] * 5 + ["genA"] * 3 + ["genB"] * 2})
    g = metrics_by_group(df, "source")
    assert set(g["source"]) == {"real", "genA", "genB"}
    assert metrics_from_dataframe(df)["accuracy"] == pytest.approx(0.7)


def test_frozen_settings(tmp_path):
    import json
    from src.evaluation.generalization import freeze_protocol, load_frozen_settings
    ck, mf = tmp_path / "m.pth", tmp_path / "m.csv"
    ck.write_bytes(b"abc"); mf.write_text("x")
    (tmp_path / "reports").mkdir()
    freeze_protocol(ck, 0.7, mf, ["glide"], "p", tmp_path / "reports" / "protocol_freeze_toy.json", "toy")
    fs = load_frozen_settings(ck, "toy", tmp_path)
    assert fs["threshold"] == 0.7 and fs["checkpoint_ok"]
    ck.write_bytes(b"changed")
    assert not load_frozen_settings(ck, "toy", tmp_path)["checkpoint_ok"]
    assert load_frozen_settings(ck, "autre", tmp_path) is None


def test_youden_threshold_is_true_optimum():
    """Le seuil de Youden doit maximiser TPR - FPR (vérifié par force brute)."""
    import numpy as np
    from src.evaluation.metrics import choose_threshold_on_validation
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(300), np.ones(300)].astype(int)
    s = np.r_[rng.beta(2, 8, 300), rng.beta(8, 2, 300)]

    def j(t):
        p = s >= t
        return p[y == 1].mean() - p[y == 0].mean()

    best = max(j(t) for t in np.unique(s))
    assert abs(j(choose_threshold_on_validation(y, s, "youden")) - best) < 1e-12