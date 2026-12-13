"""Test de bout en bout sur des images SYNTHÉTIQUES jouets (pas de vrais résultats !).

Sert uniquement à vérifier que la plomberie (inférence, gel, OOD, robustesse, sauvegardes)
fonctionne avant l'arrivée du vrai checkpoint de B.
"""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.evaluation.generalization import (
    check_no_leakage, compare_standard_ood, evaluate_ood, evaluate_split, freeze_protocol, verify_freeze,
)
from src.evaluation.metrics import metrics_from_dataframe
from src.evaluation.robustness import error_tables, run_robustness


def _make_images(root, n=12, size=64):
    rng = np.random.default_rng(0)
    rows, i = [], 0
    spec = {  # source: (label, bruit haute fréquence)
        "real": (0, 4), "genA": (1, 30), "genB": (1, 26), "genC": (1, 18),
    }
    for source, (label, noise) in spec.items():
        for k in range(n):
            base = rng.integers(60, 180, size=(1, 1, 3))
            arr = np.clip(base + rng.normal(0, noise, (size, size, 3)), 0, 255).astype(np.uint8)
            p = f"img/{source}_{k}.png"
            (root / "img").mkdir(exist_ok=True)
            Image.fromarray(arr).save(root / p)
            if source == "genC":
                split = "test_ood"
            elif source == "real":
                split = ["train", "val", "test_standard", "test_ood"][k % 4]
            else:
                split = ["train", "val", "test_standard"][k % 3]
            rows.append(dict(image_id=f"{source}_{k}", path=p, label=label, source=source, split=split))
            i += 1
    return pd.DataFrame(rows)


def toy_predict(img):  # score = énergie haute fréquence (classifieur jouet)
    a = np.asarray(img.convert("L").resize((64, 64)), dtype=np.float32)
    hf = np.abs(np.diff(a, axis=1)).mean()
    return float(1 / (1 + np.exp(-(hf - 12) / 3)))


def test_full_pipeline(tmp_path):
    manifest = _make_images(tmp_path)
    manifest.to_csv(tmp_path / "manifest.csv", index=False)
    res = tmp_path / "results"
    ckpt = tmp_path / "ckpt.bin"
    ckpt.write_bytes(b"fake-checkpoint")

    check_no_leakage(manifest, ["genC"])
    with pytest.raises(RuntimeError):
        check_no_leakage(pd.concat([manifest, manifest.assign(split="train", image_id="x", source="genC")]), ["genC"])

    std = evaluate_split(manifest, "test_standard", toy_predict, 0.5, "toy", "standard", tmp_path, res)
    assert std["metrics"]["n"] > 0
    # recalcul depuis le CSV sauvegardé == métriques directes (critère de fin)
    saved = pd.read_csv(res / "predictions" / "standard_toy_predictions.csv")
    assert metrics_from_dataframe(saved)["accuracy"] == pytest.approx(std["metrics"]["accuracy"])

    freeze = tmp_path / "freeze.json"
    freeze_protocol(ckpt, 0.5, tmp_path / "manifest.csv", ["genC"], "toy", freeze, "toy")
    ood = evaluate_ood(manifest, toy_predict, freeze, tmp_path, res)
    assert ood["metrics"]["n"] > 0
    assert not compare_standard_ood(res).empty

    ckpt.write_bytes(b"modified")  # le checkpoint change -> OOD doit refuser
    with pytest.raises(RuntimeError):
        verify_freeze(freeze)

    table = run_robustness(manifest, "test_standard", toy_predict, 0.5, "toy", root=tmp_path, results_dir=res)
    assert len(table) >= 7 and (res / "figures" / "robustness_toy.png").exists()
    assert "false_positives" in error_tables(ood["predictions"])
