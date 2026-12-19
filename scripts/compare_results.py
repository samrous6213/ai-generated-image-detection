"""Compare deux dossiers de résultats (ex. results_v2_final vs results) : écart maximal par tableau.

  python scripts/compare_results.py results_v2_final results
Les tableaux comparés : results/tables/*.csv (colonnes numériques, lignes alignées par ordre).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

a, b = Path(sys.argv[1]), Path(sys.argv[2])
worst, n_ok, n_bad = 0.0, 0, 0
for fa in sorted((a / "tables").glob("*.csv")):
    fb = b / "tables" / fa.name
    if not fb.exists():
        print(f"ABSENT dans {b.name} : {fa.name}"); n_bad += 1; continue
    da, db = pd.read_csv(fa), pd.read_csv(fb)
    if da.shape != db.shape:
        print(f"FORME DIFFÉRENTE : {fa.name} {da.shape} vs {db.shape}"); n_bad += 1; continue
    num = [c for c in da.columns if pd.api.types.is_numeric_dtype(da[c]) and c in db.columns]
    diff = max((np.nanmax(np.abs(da[c].to_numpy(float) - db[c].to_numpy(float))) for c in num), default=0.0)
    txt = [c for c in da.columns if c not in num and c in db.columns]
    same_txt = all(da[c].astype(str).equals(db[c].astype(str)) for c in txt)
    worst = max(worst, diff)
    ok = diff < 1e-9 and same_txt
    n_ok += ok; n_bad += (not ok)
    print(f"{'identique' if ok else 'DIFFÉRENT':10s} {fa.name:60s} écart max = {diff:.2e}{'' if same_txt else '  (texte différent)'}")
print(f"\n{n_ok} tableaux identiques, {n_bad} différents | écart numérique maximal : {worst:.2e}")