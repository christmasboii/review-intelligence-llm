"""python -m evals.eval_baseline"""
import json

import pandas as pd

from evals.f1 import score
from src.baseline import tag
from src.config import DATA, EXPORTS, REPORTS
from src.labels import load_gold

gold = load_gold()
g = pd.read_parquet(DATA / "gold_sample.parquet")
out = {}
for name, use_rating in (("baseline_text_only", False), ("baseline_with_star_fallback", True)):
    pred = {r.gid: tag(r.title, r.text, r.rating if use_rating else None) for r in g.itertuples()}
    s = score(gold, pred)
    out[name] = {k: v for k, v in s.items() if k != "per_aspect"}
    s["per_aspect"].to_csv(EXPORTS / f"f1_per_aspect_{name}.csv", index=False)
    print(name, out[name])
REPORTS.mkdir(exist_ok=True)
(REPORTS / "f1_baseline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
