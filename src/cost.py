"""Cost and speed per 1,000 reviews for each tagger. python -m src.cost"""
import json
import time

import pandas as pd

from src.baseline import tag
from src.config import DATA, REPORTS


def main():
    out = {}
    for p in sorted(DATA.glob("llm_meta_*.jsonl")):
        m = pd.read_json(p, lines=True)
        if m.empty:
            continue
        n = int(m.items_returned.sum()) or 1
        model = p.stem.split("_", 3)[-1]
        which = p.stem.split("_")[2]
        out[f"{model} ({which})"] = {
            "reviews": int(n), "calls_per_1k": round(1000 * len(m) / n, 1),
            "input_tokens_per_1k": int(1000 * m.in_tokens.sum() / n),
            "output_tokens_per_1k": int(1000 * m.out_tokens.sum() / n),
            "api_seconds_per_1k": round(1000 * m.latency_s.sum() / n), "price_on_free_tier_usd": 0}
    s = pd.read_parquet(DATA / "sample.parquet").head(1000)
    t = time.perf_counter()
    for r in s.itertuples():
        tag(r.title, r.text)
    out["keyword baseline"] = {"reviews": 1000, "cpu_seconds_per_1k": round(time.perf_counter() - t, 2), "price_usd": 0}
    (REPORTS / "cost.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
