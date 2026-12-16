"""What drives star ratings? Regress stars on aspect sentiment, then rank aspects by impact.

python -m src.analyze llm       (LLM tags, the main result)
python -m src.analyze baseline  (keyword tags, for comparison)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.config import ASPECTS, DATA, EXPORTS, GEMINI_MODEL, REPORTS


def load_tags(source: str) -> pd.DataFrame:
    s = pd.read_parquet(DATA / "sample.parquet")
    s = s.assign(sid=[f"r{i:05d}" for i in range(len(s))])
    if source == "baseline":
        from src.baseline import tag
        tags = {r.sid: tag(r.title, r.text) for r in s.itertuples()}  # text only, no star fallback
    else:
        path = DATA / f"llm_tags_sample_{GEMINI_MODEL}.jsonl"
        tags = {}
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            tags[d["id"]] = d["aspects"]
        s = s[s.sid.isin(tags)]
    for a in ASPECTS:
        col = s.sid.map(lambda i, a=a: tags.get(i, {}).get(a))
        s[f"{a}_pos"] = (col == "positive").astype(int)
        s[f"{a}_neg"] = (col == "negative").astype(int)
        s[f"{a}_mix"] = (col == "mixed").astype(int)
    return s


def drivers(s: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    X = s[[c for c in s.columns if c.endswith(("_pos", "_neg", "_mix"))]]
    X = X.loc[:, X.sum() >= 15]  # drop features too rare to estimate
    model = sm.OLS(s.rating.astype(float), sm.add_constant(X)).fit(cov_type="HC3")
    rows = []
    for a in ASPECTS:
        for pol in ("pos", "neg", "mix"):
            c = f"{a}_{pol}"
            if c not in model.params:
                continue
            share = s[c].mean()
            rows.append({"aspect": a, "polarity": pol, "coef_stars": model.params[c],
                         "ci_low": model.conf_int().loc[c, 0], "ci_high": model.conf_int().loc[c, 1],
                         "p_value": model.pvalues[c], "share_of_reviews": share,
                         # stars lost (or gained) across all reviews = effect x how often it happens
                         "impact_stars_per_review": model.params[c] * share})
    d = pd.DataFrame(rows)
    fit = {"n": int(model.nobs), "r2": round(float(model.rsquared), 3), "adj_r2": round(float(model.rsquared_adj), 3),
           "intercept": round(float(model.params["const"]), 3), "features": int(X.shape[1])}
    return d, fit


def summary(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a in ASPECTS:
        m = s[[f"{a}_pos", f"{a}_neg", f"{a}_mix"]].sum(axis=1) > 0
        neg_share = s.loc[m, f"{a}_neg"].mean() if m.any() else np.nan
        rows.append({"aspect": a, "mention_rate": m.mean(), "neg_share_of_mentions": neg_share,
                     "mentions": int(m.sum()),
                     "avg_rating_when_negative": s.loc[s[f"{a}_neg"] == 1, "rating"].mean(),
                     "avg_rating_when_positive": s.loc[s[f"{a}_pos"] == 1, "rating"].mean()})
    return pd.DataFrame(rows).sort_values("mentions", ascending=False)


def main(source: str):
    s = load_tags(source)
    d, fit = drivers(s)
    summ = summary(s)
    REPORTS.mkdir(exist_ok=True)
    EXPORTS.mkdir(exist_ok=True)
    d.round(4).to_csv(EXPORTS / f"drivers_{source}.csv", index=False)
    summ.round(4).to_csv(EXPORTS / f"aspect_summary_{source}.csv", index=False)
    # monthly negative-share trend for the dashboard (aggregates only, no review text)
    s["month"] = pd.to_datetime(s.timestamp, unit="ms").dt.to_period("Q").astype(str)
    trend = []
    for a in ASPECTS:
        g = s.groupby("month")[f"{a}_neg"].mean().rename("neg_rate").reset_index().assign(aspect=a)
        trend.append(g)
    pd.concat(trend).round(4).to_csv(EXPORTS / f"aspect_trend_{source}.csv", index=False)
    (REPORTS / f"regression_{source}.json").write_text(json.dumps(fit, indent=2), encoding="utf-8")
    print(fit)
    print(d.sort_values("impact_stars_per_review").head(8).round(3).to_string())
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "llm")
