"""Distil the LLM into a free model: TF-IDF + one logistic regression per (aspect, sentiment) label,
trained on the LLM's tags of the 6,000-review sample, tested on the 200 hand labels.
python -m src.distill
"""
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from evals.f1 import score
from src.config import ASPECTS, DATA, EXPORTS, GEMINI_MODEL, REPORTS, SENTIMENTS
from src.labels import load_gold


def main():
    s = pd.read_parquet(DATA / "sample.parquet")
    s = s.assign(sid=[f"r{i:05d}" for i in range(len(s))])
    tags = {}
    for line in open(DATA / f"llm_tags_sample_{GEMINI_MODEL}.jsonl", encoding="utf-8"):
        d = json.loads(line)
        tags[d["id"]] = d["aspects"]
    s = s[s.sid.isin(tags)]
    text = (s.title + ". " + s.text).tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    X = vec.fit_transform(text)
    g = pd.read_parquet(DATA / "gold_sample.parquet")
    Xg = vec.transform((g.title + ". " + g.text).tolist())
    pred = {gid: {} for gid in g.gid}
    for a in ASPECTS:
        y = np.array([tags[i].get(a, "none") for i in s.sid])
        if (y != "none").sum() < 20:
            continue
        clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")
        clf.fit(X, y)
        for gid, lab in zip(g.gid, clf.predict(Xg)):
            if lab in SENTIMENTS:
                pred[gid][a] = lab
    res = score(load_gold(), pred)
    out = {k: v for k, v in res.items() if k != "per_aspect"}
    out["train_reviews"] = len(s)
    res["per_aspect"].to_csv(EXPORTS / "f1_per_aspect_distilled.csv", index=False)
    (REPORTS / "f1_distilled.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
