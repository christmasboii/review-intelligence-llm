"""Build the analysis sample and the gold-label sample from the raw All_Beauty file. python -m src.sample"""
import json
import re

import pandas as pd

from src.config import DATA, N_GOLD, N_SAMPLE, RAW, SEED


def clean(t: str) -> str:
    t = re.sub(r"<br\s*/?>", " ", t or "")
    return re.sub(r"\s+", " ", t).strip()


def main():
    rows = []
    with open(RAW, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ts = pd.Timestamp(r["timestamp"], unit="ms")
            if ts.year < 2019:
                continue
            text = clean(r["text"])
            nw = len(text.split())
            if 15 <= nw <= 250:
                rows.append({"user_id": r["user_id"], "asin": r["asin"], "parent_asin": r["parent_asin"],
                             "timestamp": r["timestamp"], "rating": int(r["rating"]), "title": clean(r["title"]),
                             "text": text, "helpful_vote": r["helpful_vote"], "verified": r["verified_purchase"]})
    df = pd.DataFrame(rows).drop_duplicates(["user_id", "asin", "timestamp"])
    df["review_id"] = df.user_id.str[-10:] + "_" + df.asin + "_" + df.timestamp.astype(str)
    print("eligible reviews (2019+, 15-250 words):", len(df))
    print(df.rating.value_counts(normalize=True).sort_index().round(3).to_dict())
    sample = df.sample(N_SAMPLE, random_state=SEED)
    rest = df.drop(sample.index)
    # gold set: 40 per star so negative reviews (rarer) are well represented
    gold = rest.groupby("rating").sample(N_GOLD // 5, random_state=SEED)
    gold = gold.sample(frac=1, random_state=SEED)
    sample.to_parquet(DATA / "sample.parquet", index=False)
    gold.to_parquet(DATA / "gold_sample.parquet", index=False)
    print("sample", len(sample), "gold", len(gold))


if __name__ == "__main__":
    main()
