"""Score the LLM tags of the 200 hand-labelled reviews. python -m evals.eval_llm"""
import json

import pandas as pd

from evals.f1 import score
from src.config import DATA, EXPORTS, GEMINI_MODEL, REPORTS
from src.labels import load_gold

gold = load_gold()
pred = {}
for line in open(DATA / f"llm_tags_gold_{GEMINI_MODEL}.jsonl", encoding="utf-8"):
    d = json.loads(line)
    pred[d["id"]] = d["aspects"]
meta = pd.read_json(DATA / f"llm_meta_gold_{GEMINI_MODEL}.jsonl", lines=True)
s = score(gold, pred)
res = {k: v for k, v in s.items() if k != "per_aspect"}
res.update({"model": GEMINI_MODEL, "reviews_tagged": len(pred), "calls": len(meta),
            "invalid_items": int(meta.items_invalid.sum()), "missing_items": int(meta.missing.sum()),
            "in_tokens_per_review": round(meta.in_tokens.sum() / max(len(pred), 1)),
            "out_tokens_per_review": round(meta.out_tokens.sum() / max(len(pred), 1)),
            "seconds_per_review": round(meta.latency_s.sum() / max(len(pred), 1), 3)})
s["per_aspect"].to_csv(EXPORTS / f"f1_per_aspect_llm_{GEMINI_MODEL}.csv", index=False)
(REPORTS / f"f1_llm_{GEMINI_MODEL}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))
print(s["per_aspect"].to_string())
