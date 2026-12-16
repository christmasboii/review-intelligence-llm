"""LLM aspect + sentiment tagging, 20 reviews per call, validated with Pydantic.

python -m src.tag_llm gold     -> tags the 200 hand-labelled reviews (for the F1 eval)
python -m src.tag_llm sample   -> tags the 6,000-review analysis sample
"""
from __future__ import annotations

import json
import sys
import time
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ValidationError

from src.config import ASPECTS, DATA, GEMINI_MODEL
from src.llm import STATS, LLMError, generate_json

Aspect = Literal[tuple(ASPECTS)]  # type: ignore[valid-type]
Sentiment = Literal["positive", "negative", "mixed"]
BATCH = 20

GUIDE = """Annotation guideline:
- Tag an aspect only when the review evaluates it (an opinion or an experience), not when it is just mentioned.
- fit, size, length, amount, number of pieces -> size_quantity
- feel, comfort, weight, thickness, greasiness, consistency -> texture
- how long it lasts or stays on, breaking, shedding, tangling, falling apart, battery life -> quality_durability
- whether it does its job / gives results -> effectiveness
- colour, shade, look, 'not like the picture' (looks) -> appearance
- wrong or missing item, shipping speed, returns, refunds, seller service -> delivery
- container, cap, pump, arrived broken/leaking, box -> packaging
- fake, expired, old stock, 'not human hair', different formula from the real one -> authenticity
- irritation, rash, burning, breakouts, or explicitly NO irritation -> skin_hair_reaction
- price, worth the money, cheap/expensive -> value
- easy/hard to apply or use, instructions, messy -> ease_of_use
- sentiment 'mixed' when the same aspect gets both praise and criticism.
- A review can have zero aspects (generic praise like 'love it' only)."""

PROMPT = """You tag Amazon beauty product reviews with aspects and sentiment.
Aspects: {aspects}

{guide}

Return JSON: {{"results": [{{"id": str, "aspects": [{{"aspect": str, "sentiment": "positive"|"negative"|"mixed"}}]}}]}}
with one entry per review id, in the same order.

Reviews:
{reviews}
"""


class AspectTag(BaseModel):
    aspect: Aspect
    sentiment: Sentiment


class ReviewTags(BaseModel):
    id: str
    aspects: list[AspectTag]


def tag_batch(batch: pd.DataFrame, id_col: str) -> tuple[list[dict], dict]:
    # the star rating is deliberately NOT shown: tags must come from the text alone, or regressing stars on them is circular
    reviews = "\n".join(f"[{getattr(r, id_col)}] {r.title}. {r.text}" for r in batch.itertuples())
    prompt = PROMPT.format(aspects="; ".join(f"{k} = {v}" for k, v in ASPECTS.items()), guide=GUIDE, reviews=reviews)
    rec = generate_json(prompt)
    out, invalid = [], 0
    raw = rec["output"].get("results", []) if isinstance(rec["output"], dict) else []
    want = set(batch[id_col])
    for item in raw:
        try:
            rt = ReviewTags.model_validate(item)
        except ValidationError:
            invalid += 1
            # keep the valid tags of a partly invalid item
            good = []
            for a in item.get("aspects", []) if isinstance(item, dict) else []:
                try:
                    good.append(AspectTag.model_validate(a))
                except ValidationError:
                    pass
            if not isinstance(item, dict) or "id" not in item:
                continue
            rt = ReviewTags(id=str(item["id"]), aspects=good)
        if rt.id in want:
            out.append({"id": rt.id, "aspects": {a.aspect: a.sentiment for a in rt.aspects}})
    meta = {"items_returned": len(raw), "items_invalid": invalid, "missing": len(want - {o["id"] for o in out}),
            "latency_s": rec["latency_s"], "in_tokens": rec["in_tokens"], "out_tokens": rec["out_tokens"],
            "model": rec["model"]}
    return out, meta


def run(which: str):
    df = pd.read_parquet(DATA / ("gold_sample.parquet" if which == "gold" else "sample.parquet"))
    id_col = "gid" if which == "gold" else "review_id"
    if which != "gold":
        df = df.assign(sid=[f"r{i:05d}" for i in range(len(df))])
        id_col = "sid"
    out_path = DATA / f"llm_tags_{which}_{GEMINI_MODEL}.jsonl"
    meta_path = DATA / f"llm_meta_{which}_{GEMINI_MODEL}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in open(out_path, encoding="utf-8")}
    todo = df[~df[id_col].isin(done)]
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as fo, open(meta_path, "a", encoding="utf-8") as fm:
        for i in range(0, len(todo), BATCH):
            b = todo.iloc[i:i + BATCH]
            try:
                tags, meta = tag_batch(b, id_col)
            except LLMError as e:
                print("batch failed:", str(e)[:120], flush=True)
                if "quota" in str(e):
                    break
                continue
            for t in tags:
                fo.write(json.dumps(t) + "\n")
            fm.write(json.dumps(meta) + "\n")
            fo.flush()
            fm.flush()
            print(f"{which}: {i + len(b)}/{len(todo)} ({time.time() - t0:.0f}s) {meta}", flush=True)
    print(STATS)


if __name__ == "__main__":
    run(sys.argv[1])
