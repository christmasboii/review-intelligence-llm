"""Cheap baseline: aspect keywords + a small sentiment lexicon on the sentence that mentions the aspect,
falling back to the star rating (optional) when the sentence has no sentiment words. No model, no API, ~0 cost."""
from __future__ import annotations

import re

KEYWORDS = {
    "scent": r"smell|scent|fragrance|odou?r|stinks?|perfume",
    "effectiveness": r"\bworks?\b|\bworked\b|effective|results?|difference|did(n't| not) work|does(n't| not) work|helps?|helped|useless",
    "texture": r"textur|greasy|sticky|consisten|thick|thin\b|heavy|lightweight|soft|smooth|comfortable|uncomfortable|watery|runny|itchy",
    "skin_hair_reaction": r"irritat|rash|burn|breakout|broke me out|allerg|redness|sensitive skin|itch",
    "packaging": r"packag|bottle|\bcap\b|pump|container|leak|\bbox\b|\btin\b|compact",
    "value": r"price|money|worth|expensive|cheap(er)?\b|overpriced|value|\$\d|bargain|deal\b",
    "quality_durability": r"quality|durab|last(s|ed)?\b|lasting|broke|break|fell apart|falls? apart|shed|tangle|flimsy|sturdy|cheaply made|melt",
    "delivery": r"shipp|deliver|arriv|refund|return|seller|customer service|wrong (item|product)|missing|received",
    "authenticity": r"fake|counterfeit|expired|not genuine|knock ?off|human hair|authentic|not the same|old\b",
    "size_quantity": r"\bsize\b|small|big|large|tiny|length|long\b|short\b|\bfit(s)?\b|amount|quantity|ounce|\boz\b|pieces",
    "ease_of_use": r"easy|easier|difficult|hard to|simple to|instructions|apply|messy|struggle",
    "appearance": r"colou?r|shade|look(s|ed)?\b|pretty|cute|beautiful|picture|design|natural looking|pigment",
}
POS = r"\b(love[sd]?|great|good|nice|perfect|excellent|amazing|happy|pleased|best|awesome|wonderful|beautiful|soft|easy|works|recommend|lovely|fine|worth|sturdy|smooth|fresh|pleasant|cute|well)\b"
NEG = r"\b(not|no|never|bad|terrible|horrible|awful|worst|poor|disappoint\w*|cheap|broke|waste|hate|didn't|doesn't|don't|won't|can't|wasn't|too|hard|difficult|fake|greasy|flimsy|itchy|rash|burn\w*|smells? bad|rancid|unfortunately|problem)\b"
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _polarity(s: str) -> int:
    return len(re.findall(POS, s, re.I)) - len(re.findall(NEG, s, re.I))


def tag(title: str, text: str, rating: int | None = None) -> dict[str, str]:
    """rating=None: text only (use this for the star-rating regression, otherwise it is circular)."""
    sents = SENT_SPLIT.split(f"{title}. {text}")
    out = {}
    for aspect, pat in KEYWORDS.items():
        hits = [s for s in sents if re.search(pat, s, re.I)]
        if not hits:
            continue
        pols = [_polarity(s) for s in hits]
        if any(p > 0 for p in pols) and any(p < 0 for p in pols):
            out[aspect] = "mixed"
        elif sum(pols) > 0:
            out[aspect] = "positive"
        elif sum(pols) < 0:
            out[aspect] = "negative"
        else:
            if rating is None:
                out[aspect] = "mixed"
            else:
                out[aspect] = "positive" if rating >= 4 else "negative" if rating <= 2 else "mixed"
    return out
