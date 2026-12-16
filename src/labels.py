"""Parse the hand-label file into {gid: {aspect: sentiment}}."""
from src.config import ROOT

CODES = {"sc": "scent", "ef": "effectiveness", "tx": "texture", "rx": "skin_hair_reaction", "pk": "packaging",
         "va": "value", "qd": "quality_durability", "dl": "delivery", "au": "authenticity", "sz": "size_quantity",
         "eu": "ease_of_use", "ap": "appearance"}
SIGNS = {"+": "positive", "-": "negative", "~": "mixed"}


def load_gold(path=ROOT / "evals" / "gold_labels_raw.txt") -> dict[str, dict[str, str]]:
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        gid, *toks = line.split()
        labels = {}
        for t in toks:
            if t == "-":
                continue
            code, sign = t[:2], t[2:]
            if code not in CODES or sign not in SIGNS:
                raise ValueError(f"bad token {t!r} in {gid}")
            if CODES[code] in labels:
                raise ValueError(f"duplicate aspect {code} in {gid}")
            labels[CODES[code]] = SIGNS[sign]
        out[gid] = labels
    return out


if __name__ == "__main__":
    from collections import Counter
    g = load_gold()
    print(len(g), "reviews;", sum(len(v) for v in g.values()), "aspect labels")
    print(Counter(a for v in g.values() for a in v).most_common())
    print(Counter(s for v in g.values() for s in v.values()))
