"""Score predicted aspect tags against the hand labels.

aspect F1      : is the aspect present? (micro over all review x aspect cells)
aspect+sent F1 : aspect present AND same sentiment
kappa          : Cohen's kappa for aspect presence, per aspect, between predictor and gold
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.config import ASPECTS


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f, 3)


def score(gold: dict[str, dict], pred: dict[str, dict]) -> dict:
    ids = sorted(gold)
    tp = fp = fn = tps = fps = fns = 0
    per = []
    for a in ASPECTS:
        g = [a in gold[i] for i in ids]
        p = [a in pred.get(i, {}) for i in ids]
        atp = sum(x and y for x, y in zip(g, p))
        afp = sum((not x) and y for x, y in zip(g, p))
        afn = sum(x and (not y) for x, y in zip(g, p))
        stp = sum(1 for i in ids if a in gold[i] and pred.get(i, {}).get(a) == gold[i][a])
        sfp = sum(1 for i in ids if a in pred.get(i, {}) and pred[i][a] != gold[i].get(a))
        sfn = sum(1 for i in ids if a in gold[i] and pred.get(i, {}).get(a) != gold[i][a])
        tp, fp, fn, tps, fps, fns = tp + atp, fp + afp, fn + afn, tps + stp, fps + sfp, fns + sfn
        kappa = cohen_kappa_score(g, p) if any(g) or any(p) else float("nan")
        per.append({"aspect": a, "support": sum(g), "predicted": sum(p),
                    "f1": prf(atp, afp, afn)[2], "f1_with_sentiment": prf(stp, sfp, sfn)[2], "kappa": round(kappa, 3)})
    P, R, F = prf(tp, fp, fn)
    Ps, Rs, Fs = prf(tps, fps, fns)
    # sentiment accuracy on aspects both found
    both = [(gold[i][a], pred[i][a]) for i in ids for a in gold[i] if a in pred.get(i, {})]
    sent_acc = round(sum(x == y for x, y in both) / len(both), 3) if both else 0.0
    return {"aspect_precision": P, "aspect_recall": R, "aspect_f1": F,
            "pair_precision": Ps, "pair_recall": Rs, "pair_f1": Fs,
            "sentiment_acc_on_matched": sent_acc, "n_reviews": len(ids),
            "per_aspect": pd.DataFrame(per)}
