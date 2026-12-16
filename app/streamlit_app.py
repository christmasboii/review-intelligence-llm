"""Review Intelligence: what customers praise and complain about in Amazon beauty reviews, and what it costs in stars."""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for k in ("GEMINI_API_KEY", "GEMINI_MODEL"):
    try:
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = st.secrets[k]
    except Exception:
        pass

from src.config import ASPECTS, GEMINI_MODEL  # noqa: E402

st.set_page_config(page_title="Review Intelligence", page_icon="🧴", layout="wide")
EX, REP = ROOT / "exports", ROOT / "reports"


def jload(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


source = "llm" if (EX / "drivers_llm.csv").exists() else "baseline"
st.title("🧴 Review Intelligence: Amazon beauty reviews")
st.caption(f"6,000 reviews (Amazon Reviews 2023, All Beauty, 2019–2023) tagged with 12 aspects and a sentiment each by "
           f"{'an LLM (' + GEMINI_MODEL + ')' if source == 'llm' else 'the keyword baseline'}; "
           "quality checked against 200 hand-labelled reviews.")

tabs = st.tabs(["What costs stars", "Aspect overview", "Trend", "Tagger quality & cost", "Try it"])

with tabs[0]:
    d = pd.read_csv(EX / f"drivers_{source}.csv")
    fit = jload(REP / f"regression_{source}.json")
    st.markdown("**Impact = stars lost per average review** = effect of a mention (regression coefficient) × how often it "
                "happens. This is where fixing the product moves the average rating most.")
    neg = d[d.polarity == "neg"].sort_values("impact_stars_per_review")
    fig = px.bar(neg, x="impact_stars_per_review", y="aspect", orientation="h",
                 labels={"impact_stars_per_review": "stars per review", "aspect": ""},
                 title="Negative mentions: average stars lost per review")
    st.plotly_chart(fig, use_container_width=True)
    fig2 = px.scatter(neg, x="share_of_reviews", y="coef_stars", text="aspect",
                      labels={"share_of_reviews": "share of reviews with a negative mention",
                              "coef_stars": "stars when mentioned negatively (vs not mentioned)"},
                      title="How often vs how much")
    fig2.update_traces(textposition="top center")
    st.plotly_chart(fig2, use_container_width=True)
    if fit:
        st.caption(f"OLS of star rating on aspect × sentiment indicators, robust (HC3) errors. n = {fit['n']:,}, "
                   f"R² = {fit['r2']}. Associations, not causal effects. Tags come from the review text only; "
                   "the star rating was hidden from the tagger.")
    st.dataframe(d.round(3), use_container_width=True, hide_index=True)

with tabs[1]:
    s = pd.read_csv(EX / f"aspect_summary_{source}.csv")
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(s, x="aspect", y="mention_rate", title="Share of reviews mentioning the aspect"),
                    use_container_width=True)
    c2.plotly_chart(px.bar(s.sort_values("neg_share_of_mentions", ascending=False), x="aspect",
                           y="neg_share_of_mentions", title="Of those mentions, share negative"), use_container_width=True)
    st.dataframe(s.round(3), use_container_width=True, hide_index=True)

with tabs[2]:
    t = pd.read_csv(EX / f"aspect_trend_{source}.csv")
    pick = st.multiselect("Aspects", list(ASPECTS), default=["quality_durability", "value", "authenticity", "delivery"])
    st.plotly_chart(px.line(t[t.aspect.isin(pick)], x="month", y="neg_rate", color="aspect",
                            title="Share of reviews with a negative mention, by quarter"), use_container_width=True)

with tabs[3]:
    rows = []
    b = jload(REP / "f1_baseline.json") or {}
    for name, r in b.items():
        rows.append({"tagger": name.replace("_", " "), **r})
    for p in sorted(REP.glob("f1_llm_*.json")):
        r = jload(p)
        rows.append({"tagger": f"LLM {r['model']}", **{k: v for k, v in r.items() if k != 'model'}})
    dist = jload(REP / "f1_distilled.json")
    if dist:
        rows.append({"tagger": "distilled TF-IDF + logistic (trained on LLM tags)", **dist})
    if rows:
        df = pd.DataFrame(rows)
        cols = ["tagger", "aspect_f1", "pair_f1", "sentiment_acc_on_matched", "aspect_precision", "aspect_recall"]
        st.dataframe(df[[c for c in cols if c in df]], use_container_width=True, hide_index=True)
        st.caption("aspect F1: was the aspect found? pair F1: aspect found with the right sentiment. "
                   "Gold: 200 reviews, 431 aspect labels, stratified 40 per star rating.")
    cost = jload(REP / "cost.json")
    if cost:
        st.subheader("Cost per 1,000 reviews")
        st.json(cost)

with tabs[4]:
    from src.baseline import tag
    txt = st.text_area("Paste a review", "Smells amazing and my skin feels soft, but the pump broke after a week "
                                         "and it's overpriced for such a tiny bottle.")
    st.write("**Keyword baseline:**", tag("", txt) or "no aspects")
    if os.getenv("GEMINI_API_KEY") and st.button("Tag with the LLM"):
        from src.tag_llm import tag_batch
        r, meta = tag_batch(pd.DataFrame([{"rid": "x", "title": "", "text": txt, "rating": 0}]), "rid")
        st.write("**LLM:**", r[0]["aspects"] if r else "no output")
        st.caption(f"{meta['latency_s']} s, {meta['in_tokens']} input tokens")
