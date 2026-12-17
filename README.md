# Review Intelligence: what customers complain about, and what it costs in stars

An LLM reads Amazon beauty reviews and tags **12 product aspects** (scent, effectiveness, texture, skin reaction,
packaging, value, quality/durability, delivery, authenticity, size, ease of use, appearance), each with a
sentiment. Output is validated with Pydantic. Tagging quality is measured against **200 hand-labelled reviews**
and compared with a free keyword baseline and a distilled model. A regression of the star rating on the tags then
shows **which problems cost the most stars across the catalogue**.

**Data:** [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab, UCSD), category *All Beauty*:
a random sample of 6,000 reviews from 2019–2023 with 15–250 words, out of 247,850 eligible.
**Stack:** Python · pandas · Google Gemini / Gemma API (free tier) · Pydantic · scikit-learn · statsmodels · Streamlit + Plotly

## Business impact
A brand or category manager has thousands of reviews and one question: *what should we fix first?* Star ratings
say how unhappy customers are, not why. This pipeline turns free text into a table of aspects, then ranks them by
**stars lost per average review** (how much a complaint lowers the rating × how often it happens). That is a
prioritised fix list, for example packaging vs product formula vs listing accuracy, with the reviews behind
each number.

```mermaid
flowchart LR
    R[6,000 reviews] --> T[LLM tagger<br/>20 reviews per call<br/>star rating hidden]
    T --> V[Pydantic validation<br/>12 aspects x 3 sentiments]
    V --> A[Aspect table]
    G[200 hand-labelled reviews] --> E[F1 / kappa vs gold]
    T --> E
    K[Keyword baseline] --> E
    A --> D[Distilled TF-IDF model<br/>free to run] --> E
    A --> M[OLS: stars ~ aspect sentiment] --> P[Stars lost per review<br/>= fix priority]
```

## Results (all measured, see `reports/` and `exports/`)

### How good are the tags? (200 hand-labelled reviews, 431 labels)
| Tagger | Aspect F1 | Aspect + sentiment F1 | Sentiment acc. (matched) | Time per 1,000 reviews | Price |
|---|---|---|---|---|---|
| Keyword rules (text only) | 0.66 | 0.35 | 52% | 0.6 s CPU | free |
| Distilled TF-IDF + logistic regression (trained on LLM tags) | 0.72 | 0.60 | 84% | < 1 s CPU | free |
| `gemini-3.1-flash-lite`, 20 reviews per call | 0.84 | 0.80 | 96% | 3.5 min | free tier |
| `gemma-4-31b-it` (open model), 20 reviews per call | **0.91** | **0.85** | 93% | 2.3 h (overloaded server) | free tier |

- Output validity: across 320 calls (6,400 review slots), **8 items failed schema validation and 26 reviews were
  missing from the reply (0.5%)**. They are counted, not silently filled; the analysis uses the 5,974 valid reviews.
- Tokens: about 95 in and 75 out per review, so **~170K tokens per 1,000 reviews** (50 calls). On the free tier that
  is free; a 6,000-review month fits comfortably inside one day's quota.
- **The distilled model is the cheap production option**: trained on 5,974 LLM-tagged reviews, it beats the keyword
  rules by 6 points of F1 (and 25 points on aspect + sentiment) at zero marginal cost. The LLM remains the most
  accurate.
- Hardest aspect for both LLMs and the keyword rules: **authenticity** ("fake" means counterfeit, fake-looking
  hair, or fake reviews). The distilled model is weakest on skin/hair reactions, which are rare in its training data.

### What costs stars? (5,974 reviews tagged by `gemini-3.1-flash-lite`)
OLS of the star rating on 33 aspect × sentiment indicators (HC3 robust errors). Tags were made **without seeing
the rating**. The LLM tags explain **R² = 0.65** of the variation in stars, against 0.25 for the keyword tags.

| Problem (negative mention) | Stars lost when mentioned | Share of reviews | **Stars lost per average review** |
|---|---|---|---|
| Quality / durability (breaks, sheds, doesn't last) | −1.24 | 14.4% | **−0.178** |
| Effectiveness (doesn't work) | −1.43 | 8.3% | −0.119 |
| Value for money | −0.78 | 8.4% | −0.066 |
| Appearance (colour, looks different from the photo) | −1.02 | 5.9% | −0.061 |
| Size / quantity / fit | −0.71 | 8.4% | −0.060 |

**Reading it as a fix list:** a durability complaint costs less per review than "doesn't work" (−1.2 vs −1.4
stars) but is almost twice as common, so it costs the category the most rating overall. Authenticity complaints
are rare (3%) but when they appear the review averages 1.6 stars, and 93% of authenticity mentions are negative:
a seller-vetting issue rather than a product issue. Coefficients are associations in observational data, not
causal effects.

## How the hand labels were made (read this)
- 200 reviews, **40 per star rating** (stratified, so negative reviews are well represented), sampled separately
  from the 6,000 analysis reviews. 431 aspect labels in total.
- One annotator, following the written guideline in `src/tag_llm.py` (`GUIDE`): tag an aspect only when the review
  evaluates it; fit/size → size_quantity; how long it lasts, shedding, breaking → quality_durability; and so on.
- **The labels were written by the AI assistant that built this project, before any LLM tags existed**, not by an
  independent human. The LLM tagger was given the same guideline. Agreement between two models following one
  guideline is likely higher than agreement with a human would be. Before quoting the F1 numbers in an interview,
  re-label 30–50 reviews yourself (`evals/gold_labels_raw.txt`, one line per review) and re-run
  `python -m evals.eval_llm`.
- Only review IDs and labels are committed (`evals/gold_ids.csv`, `evals/gold_labels_raw.txt`); the review text
  is rebuilt from the public dataset with `python -m src.sample`.

## Problems found and fixed
- **Circular regression.** The first version showed the tagger the star rating, and the keyword baseline fell back
  to the star rating when a sentence had no sentiment words. Regressing stars on tags that were partly made from
  stars inflates the fit: with the keyword tags, R² was 0.45 with the leak and 0.25 without it. Both taggers now
  see only the text.
- **Free-tier quotas and overloaded servers.** Every Gemini model hit its daily quota one night, and the open
  Gemma 4 model returned HTTP 503 on about half of the calls. Tagging writes results as it goes, skips finished
  reviews on restart, retries with backoff, and has an HTTP timeout so one hung call can't stall a run.
- **Malformed LLM output.** Each review's tags are validated separately; an unknown aspect or sentiment is dropped
  without losing the other tags in the batch, and invalid or missing items are counted and reported.

## Run it
```bash
pip install -r requirements.txt
# download All_Beauty.jsonl (327 MB) from the McAuley-Lab/Amazon-Reviews-2023 dataset on Hugging Face into data/raw/
python -m src.sample                        # 6,000-review sample + 200-review gold set
python -m evals.eval_baseline               # keyword baseline vs gold
python -m src.tag_llm gold                  # LLM tags for the gold set (GEMINI_MODEL=...)
python -m evals.eval_llm                    # F1, kappa, cost
python -m src.tag_llm sample                # LLM tags for the 6,000 reviews
python -m src.distill                       # TF-IDF + logistic regression trained on LLM tags
python -m src.analyze llm                   # star-rating drivers -> exports/
streamlit run app/streamlit_app.py
pytest -q
```

### Deploy on Streamlit Community Cloud (free)
share.streamlit.io → **Create app** → this repo, branch `main`, main file `app/streamlit_app.py`. The dashboard
uses only the aggregated files in `exports/` and `reports/`, so it needs no data download. Add
`GEMINI_API_KEY` under **Advanced settings → Secrets** only if you want the "Try it" tab to call the LLM.

## Screenshots
| What costs stars | Tagger quality & cost |
|---|---|
| ![Drivers](docs/screenshots/01_what_costs_stars.png) | ![Quality](docs/screenshots/04_tagger_quality_cost.png) |

## CV bullets
- Built an LLM pipeline that tags 6,000 Amazon beauty reviews into 12 product aspects with sentiment (Pydantic-
  validated per review, 99.5% valid across 320 batched calls, ~170K tokens per 1,000 reviews on a free tier).
- Measured tag quality against 200 hand-labelled reviews: aspect F1 0.84–0.91 for two LLMs vs 0.66 for keyword
  rules, and distilled the LLM into a free TF-IDF model (F1 0.72) for zero-cost production tagging.
- Quantified which complaints cost the most rating with a robust regression (R² 0.65 vs 0.25 for keywords):
  durability problems cost 0.18 stars per average review, the top fix priority; found and removed a rating leak
  that had inflated R² from 0.25 to 0.45 in the keyword version.
