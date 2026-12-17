# Case study: turning beauty reviews into a fix list, ranked in stars

## The problem
A category manager for beauty products has thousands of reviews a month. The star rating says how unhappy
customers are, not why. Reading reviews by hand doesn't scale, and a word cloud doesn't say which complaint
actually costs rating points. The question I wanted to answer: **which product problems cost the most stars, and
how sure can we be about the tags behind that answer?**

## Data
Amazon Reviews 2023 (McAuley Lab, UCSD), category All Beauty. 247,850 reviews from 2019–2023 with 15–250 words;
a random sample of 6,000 for the analysis and a separate stratified set of 200 (40 per star) for hand labels.
Ratings are skewed: 55% are 5 stars and 17% are 1 star.

## What I built
- **A tagging guideline** with 12 aspects (scent, effectiveness, texture, skin/hair reaction, packaging, value,
  quality/durability, delivery, authenticity, size/quantity, ease of use, appearance), each positive, negative or
  mixed, with rules for borderline cases.
- **200 hand-labelled reviews** (431 labels) as the gold set.
- **A keyword baseline** (regex + sentiment word lists): free and instant.
- **An LLM tagger** that reads 20 reviews per call and returns JSON validated per review with Pydantic. The star
  rating is hidden from it.
- **A distilled model**: TF-IDF + logistic regression trained on the LLM's tags, so the pipeline can run for free
  once the LLM has labelled a training set.
- **A driver model**: OLS of the star rating on aspect × sentiment dummies with robust (HC3) errors. Impact =
  coefficient × share of reviews = stars lost per average review.
- **A Streamlit dashboard**: what costs stars, aspect overview, quarterly trend, tagger quality and cost, try it.

## Results
- Tag quality on 200 hand labels: aspect F1 **0.91** (Gemma 4 31B), **0.84** (Gemini 3.1 Flash-Lite), 0.72
  (distilled free model), 0.66 (keyword rules). 99.5% of review items valid across 320 calls (8 invalid, 26 missing; counted, not filled).
- Cost: ~170K tokens and 50 calls per 1,000 reviews; Flash-Lite tagged all 6,000 in 29 minutes on the free tier.
- Drivers (5,974 reviews, R² 0.65): durability complaints cost **0.18 stars per average review**, then
  "doesn't work" (0.12), value (0.07), appearance (0.06) and size (0.06).
- Authenticity complaints are rare (3%) but 93% negative with an average rating of 1.6.

## What went wrong and what I changed
1. **The first regression was circular.** The tagger saw the star rating and the baseline fell back to it. With
   the leak, R² was 0.45; without it, 0.25. Every number in the report now comes from text-only tags.
2. **Free-tier limits.** All Gemini models hit their daily quota in one night and the open Gemma model returned
   HTTP 503 for about half the calls. The tagger writes as it goes, resumes, retries with backoff and has a
   timeout.
3. **Authenticity is the hardest aspect** (lowest F1 for both LLMs and the keyword rules): "fake" is used for counterfeit products,
   for fake-looking hair and for fake reviews.
4. **The gold labels were made by the assistant that built the project.** I say so in the README and provide a
   40-review check sheet for a human re-label.

## What I would do next
- A second human annotator on 50 reviews to measure human–human agreement as the ceiling.
- Product-level drivers (per brand or ASIN) instead of category-wide ones.
- Track aspect shares monthly and alert when a negative aspect jumps.
