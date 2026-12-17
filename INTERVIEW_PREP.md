# Interview prep: review intelligence with an LLM

## 30-second pitch
I used an LLM to tag 6,000 Amazon beauty reviews into 12 product aspects with sentiment, validated every output
with a schema, and checked the tags against 200 hand-labelled reviews: aspect F1 0.84–0.91, against 0.66 for
keyword rules. Then I regressed the star rating on the tags to rank complaints by stars lost per average review.
Durability problems came out on top. I also distilled the LLM into a free model for cheap production tagging.

## Likely questions and my answers

**Why not just use sentiment analysis on the whole review?**
Overall sentiment repeats the star rating. The business question is *why* people are unhappy and which problem to
fix first. That needs aspects, and a measure of how much each aspect costs.

**How do you know the LLM tags are right?**
I wrote a tagging guideline, labelled 200 reviews by hand (40 per star rating, so negative reviews are well
covered) and scored every tagger against them: precision, recall and F1 per aspect, F1 for aspect + sentiment,
and Cohen's kappa. The labels were made before any LLM output existed. One caveat I state in the README: they come
from one annotator, so I have no human–human agreement ceiling yet.

**What was the biggest mistake you found?**
A leak. The first tagger saw the star rating, and the keyword baseline fell back to the rating when a review had no
sentiment words. Regressing stars on tags made partly from stars inflated R² from 0.25 to 0.45 for the keyword
version. Both taggers now see only the text.

**Why is R² 0.65 with LLM tags and 0.25 with keywords?**
Better measurement. The keyword rules miss most aspects and get the sentiment wrong half the time, so their tags
carry little signal. With text-only LLM tags, two thirds of the variation in stars is explained by which aspects
are praised or criticised.

**Is "durability costs 0.18 stars" causal?**
No. It's an association across reviews. It tells you where unhappy reviews concentrate and how strongly, which is
enough to prioritise; a causal claim would need, say, a product change and a before/after comparison.

**How did you keep it cheap?**
Batching: 20 reviews per call, so 50 calls per 1,000 reviews and about 170K tokens. A disk cache so reruns cost
nothing. The free tier covered everything. And the distilled TF-IDF model reaches F1 0.72 at zero marginal cost,
so in production you could run the LLM on a sample each month and the cheap model on everything.

**What fails?**
Authenticity: "fake" can mean counterfeit, fake-looking hair or fake reviews. Of 6,400 review slots, 8 items failed
the schema and 26 were missing from the reply; I count and report those rather than filling them in.

**Why two LLMs?**
Gemma 4 31B (open) scored higher (F1 0.91 vs 0.84) but on the free tier it took 2.3 hours per 1,000 reviews because
of an overloaded server. Flash-Lite did all 6,000 in 29 minutes. That is a real speed/quality trade-off, and the
gold set is what lets me state it in numbers.

## Numbers to remember
- 6,000 reviews sampled from 247,850; 200 hand-labelled; 12 aspects
- Aspect F1: Gemma 0.91, Flash-Lite 0.84, distilled 0.72, keywords 0.66
- R² 0.65 (LLM tags) vs 0.25 (keywords); leak had inflated it to 0.45
- Top driver: durability −0.18 stars per average review; "doesn't work" −0.12
- ~170K tokens, 50 calls per 1,000 reviews; 29 min for 6,000 on the free tier
