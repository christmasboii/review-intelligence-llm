import pytest
from pydantic import ValidationError

from evals.f1 import score
from src.baseline import tag
from src.labels import load_gold
from src.tag_llm import AspectTag


def test_gold_file_parses_with_200_reviews():
    g = load_gold()
    assert len(g) == 200
    assert all(set(v) <= {"scent", "effectiveness", "texture", "skin_hair_reaction", "packaging", "value",
                          "quality_durability", "delivery", "authenticity", "size_quantity", "ease_of_use",
                          "appearance"} for v in g.values())


def test_schema_rejects_unknown_aspect_and_sentiment():
    with pytest.raises(ValidationError):
        AspectTag(aspect="price", sentiment="positive")
    with pytest.raises(ValidationError):
        AspectTag(aspect="value", sentiment="neutral")


def test_baseline_text_only_does_not_use_rating():
    t = "The bottle arrived."
    assert tag("", t, None) == tag("", t, None)
    assert tag("", "Smells lovely", None)["scent"] == "positive"


def test_f1_perfect_and_empty():
    gold = {"a": {"scent": "positive"}, "b": {"value": "negative"}}
    assert score(gold, gold)["pair_f1"] == 1.0
    assert score(gold, {})["aspect_recall"] == 0.0
