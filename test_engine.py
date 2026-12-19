"""Tests for the recommendation engine. Run with:  pytest"""

from pathlib import Path

import numpy as np
import pytest

from recommender import ProductRecommender

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "products.csv"


@pytest.fixture(scope="module")
def rec():
    return ProductRecommender(DATA_FILE)


def test_loads_all_products(rec):
    assert len(rec.products) == 48
    assert len(rec.categories()) == 8


def test_similarity_matrix_is_valid(rec):
    sim = rec.similarity
    n = len(rec.products)
    assert sim.shape == (n, n)
    assert np.allclose(sim, sim.T)                    # symmetric
    assert np.allclose(np.diag(sim), 1.0)             # product is identical to itself
    assert sim.min() >= -1e-9 and sim.max() <= 1 + 1e-9


def test_recommend_returns_requested_count_sorted_and_excludes_self(rec):
    results = rec.recommend(1, n=5)
    assert len(results) == 5
    assert all(r["id"] != 1 for r in results)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_recommend_result_has_expected_fields(rec):
    item = rec.recommend(1, n=1)[0]
    for key in ("id", "name", "category", "price", "score", "shared_terms"):
        assert key in item


def test_gaming_laptop_is_similar_to_gaming_items(rec):
    # TitanForge Gaming Laptop (id 2) -> top picks should include gaming items.
    top_names = [r["name"] for r in rec.recommend(2, n=3)]
    assert any("Gaming" in name or "Laptop" in name for name in top_names)


def test_phone_recommendations_are_mostly_phones(rec):
    results = rec.recommend(7, n=3)   # Nova X Smartphone
    phone_count = sum(r["category"] == "Phones" for r in results)
    assert phone_count >= 2


def test_same_category_beats_random_category_on_average(rec):
    """A basic quality check: top-3 neighbours should usually share a category."""
    hits, total = 0, 0
    for pid in rec.products["id"]:
        category = rec.get_product(pid)["category"]
        for r in rec.recommend(int(pid), n=3):
            total += 1
            hits += r["category"] == category
    assert hits / total > 0.6


def test_unknown_product_raises_key_error(rec):
    with pytest.raises(KeyError):
        rec.recommend(9999)


def test_get_product(rec):
    assert rec.get_product(1)["name"].startswith("AeroBook")
    assert rec.get_product(9999) is None


def test_search_by_text_and_category(rec):
    assert {p["id"] for p in rec.list_products(query="coffee")} >= {25, 26}
    laptops = rec.list_products(category="Laptops")
    assert len(laptops) == 6 and all(p["category"] == "Laptops" for p in laptops)
    assert rec.list_products(query="zzzznothing") == []
    # query and category combine
    both = rec.list_products(query="gaming", category="Headphones")
    assert [p["id"] for p in both] == [16]


def test_n_zero_returns_empty_list(rec):
    assert rec.recommend(1, n=0) == []


def test_bad_csv_raises_clear_error(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("id,name\n1,Thing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        ProductRecommender(bad)
