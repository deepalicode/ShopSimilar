"""
Content-based product recommendation engine.

Idea (from the "simple similar products recommendation engine" tutorial):
  1. Turn each product's text (name, category, brand, tags, description)
     into a numeric vector using TF-IDF.
  2. Compare two products by the angle between their vectors
     (cosine similarity). Smaller angle -> more similar products.
  3. For a chosen product, return the products with the highest scores.

Modern replacements for the original tutorial's older tools:
  * pandas DataFrame instead of manual CSV parsing
  * scikit-learn's TfidfVectorizer + cosine_similarity instead of
    hand-rolled / old gensim code
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REQUIRED_COLUMNS = {"id", "name", "category", "brand", "price", "tags", "description"}


class ProductRecommender:
    """Loads products, builds TF-IDF vectors and answers similarity queries."""

    def __init__(self, csv_path: str | Path):
        self.products = self._load_products(csv_path)
        self._build_model()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    @staticmethod
    def _load_products(csv_path: str | Path) -> pd.DataFrame:
        df = pd.read_csv(csv_path)

        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"products CSV is missing columns: {sorted(missing)}")

        # Empty text cells would become NaN; replace them so text joining works.
        for col in ("name", "category", "brand", "tags", "description"):
            df[col] = df[col].fillna("").astype(str)

        if df["id"].duplicated().any():
            raise ValueError("products CSV contains duplicate ids")

        return df.reset_index(drop=True)

    @staticmethod
    def _build_text(row: pd.Series) -> str:
        """Combine the text columns into the single 'document' for a product.

        Tags, category and name are repeated so they count for more than the
        long free-text description. Hyphenated tags such as "noise-cancelling"
        are also split so "noise" and "cancelling" can match other products.
        """
        tags = row["tags"]
        tags_split = tags.replace("-", " ")
        return " ".join(
            [
                row["name"],
                row["name"],
                row["category"],
                row["category"],
                row["brand"],
                tags,
                tags_split,
                tags_split,
                row["description"],
            ]
        )

    def _build_model(self) -> None:
        documents = self.products.apply(self._build_text, axis=1)

        self.vectorizer = TfidfVectorizer(
            stop_words="english",    # drop words like "the", "with"
            ngram_range=(1, 2),      # single words and two-word phrases
            sublinear_tf=True,       # dampen very frequent words
            lowercase=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(documents)

        # (n_products x n_products) matrix; entry [i, j] = similarity of i and j.
        self.similarity = cosine_similarity(self.tfidf_matrix)

        # Fast lookup: product id -> row position.
        self._index_by_id = {int(pid): i for i, pid in enumerate(self.products["id"])}

    # ------------------------------------------------------------------
    # Browsing helpers
    # ------------------------------------------------------------------
    def categories(self) -> list[str]:
        return sorted(self.products["category"].unique())

    def get_product(self, product_id: int) -> dict | None:
        idx = self._index_by_id.get(int(product_id))
        if idx is None:
            return None
        return self._row_to_dict(idx)

    def list_products(self, query: str = "", category: str = "") -> list[dict]:
        """Return products filtered by a text query and/or category."""
        df = self.products

        if category:
            df = df[df["category"].str.lower() == category.lower()]

        query = query.strip().lower()
        if query:
            haystack = (
                df["name"] + " " + df["brand"] + " " + df["category"] + " "
                + df["tags"] + " " + df["description"]
            ).str.lower()
            # Every word of the query must appear somewhere in the product.
            mask = pd.Series(True, index=df.index)
            for word in query.split():
                mask &= haystack.str.contains(word, regex=False)
            df = df[mask]

        return [self._row_to_dict(i) for i in df.index]

    # ------------------------------------------------------------------
    # Recommendations
    # ------------------------------------------------------------------
    def recommend(self, product_id: int, n: int = 4) -> list[dict]:
        """Return the n most similar products to `product_id`.

        Each result is a product dict plus:
          * score          - cosine similarity (0.0 to 1.0)
          * shared_terms   - words/phrases that most explain the match
        Raises KeyError for an unknown product id.
        """
        idx = self._index_by_id.get(int(product_id))
        if idx is None:
            raise KeyError(f"unknown product id: {product_id}")

        scores = self.similarity[idx].copy()
        scores[idx] = -1.0  # never recommend the product to itself

        # argsort is ascending, so reverse it to get best matches first.
        best = np.argsort(scores)[::-1][: max(n, 0)]

        results = []
        for j in best:
            item = self._row_to_dict(int(j))
            item["score"] = round(float(scores[j]), 4)
            item["shared_terms"] = self._shared_terms(idx, int(j))
            results.append(item)
        return results

    def _shared_terms(self, i: int, j: int, top: int = 4) -> list[str]:
        """Terms that contribute most to the similarity of products i and j.

        The cosine similarity is the sum over terms of (weight_i * weight_j),
        so the terms with the biggest products are the best explanation.
        """
        contribution = self.tfidf_matrix[i].multiply(self.tfidf_matrix[j]).toarray().ravel()
        order = np.argsort(contribution)[::-1]
        terms = self.vectorizer.get_feature_names_out()

        def stem(word: str) -> str:
            # Very rough singular form, just so "laptop" and "laptops" match.
            return word[:-1] if word.endswith("s") and len(word) > 3 else word

        shared: list[str] = []
        seen: set[tuple[str, ...]] = set()
        for k in order:
            if contribution[k] <= 0 or len(shared) >= top:
                break
            term = str(terms[k])
            key = tuple(stem(w) for w in term.split())
            # Skip artefacts such as "laptop laptops": they appear only because
            # we repeat some fields in _build_text to give them more weight.
            if len(key) > 1 and len(set(key)) == 1:
                continue
            # Skip near-duplicates such as "laptop" after "laptops".
            if key in seen:
                continue
            seen.add(key)
            shared.append(term)
        return shared

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _row_to_dict(self, idx: int) -> dict:
        row = self.products.iloc[idx]
        return {
            "id": int(row["id"]),
            "name": row["name"],
            "category": row["category"],
            "brand": row["brand"],
            "price": float(row["price"]),
            "tags": [t for t in row["tags"].split() if t],
            "description": row["description"],
        }
