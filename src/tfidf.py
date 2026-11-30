"""Vectorización TF-IDF con unigramas y bigramas."""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import AREAS


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.9,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w\w+\b",
    )


def top_terms(texts, top_n: int = 15) -> pd.DataFrame:
    """Devuelve los `top_n` términos/frases con mayor peso TF-IDF promedio."""
    texts = [t for t in texts if t and t.strip()]
    if not texts:
        return pd.DataFrame(columns=["termino", "peso"])

    vectorizer = build_vectorizer()
    matrix = vectorizer.fit_transform(texts)
    scores = matrix.mean(axis=0).A1
    terms = vectorizer.get_feature_names_out()

    df = pd.DataFrame({"termino": terms, "peso": scores})
    return df.sort_values("peso", ascending=False).head(top_n).reset_index(drop=True)


def top_terms_by_area(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Top términos por área usando un TF-IDF global para comparar escalas."""
    vectorizer = build_vectorizer()
    matrix = vectorizer.fit_transform(df["texto_limpio"])
    terms = vectorizer.get_feature_names_out()

    rows = []
    for area in AREAS:
        mask = (df["area"] == area).to_numpy()
        if not mask.any():
            continue
        scores = matrix[mask].mean(axis=0).A1
        order = scores.argsort()[::-1][:top_n]
        for rank, idx in enumerate(order, start=1):
            rows.append(
                {"area": area, "ranking": rank, "termino": terms[idx], "peso": scores[idx]}
            )
    return pd.DataFrame(rows)
