"""Reusable scikit-learn TF-IDF feature-extractor builders."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


UNICODE_WORD_TOKEN_PATTERN = r"(?u)\b\w+\b"


def build_word_vectorizer() -> TfidfVectorizer:
    """Build a Unicode-safe word (1, 2)-gram TF-IDF vectorizer."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        token_pattern=UNICODE_WORD_TOKEN_PATTERN,
    )


def build_word_char_vectorizer() -> FeatureUnion:
    """Build a FeatureUnion combining word (1, 2)-grams and char_wb (3, 5)-grams."""
    return FeatureUnion(
        transformer_list=[
            ("word", build_word_vectorizer()),
            (
                "char_wb",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=3,
                ),
            ),
        ]
    )


def build_feature_extractor(feature_type: str) -> TfidfVectorizer | FeatureUnion:
    """Factory for 'word' or 'word_char' feature extractors."""
    if feature_type == "word":
        return build_word_vectorizer()
    if feature_type == "word_char":
        return build_word_char_vectorizer()
    raise ValueError(f"Unsupported feature_type '{feature_type}'. Expected 'word' or 'word_char'.")
