# src/features.py
import os
import re
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

ARTIFACTS_DIR = 'artifacts'

# Legacy single-channel paths (kept for backward compatibility)
TFIDF_PATH_LEGACY = os.path.join(ARTIFACTS_DIR, 'tfidf.pkl')
SVD_PATH_LEGACY   = os.path.join(ARTIFACTS_DIR, 'svd.pkl')

# New dual-channel artifacts
TFIDF_WORD_PATH = os.path.join(ARTIFACTS_DIR, 'tfidf_word.pkl')
SVD_WORD_PATH   = os.path.join(ARTIFACTS_DIR, 'svd_word.pkl')
TFIDF_CHAR_PATH = os.path.join(ARTIFACTS_DIR, 'tfidf_char.pkl')
SVD_CHAR_PATH   = os.path.join(ARTIFACTS_DIR, 'svd_char.pkl')


def _norm_text_series(df: pd.DataFrame, col: str) -> pd.Series:
    s = df.get(col, pd.Series(index=df.index, dtype=object)).fillna('').astype(str)
    # light normalization (keep alnum & separators)
    s = s.str.replace(r'[\r\n\t]+', ' ', regex=True)
    s = s.str.replace(r'\s+', ' ', regex=True).str.strip()
    return s


def _fit_tfidf_svd(
    texts: np.ndarray,
    *,
    analyzer: str,
    ngram_range: Tuple[int, int],
    max_features: int,
    min_df: int,
    svd_n: int,
    tfidf_path: str,
    svd_path: str,
) -> np.ndarray:
    tfidf = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        strip_accents='unicode',
        lowercase=True
    )
    X_tfidf = tfidf.fit_transform(texts)

    # guard: SVD dim cannot exceed rank
    svd_n_safe = min(svd_n, max(2, min(X_tfidf.shape) - 1))
    svd = TruncatedSVD(n_components=svd_n_safe, random_state=42)
    X_svd = svd.fit_transform(X_tfidf)

    joblib.dump(tfidf, tfidf_path)
    joblib.dump(svd, svd_path)
    return X_svd


def _transform_tfidf_svd(
    texts: np.ndarray,
    *,
    tfidf_path: str,
    svd_path: str
) -> Optional[np.ndarray]:
    if not (os.path.exists(tfidf_path) and os.path.exists(svd_path)):
        return None
    tfidf = joblib.load(tfidf_path)
    svd   = joblib.load(svd_path)
    X_tfidf = tfidf.transform(texts)
    # ensure component count is valid
    n_comp = getattr(svd, 'n_components', None)
    if n_comp is not None and n_comp > min(X_tfidf.shape):
        # fallback: shrink transform by refitting a tiny SVD on-the-fly (rare)
        tmp = TruncatedSVD(n_components=max(2, min(X_tfidf.shape)-1), random_state=42)
        return tmp.fit_transform(X_tfidf)
    return svd.transform(X_tfidf)


def fit_text_pipeline(
    df: pd.DataFrame,
    text_col: str = 'ItemDescription',
    # Word channel
    max_features: int = 120_000,
    svd_n: int = 200,
    ngram_range=(1, 3),
    min_df: int = 2,
    # Char channel (extra robustness to codes / noisy tokens)
    use_char_channel: bool = True,
    char_ngram_range: Tuple[int, int] = (3, 5),
    char_max_features: int = 60_000,
    char_svd_n: int = 60,
) -> np.ndarray:
    """
    Fit TF-IDF + SVD on word and (optionally) char channels and persist artifacts.
    Returns a concatenated numpy array [word_svd | char_svd] (char part may be empty).
    """
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    texts = _norm_text_series(df, text_col).values

    # Word channel
    X_word = _fit_tfidf_svd(
        texts,
        analyzer='word',
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        svd_n=svd_n,
        tfidf_path=TFIDF_WORD_PATH,
        svd_path=SVD_WORD_PATH,
    )

    # For backward-compatibility with older predict scripts,
    # also write legacy filenames pointing to the word channel.
    try:
        if not os.path.exists(TFIDF_PATH_LEGACY):
            joblib.dump(joblib.load(TFIDF_WORD_PATH), TFIDF_PATH_LEGACY)
        if not os.path.exists(SVD_PATH_LEGACY):
            joblib.dump(joblib.load(SVD_WORD_PATH), SVD_PATH_LEGACY)
    except Exception:
        pass

    # Char channel (optional)
    if use_char_channel:
        X_char = _fit_tfidf_svd(
            texts,
            analyzer='char_wb',
            ngram_range=char_ngram_range,
            max_features=char_max_features,
            min_df=min_df,
            svd_n=char_svd_n,
            tfidf_path=TFIDF_CHAR_PATH,
            svd_path=SVD_CHAR_PATH,
        )
        return np.hstack([X_word, X_char])

    return X_word


def transform_text_pipeline(
    df: pd.DataFrame,
    text_col: str = 'ItemDescription'
) -> np.ndarray:
    """
    Transform text using saved TF-IDF + SVD artifacts (word + optional char).
    Falls back gracefully if only legacy / word artifacts exist.
    """
    texts = _norm_text_series(df, text_col).values

    # Prefer new dual-channel artifacts; fall back to legacy if needed
    X_word = _transform_tfidf_svd(texts, tfidf_path=TFIDF_WORD_PATH, svd_path=SVD_WORD_PATH)
    if X_word is None:
        X_word = _transform_tfidf_svd(texts, tfidf_path=TFIDF_PATH_LEGACY, svd_path=SVD_PATH_LEGACY)

    X_char = _transform_tfidf_svd(texts, tfidf_path=TFIDF_CHAR_PATH, svd_path=SVD_CHAR_PATH)

    if X_word is None and X_char is None:
        raise FileNotFoundError(
            "No TF-IDF/SVD artifacts found in artifacts/. "
            "Run fit_text_pipeline during training to create them."
        )

    if X_word is None:
        return X_char
    if X_char is None:
        return X_word
    return np.hstack([X_word, X_char])


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Core non-text features used by both training and prediction.
    """
    X = pd.DataFrame(index=df.index)

    # Categorical basics (ensure exact same keys across train/predict)
    X['PROJECT_CITY']  = df.get('PROJECT_CITY',  '').fillna('missing').astype(str)
    X['PROJECT_TYPE']  = df.get('PROJECT_TYPE',  '').fillna('missing').astype(str)
    X['CORE_MARKET']   = df.get('CORE_MARKET',   '').fillna('missing').astype(str)
    X['UOM']           = df.get('UOM',           '').fillna('missing').astype(str)

    # Numeric example
    X['SIZE_BUILDINGSIZE'] = pd.to_numeric(df.get('SIZE_BUILDINGSIZE', 0), errors='coerce').fillna(0)

    # Project frequency (adds mild signal)
    if 'PROJECTNUMBER' in df.columns:
        proj = df['PROJECTNUMBER'].fillna('NA').astype(str)
        counts = proj.value_counts()
        X['PROJECT_FREQ'] = proj.map(counts).fillna(0).astype(float)
    else:
        X['PROJECT_FREQ'] = 0.0

    # Light description stats (robust, cheap, and helpful)
    desc = _norm_text_series(df, 'ItemDescription')
    X['DESC_LEN']      = desc.str.len().fillna(0).astype(int)
    X['DESC_TOKENS']   = desc.str.split().apply(len).fillna(0).astype(int)
    X['DESC_HAS_DIGIT']= desc.str.contains(r'\d').astype(int)

    # Simple UOM × city interaction (categorical)
    X['CITY_UOM'] = (X['PROJECT_CITY'].astype(str) + '|' + X['UOM'].astype(str)).astype(str)

    return X
