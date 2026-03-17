from __future__ import annotations

import gc
import time

from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from fastembed import TextEmbedding
from gensim.models import Word2Vec
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .cc_types import EmbeddingBundle
from .config import (
    EMBED_BATCH_SIZE,
    RANDOM_STATE,
    SIF_A,
    TFIDF_MAX_DF,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    TFIDF_SVD_COMPONENTS,
    W2V_EPOCHS,
    W2V_MIN_COUNT,
    W2V_SAMPLE,
    W2V_SEED,
    W2V_VECTOR_SIZE,
    W2V_WINDOW,
    W2V_WORKERS,
)
from .preprocessing import clean_text, tokenize_text

if TYPE_CHECKING:
    import pandas as pd

    from numpy.typing import NDArray


def encode_fastembed_model(
    model_name: str,
    texts: list[str],
    batch_size: int = EMBED_BATCH_SIZE,
) -> NDArray[np.float64]:
    """Encode texts with a FastEmbed model and L2-normalize outputs."""
    print(f'Loading {model_name}...')
    start_time = time.time()

    model = TextEmbedding(model_name)
    print('Encoding conversations...')

    vectors = np.asarray(
        list(model.embed(texts, batch_size=batch_size)),
        dtype=np.float64,
    )
    vectors = normalize(vectors).astype(np.float64, copy=False)

    elapsed = time.time() - start_time
    print(f'  {model_name}: {vectors.shape}, Time: {elapsed:.1f}s')

    del model
    gc.collect()

    return vectors


def build_tfidf_embeddings(
    df: pd.DataFrame,
    stopwords: set[str],
) -> tuple[NDArray[np.float64], Any, NDArray[np.str_]]:
    """Build TF-IDF features, reduce with SVD, and return metadata."""
    start_time = time.time()

    tfidf = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF,
        ngram_range=TFIDF_NGRAM_RANGE,
        stop_words=list(stopwords),
        sublinear_tf=True,
    )
    x_tfidf_sparse = tfidf.fit_transform(df['clean_text'])
    feat_names = np.asarray(tfidf.get_feature_names_out(), dtype=np.str_)

    svd = TruncatedSVD(
        n_components=TFIDF_SVD_COMPONENTS,
        random_state=RANDOM_STATE,
    )
    tfidf_vecs = svd.fit_transform(x_tfidf_sparse).astype(np.float64, copy=False)

    elapsed = time.time() - start_time
    explained = svd.explained_variance_ratio_.sum()
    print(f'  TF-IDF SVD: {tfidf_vecs.shape}, Variance: {explained:.1%}, Time: {elapsed:.1f}s')

    return tfidf_vecs, x_tfidf_sparse, feat_names


def build_w2v_sif_embeddings(
    df: pd.DataFrame,
    all_msg_texts: list[str],
    stopwords: set[str],
) -> NDArray[np.float64]:
    """Train Word2Vec and compute SIF sentence embeddings."""
    start_time = time.time()

    all_msg_tokens: list[list[str]] = []
    for text in all_msg_texts:
        tokens = tokenize_text(clean_text(text), stopwords)
        if len(tokens) >= 3:
            all_msg_tokens.append(tokens)

    sentences = df['tokens'].tolist()
    print(f'Training W2V on {len(all_msg_tokens) + len(sentences):,} sequences...')

    w2v = Word2Vec(
        sentences=all_msg_tokens + sentences,
        vector_size=W2V_VECTOR_SIZE,
        window=W2V_WINDOW,
        min_count=W2V_MIN_COUNT,
        sg=1,
        workers=W2V_WORKERS,
        epochs=W2V_EPOCHS,
        seed=W2V_SEED,
        sample=W2V_SAMPLE,
    )

    word_freq: Counter[str] = Counter()
    for tokens in sentences:
        word_freq.update(tokens)

    total_tokens = sum(word_freq.values())
    if total_tokens == 0:
        raise ValueError('No tokens available to compute SIF embeddings.')

    word_probs = {word: count / total_tokens for word, count in word_freq.items()}

    x_sif = np.zeros((len(sentences), W2V_VECTOR_SIZE), dtype=np.float64)

    for row_idx, tokens in enumerate(sentences):
        vecs: list[NDArray[np.float64]] = []
        weights: list[float] = []

        for word in tokens:
            if word in w2v.wv:
                weight = SIF_A / (SIF_A + word_probs.get(word, 1e-8))
                weights.append(weight)
                vecs.append(np.asarray(w2v.wv[word], dtype=np.float64))

        if vecs:
            vecs_arr = np.vstack(vecs)
            weights_arr = np.asarray(weights, dtype=np.float64).reshape(-1, 1)
            weighted_sum = (vecs_arr * weights_arr).sum(axis=0)
            x_sif[row_idx] = weighted_sum / weights_arr.sum()

    svd = TruncatedSVD(n_components=1, random_state=RANDOM_STATE)
    svd.fit(x_sif)
    x_sif = x_sif - x_sif.dot(svd.components_.T).dot(svd.components_)
    sif_vecs = normalize(x_sif).astype(np.float64, copy=False)

    elapsed = time.time() - start_time
    print(f'  W2V-SIF: {sif_vecs.shape}, Vocab: {len(w2v.wv):,}, Time: {elapsed:.1f}s')

    del w2v, all_msg_tokens
    gc.collect()

    return sif_vecs


def build_all_embeddings(
    df: pd.DataFrame,
    all_msg_texts: list[str],
    stopwords: set[str],
) -> EmbeddingBundle:
    """Build all embedding representations used in the evaluation."""
    jina_vecs = encode_fastembed_model(
        'jinaai/jina-embeddings-v2-small-en',
        df['chat_text'].tolist(),
    )
    minilm_vecs = encode_fastembed_model(
        'sentence-transformers/all-MiniLM-L6-v2',
        df['chat_text'].tolist(),
    )
    tfidf_vecs, x_tfidf_sparse, feat_names = build_tfidf_embeddings(
        df,
        stopwords,
    )
    sif_vecs = build_w2v_sif_embeddings(
        df,
        all_msg_texts,
        stopwords,
    )

    embeddings: dict[str, NDArray[np.float64]] = {
        'Jina-v2': jina_vecs,
        'MiniLM': minilm_vecs,
        'TF-IDF': tfidf_vecs,
        'W2V-SIF': sif_vecs,
    }

    print(f'\nAll 4 embeddings ready: {list(embeddings.keys())}')

    return EmbeddingBundle(
        embeddings=embeddings,
        x_tfidf_sparse=x_tfidf_sparse,
        feat_names=feat_names,
    )
