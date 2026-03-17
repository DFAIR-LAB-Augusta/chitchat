from __future__ import annotations

import re

from typing import TYPE_CHECKING

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .config import MIN_WORD_COUNT

if TYPE_CHECKING:
    import pandas as pd

CHAT_STOPWORDS = {
    'yeah',
    'ya',
    'yea',
    'yep',
    'nah',
    'haha',
    'hahaha',
    'lol',
    'lmao',
    'ok',
    'okay',
    'hey',
    'hi',
    'hello',
    'bye',
    'goodbye',
    'oh',
    'um',
    'hmm',
    'hmmm',
    'ah',
    'uh',
    'gonna',
    'wanna',
    'gotta',
    'kinda',
    'sorta',
    'dont',
    'didnt',
    'doesnt',
    'isnt',
    'wasnt',
    'wouldnt',
    'couldnt',
    'im',
    'ive',
    've',
    'll',
    're',
    'id',
}


def clean_text(text: str) -> str:
    """Normalize text for tokenization and sparse vectorization."""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def get_all_stopwords() -> set[str]:
    """Return the combined stopword set."""
    return set(ENGLISH_STOP_WORDS) | CHAT_STOPWORDS


def tokenize_text(text: str, stopwords: set[str]) -> list[str]:
    """Tokenize cleaned text and remove stopwords and short tokens."""
    return [word for word in text.split() if word not in stopwords and len(word) > 1]


def preprocess_dataframe(
    df: pd.DataFrame,
    stopwords: set[str],
) -> pd.DataFrame:
    """Clean, tokenize, and filter the conversation DataFrame."""
    processed = df.copy()
    processed['clean_text'] = processed['chat_text'].apply(clean_text)
    processed['tokens'] = processed['clean_text'].apply(lambda text: tokenize_text(text, stopwords))
    processed['word_count'] = processed['tokens'].apply(len)
    processed = processed[processed['word_count'] >= MIN_WORD_COUNT].reset_index(drop=True)

    prompt_to_id = {prompt: idx for idx, prompt in enumerate(sorted(processed['_gt_prompt'].unique()))}
    processed['_gt_label'] = processed['_gt_prompt'].map(prompt_to_id)

    return processed
