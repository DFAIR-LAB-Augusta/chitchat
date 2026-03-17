from __future__ import annotations

import gc
import os
import re
import time

from collections import Counter
from pathlib import Path
from typing import Any

import chitchat_dataset as ccc
import hdbscan
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap

from fastembed import TextEmbedding
from gensim.models import Word2Vec
from matplotlib.colors import to_hex
from matplotlib.patches import Patch
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    completeness_score,
    davies_bouldin_score,
    fowlkes_mallows_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.preprocessing import normalize

FIG_DIR = Path('./figs')
MIN_WORD_COUNT = 10
TFIDF_MAX_FEATURES = 5000
TFIDF_MIN_DF = 5
TFIDF_MAX_DF = 0.75
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_SVD_COMPONENTS = 100
W2V_VECTOR_SIZE = 300
W2V_WINDOW = 8
W2V_MIN_COUNT = 3
W2V_WORKERS = 4
W2V_EPOCHS = 10
W2V_SEED = 42
W2V_SAMPLE = 1e-4
SIF_A = 1e-3
EMBED_BATCH_SIZE = 32
UMAP_HIGH_DIM_COMPONENTS = 15
UMAP_N_NEIGHBORS = 30
UMAP_HIGH_DIM_MIN_DIST = 0.0
UMAP_2D_MIN_DIST = 0.15
HDBSCAN_MIN_CLUSTER_SIZE = 30
HDBSCAN_MIN_SAMPLES = 10
KMEANS_CLUSTERS = 36
KMEANS_BATCH_SIZE = 1000
KMEANS_N_INIT = 10
RANDOM_STATE = 42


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


def setup_environment() -> None:
    """Configure environment and output directories."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
    os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
    gc.collect()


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
    return [w for w in text.split() if w not in stopwords and len(w) > 1]


def load_dataset() -> tuple[pd.DataFrame, list[str]]:
    """Load the chitchat dataset into a DataFrame and collect raw messages."""
    dataset = ccc.Dataset()
    records: list[dict[str, Any]] = []
    all_msg_texts: list[str] = []

    for convo_id in list(dataset.keys()):
        convo = dataset[convo_id]
        texts: list[str] = []
        senders: set[str] = set()
        message_count = 0

        for message_group in convo['messages']:
            for msg in message_group:
                texts.append(msg['text'])
                senders.add(msg['sender'])
                message_count += 1
                all_msg_texts.append(msg['text'])

        prompt = convo.get('prompt', '').strip() or 'NO_PROMPT'
        records.append({
            'convo_id': convo_id,
            '_gt_prompt': prompt,
            'chat_text': ' '.join(texts),
            'num_messages': message_count,
            'num_users': len(senders),
        })

    return pd.DataFrame(records), all_msg_texts


def preprocess_dataframe(df: pd.DataFrame, stopwords: set[str]) -> pd.DataFrame:
    """Clean, tokenize, and filter the conversation DataFrame."""
    processed = df.copy()
    processed['clean_text'] = processed['chat_text'].apply(clean_text)
    processed['tokens'] = processed['clean_text'].apply(lambda text: tokenize_text(text, stopwords))
    processed['word_count'] = processed['tokens'].apply(len)
    processed = processed[processed['word_count'] >= MIN_WORD_COUNT].reset_index(drop=True)

    prompt_to_id = {prompt: idx for idx, prompt in enumerate(sorted(processed['_gt_prompt'].unique()))}
    processed['_gt_label'] = processed['_gt_prompt'].map(prompt_to_id)
    return processed


def encode_fastembed_model(
    model_name: str,
    texts: list[str],
    batch_size: int = EMBED_BATCH_SIZE,
) -> np.ndarray:
    """Encode texts with a FastEmbed model and L2-normalize outputs."""
    print(f'Loading {model_name}...')
    t0 = time.time()

    model = TextEmbedding(model_name)
    print('Encoding conversations...')
    vectors = np.array(list(model.embed(texts, batch_size=batch_size)))
    vectors = normalize(vectors)

    print(f'  {model_name}: {vectors.shape}, Time: {time.time() - t0:.1f}s')
    del model
    gc.collect()
    return vectors


def build_tfidf_embeddings(
    df: pd.DataFrame,
    stopwords: set[str],
) -> tuple[np.ndarray, Any, np.ndarray]:
    """Build TF-IDF features, reduce with SVD, and return metadata."""
    t0 = time.time()

    tfidf = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF,
        ngram_range=TFIDF_NGRAM_RANGE,
        stop_words=list(stopwords),
        sublinear_tf=True,
    )
    x_tfidf_sparse = tfidf.fit_transform(df['clean_text'])
    feat_names = tfidf.get_feature_names_out()

    svd = TruncatedSVD(
        n_components=TFIDF_SVD_COMPONENTS,
        random_state=RANDOM_STATE,
    )
    tfidf_vecs = svd.fit_transform(x_tfidf_sparse)

    print(
        '  TF-IDF SVD: '
        f'{tfidf_vecs.shape}, '
        f'Variance: {svd.explained_variance_ratio_.sum():.1%}, '
        f'Time: {time.time() - t0:.1f}s'
    )
    return tfidf_vecs, x_tfidf_sparse, feat_names


def build_w2v_sif_embeddings(
    df: pd.DataFrame,
    all_msg_texts: list[str],
    stopwords: set[str],
) -> np.ndarray:
    """Train Word2Vec and compute SIF sentence embeddings."""
    t0 = time.time()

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

    total = sum(word_freq.values())
    word_probs = {word: count / total for word, count in word_freq.items()}

    x_sif = np.zeros((len(sentences), W2V_VECTOR_SIZE))
    for idx, tokens in enumerate(sentences):
        vecs: list[np.ndarray] = []
        weights: list[float] = []

        for word in tokens:
            if word in w2v.wv:
                weights.append(SIF_A / (SIF_A + word_probs.get(word, 1e-8)))
                vecs.append(w2v.wv[word])

        if vecs:
            vecs_arr = np.array(vecs)
            weights_arr = np.array(weights).reshape(-1, 1)
            x_sif[idx] = (vecs_arr * weights_arr).sum(axis=0) / weights_arr.sum()

    svd = TruncatedSVD(n_components=1, random_state=RANDOM_STATE)
    svd.fit(x_sif)
    x_sif = x_sif - x_sif.dot(svd.components_.T).dot(svd.components_)
    sif_vecs = normalize(x_sif)

    print(f'  W2V-SIF: {sif_vecs.shape}, Vocab: {len(w2v.wv):,}, Time: {time.time() - t0:.1f}s')

    del w2v, all_msg_tokens
    gc.collect()
    return sif_vecs


def build_all_embeddings(
    df: pd.DataFrame,
    all_msg_texts: list[str],
    stopwords: set[str],
) -> tuple[dict[str, np.ndarray], Any, np.ndarray]:
    """Build all embedding representations used in the evaluation."""
    jina_vecs = encode_fastembed_model(
        'jinaai/jina-embeddings-v2-small-en',
        df['chat_text'].tolist(),
    )
    minilm_vecs = encode_fastembed_model(
        'sentence-transformers/all-MiniLM-L6-v2',
        df['chat_text'].tolist(),
    )
    tfidf_vecs, x_tfidf_sparse, feat_names = build_tfidf_embeddings(df, stopwords)
    sif_vecs = build_w2v_sif_embeddings(df, all_msg_texts, stopwords)

    embeddings = {
        'Jina-v2': jina_vecs,
        'MiniLM': minilm_vecs,
        'TF-IDF': tfidf_vecs,
        'W2V-SIF': sif_vecs,
    }
    print(f'\nAll 4 embeddings ready: {list(embeddings.keys())}')
    return embeddings, x_tfidf_sparse, feat_names


def run_clustering(embeddings: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    """Run UMAP, HDBSCAN, and KMeans for each embedding type."""
    results: dict[str, dict[str, Any]] = {}

    for name, x_in in embeddings.items():
        print(f'\n{"=" * 50}')
        print(f'{name} ({x_in.shape[1]}d)')
        print(f'{"=" * 50}')
        t0 = time.time()

        x_uc = umap.UMAP(
            n_components=UMAP_HIGH_DIM_COMPONENTS,
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_HIGH_DIM_MIN_DIST,
            metric='cosine',
            random_state=RANDOM_STATE,
        ).fit_transform(x_in)

        x_2d = umap.UMAP(
            n_components=2,
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_2D_MIN_DIST,
            metric='cosine',
            random_state=RANDOM_STATE,
        ).fit_transform(x_in)

        labels = hdbscan.HDBSCAN(
            min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
            min_samples=HDBSCAN_MIN_SAMPLES,
            metric='euclidean',
            cluster_selection_method='eom',
        ).fit_predict(x_uc)  # type: ignore

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int((labels == -1).sum())

        kmeans = MiniBatchKMeans(
            n_clusters=KMEANS_CLUSTERS,
            random_state=RANDOM_STATE,
            batch_size=KMEANS_BATCH_SIZE,
            n_init=KMEANS_N_INIT,
        )
        km_labels = kmeans.fit_predict(x_in)

        results[name] = {
            'X_in': x_in,
            'X_uc': x_uc,
            'X_2d': x_2d,
            'labels': labels,
            'km36': km_labels,
            'nc': n_clusters,
            'nn': n_noise,
        }
        print(
            f'  Clusters: {n_clusters}, Noise: {n_noise} ({n_noise / len(labels):.1%}), Time: {time.time() - t0:.1f}s'
        )

    return results


def compute_all_metrics(
    labels: np.ndarray,
    x_embed: np.ndarray,
    gt_labels: np.ndarray,
    km36_labels: np.ndarray,
) -> dict[str, float | int]:
    """Compute internal and external clustering metrics."""
    mask = labels >= 0
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())

    if mask.sum() > 1 and len(set(labels[mask])) > 1:
        sil = float(silhouette_score(x_embed[mask], labels[mask]))
        ch = float(calinski_harabasz_score(x_embed[mask], labels[mask]))
        db = float(davies_bouldin_score(x_embed[mask], labels[mask]))
    else:
        sil = 0.0
        ch = 0.0
        db = 0.0

    ari = float(adjusted_rand_score(gt_labels[mask], labels[mask]))
    ami = float(adjusted_mutual_info_score(gt_labels[mask], labels[mask]))
    nmi = float(normalized_mutual_info_score(gt_labels[mask], labels[mask]))
    vm = float(v_measure_score(gt_labels[mask], labels[mask]))
    hom = float(homogeneity_score(gt_labels[mask], labels[mask]))
    comp = float(completeness_score(gt_labels[mask], labels[mask]))
    fmi = float(fowlkes_mallows_score(gt_labels[mask], labels[mask]))
    km_ari = float(adjusted_rand_score(gt_labels, km36_labels))
    km_nmi = float(normalized_mutual_info_score(gt_labels, km36_labels))

    purities: list[float] = []
    cluster_sizes_for_purity: list[int] = []
    for cid in sorted(set(labels)):
        if cid == -1:
            continue
        member_mask = labels == cid
        dist = Counter(gt_labels[member_mask])
        purities.append(dist.most_common(1)[0][1] / member_mask.sum())
        cluster_sizes_for_purity.append(int(member_mask.sum()))

    cluster_sizes = [int(np.sum(labels == cid)) for cid in set(labels) if cid != -1]
    largest_cluster_pct = max(cluster_sizes) / len(labels) if cluster_sizes else 0.0
    mean_cluster_size = float(np.mean(cluster_sizes)) if cluster_sizes else 0.0
    median_cluster_size = float(np.median(cluster_sizes)) if cluster_sizes else 0.0

    prompt_fragmentation: list[int] = []
    for prompt_id in np.unique(gt_labels):
        member_mask = gt_labels == prompt_id
        assigned = labels[member_mask]
        assigned = assigned[assigned >= 0]
        prompt_fragmentation.append(len(set(assigned)))

    mean_prompt_fragmentation = float(np.mean(prompt_fragmentation)) if prompt_fragmentation else 0.0

    cluster_contamination: list[int] = []
    for cid in set(labels):
        if cid == -1:
            continue
        member_mask = labels == cid
        cluster_contamination.append(len(set(gt_labels[member_mask])))

    mean_cluster_contamination = float(np.mean(cluster_contamination)) if cluster_contamination else 0.0

    return {
        'nc': n_clusters,
        'nn': n_noise,
        'nn_pct': n_noise / len(labels),
        'sil': sil,
        'ch': ch,
        'db': db,
        'ari': ari,
        'ami': ami,
        'nmi': nmi,
        'vm': vm,
        'hom': hom,
        'comp': comp,
        'fmi': fmi,
        'km_ari': km_ari,
        'km_nmi': km_nmi,
        'mean_pur': float(np.mean(purities)) if purities else 0.0,
        'wt_pur': (float(np.average(purities, weights=cluster_sizes_for_purity)) if purities else 0.0),
        'hi_pur': sum(1 for p in purities if p >= 0.7),
        'largest_cluster_pct': largest_cluster_pct,
        'mean_cluster_size': mean_cluster_size,
        'median_cluster_size': median_cluster_size,
        'mean_prompt_fragmentation': mean_prompt_fragmentation,
        'mean_cluster_contamination': mean_cluster_contamination,
    }


def compute_metrics_for_all_methods(
    results: dict[str, dict[str, Any]],
    gt_labels: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    """Compute metrics for every embedding/clustering result."""
    all_metrics: dict[str, dict[str, float | int]] = {}

    for name, result in results.items():
        all_metrics[name] = compute_all_metrics(
            result['labels'],
            result['X_uc'],
            gt_labels,
            result['km36'],
        )
    return all_metrics


def print_comparison_table(all_metrics: dict[str, dict[str, float | int]]) -> None:
    """Print the summary comparison table."""
    methods = list(all_metrics.keys())
    header = f'{"Metric":<28}' + ''.join(f' {m:>12}' for m in methods)
    sep = '-' * len(header)

    print('\n' + '=' * len(header))
    print('HEAD-TO-HEAD COMPARISON — ALL 4 METHODS')
    print('=' * len(header))
    print(header)
    print(sep)

    rows = [
        ('HDBSCAN Clusters', 'nc', 'd'),
        ('Noise %', 'nn_pct', '%'),
        ('Silhouette (↑)', 'sil', 'f'),
        ('C-H Index (↑)', 'ch', 'f1'),
        ('D-B Index (↓)', 'db', 'f'),
        ('---', None, None),
        ('ARI (↑)', 'ari', 'f'),
        ('AMI (↑)', 'ami', 'f'),
        ('NMI (↑)', 'nmi', 'f'),
        ('V-Measure (↑)', 'vm', 'f'),
        ('Homogeneity (↑)', 'hom', 'f'),
        ('Completeness (↑)', 'comp', 'f'),
        ('FMI (↑)', 'fmi', 'f'),
        ('---', None, None),
        ('Mean Purity', 'mean_pur', '%'),
        ('Weighted Purity', 'wt_pur', '%'),
        ('High Purity ≥70%', 'hi_pur', 'd'),
        ('---', None, None),
        ('KMeans-36 ARI', 'km_ari', 'f'),
        ('KMeans-36 NMI', 'km_nmi', 'f'),
    ]

    for label, key, fmt in rows:
        if label == '---':
            print(sep)
            continue

        line = f'{label:<28}'
        vals = [all_metrics[m][key] for m in methods]  # type: ignore[index]
        best_idx = np.argmax(vals) if fmt != 'f' or key != 'db' else np.argmin(vals)

        for idx, val in enumerate(vals):
            if fmt == 'f':
                text = f'{val:.4f}'
            elif fmt == 'f1':
                text = f'{val:.1f}'
            elif fmt == '%':
                text = f'{val:.1%}'
            elif fmt == 'd':
                text = f'{val}'
            else:
                text = str(val)

            marker = ' ◀' if idx == best_idx else '  '
            line += f' {text:>10}{marker}'

        print(line)

    nmi_winner = max(all_metrics, key=lambda m: float(all_metrics[m]['nmi']))
    ari_winner = max(all_metrics, key=lambda m: float(all_metrics[m]['ari']))
    pur_winner = max(all_metrics, key=lambda m: float(all_metrics[m]['mean_pur']))

    print(f'\n{"=" * len(header)}')
    print(f'  Best by NMI:    {nmi_winner} ({all_metrics[nmi_winner]["nmi"]:.4f})')
    print(f'  Best by ARI:    {ari_winner} ({all_metrics[ari_winner]["ari"]:.4f})')
    print(f'  Best by Purity: {pur_winner} ({all_metrics[pur_winner]["mean_pur"]:.1%})')


def plot_method_vs_ground_truth(
    results: dict[str, dict[str, Any]],
    all_metrics: dict[str, dict[str, float | int]],
    df: pd.DataFrame,
) -> None:
    """Plot 2D clustering visualizations for each method and ground truth."""
    methods = list(all_metrics.keys())
    sns.set_theme(style='whitegrid', font_scale=1.1)

    fig, axes = plt.subplots(1, 5, figsize=(32, 6))

    for idx, name in enumerate(methods):
        result = results[name]
        labels = result['labels']
        x_2d = result['X_2d']
        n_clusters = result['nc']

        cmap = plt.colormaps.get_cmap('tab20')
        colors = np.array(['lightgrey'] * len(labels), dtype=object)

        for cid in range(n_clusters):
            member_mask = labels == cid
            colors[member_mask] = to_hex(cmap(cid % 20))

        axes[idx].scatter(
            x_2d[:, 0],
            x_2d[:, 1],
            c=colors,
            alpha=0.35,
            s=6,
            edgecolors='none',
        )
        metrics = all_metrics[name]
        axes[idx].set_title(
            f'{name}\n{n_clusters} clusters | NMI={metrics["nmi"]:.3f} | Pur={metrics["mean_pur"]:.0%}',
            fontsize=10,
            fontweight='bold',
        )
        axes[idx].set_xlabel('UMAP-1')
        if idx == 0:
            axes[idx].set_ylabel('UMAP-2')

    x_2d_gt = results[methods[0]]['X_2d']
    axes[4].scatter(
        x_2d_gt[:, 0],
        x_2d_gt[:, 1],
        c=df['_gt_label'],
        cmap='tab20',
        alpha=0.35,
        s=6,
        edgecolors='none',
    )
    axes[4].set_title(
        'Ground Truth\n(36 hidden prompts)',
        fontsize=10,
        fontweight='bold',
    )
    axes[4].set_xlabel('UMAP-1')

    fig.suptitle(
        '4-Method Comparison: Blind Clustering vs Ground Truth',
        fontsize=14,
        fontweight='bold',
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(
        str(FIG_DIR / '4method_comparison_vs_ground_truth.png'),
        dpi=300,
        bbox_inches='tight',
    )
    plt.show()
    plt.close(fig)


def plot_cluster_purity(
    results: dict[str, dict[str, Any]],
    df: pd.DataFrame,
) -> None:
    """Plot cluster purity bars for each method."""
    methods = list(results.keys())
    fig, axes = plt.subplots(4, 1, figsize=(16, 16))

    prompts = df['_gt_prompt'].values

    for idx, name in enumerate(methods):
        labels = results[name]['labels']
        purity_map: dict[int, dict[str, Any]] = {}

        for cid in sorted(set(labels)):
            if cid == -1:
                continue
            member_mask = labels == cid
            dist = Counter(prompts[member_mask])
            top_prompt, top_count = dist.most_common(1)[0]
            purity_map[cid] = {
                'purity': top_count / member_mask.sum(),
                'size': int(member_mask.sum()),
                'prompt': top_prompt,
            }

        cluster_ids = sorted(
            purity_map.keys(),
            key=lambda cid: purity_map[cid]['purity'],
            reverse=True,
        )
        purities = [purity_map[cid]['purity'] for cid in cluster_ids]
        colors = ['#4CAF50' if purity >= 0.7 else '#FF9800' if purity >= 0.3 else '#f44336' for purity in purities]

        axes[idx].bar(
            range(len(cluster_ids)),
            purities,
            color=colors,
            edgecolor='white',
            lw=0.5,
        )
        n_high = sum(1 for purity in purities if purity >= 0.7)
        n_low = sum(1 for purity in purities if purity < 0.3)

        axes[idx].set_title(
            f'{name} — {n_high} high-purity, {n_low} mixed (mean={np.mean(purities):.2f})',
            fontweight='bold',
        )
        axes[idx].set_ylabel('Purity')
        axes[idx].set_xticks(range(len(cluster_ids)))
        axes[idx].set_xticklabels(
            [f'C{cid}' for cid in cluster_ids],
            fontsize=5,
            rotation=90,
        )
        axes[idx].axhline(y=np.mean(purities), color='red', ls='--', alpha=0.5)
        axes[idx].legend(
            handles=[
                Patch(fc='#4CAF50', label=f'High≥70% ({n_high})'),
                Patch(fc='#FF9800', label='Med'),
                Patch(fc='#f44336', label=f'Low<30% ({n_low})'),
            ],
            fontsize=7,
            loc='upper right',
        )

    fig.suptitle(
        'Cluster Purity — All Methods vs Hidden Prompts',
        fontsize=14,
        fontweight='bold',
    )
    plt.tight_layout()
    fig.savefig(
        str(FIG_DIR / 'cluster_purity_all_methods.png'),
        dpi=300,
        bbox_inches='tight',
    )
    plt.show()
    plt.close(fig)


def plot_head_to_head_metrics(
    all_metrics: dict[str, dict[str, float | int]],
) -> None:
    """Plot bar charts comparing key metrics across methods."""
    methods = list(all_metrics.keys())
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    x_methods = np.arange(len(methods))
    width = 0.18

    for idx, (key, label) in enumerate([('ari', 'ARI'), ('nmi', 'NMI'), ('vm', 'V-Meas')]):
        vals = [all_metrics[m][key] for m in methods]
        axes[0].bar(
            x_methods + idx * width - width,
            vals,
            width,
            label=label,
            edgecolor='white',
            alpha=0.85,
        )

    axes[0].set_title('HDBSCAN — External Metrics', fontweight='bold')
    axes[0].set_xticks(x_methods)
    axes[0].set_xticklabels(methods, rotation=15)
    axes[0].legend()
    axes[0].set_ylabel('Score')

    for idx, (key, label) in enumerate([('mean_pur', 'Mean'), ('wt_pur', 'Weighted')]):
        vals = [all_metrics[m][key] for m in methods]
        axes[1].bar(
            x_methods + idx * width - width / 2,
            vals,
            width,
            label=label,
            edgecolor='white',
            alpha=0.85,
        )

    axes[1].set_title('HDBSCAN — Purity', fontweight='bold')
    axes[1].set_xticks(x_methods)
    axes[1].set_xticklabels(methods, rotation=15)
    axes[1].legend()
    axes[1].set_ylabel('Purity')

    for idx, (key, label) in enumerate([('km_ari', 'ARI'), ('km_nmi', 'NMI')]):
        vals = [all_metrics[m][key] for m in methods]
        axes[2].bar(
            x_methods + idx * width - width / 2,
            vals,
            width,
            label=label,
            edgecolor='white',
            alpha=0.85,
        )

    axes[2].set_title('KMeans-36 — External Metrics', fontweight='bold')
    axes[2].set_xticks(x_methods)
    axes[2].set_xticklabels(methods, rotation=15)
    axes[2].legend()
    axes[2].set_ylabel('Score')

    fig.suptitle(
        'Head-to-Head: All 4 Methods',
        fontsize=14,
        fontweight='bold',
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(
        str(FIG_DIR / 'head_to_head_all_4_methods.png'),
        dpi=300,
        bbox_inches='tight',
    )
    plt.show()
    plt.close(fig)


def plot_best_method_topic_map(
    best_method: str,
    results: dict[str, dict[str, Any]],
    x_tfidf_sparse: Any,
    feat_names: np.ndarray,
) -> None:
    """Plot the topic map for the best-performing method."""
    result = results[best_method]
    labels = result['labels']
    x_2d = result['X_2d']

    topics: dict[int, list[tuple[str, float]]] = {}
    for cid in sorted(set(labels)):
        if cid == -1:
            continue
        member_mask = labels == cid
        mean_tfidf = x_tfidf_sparse[member_mask].mean(axis=0).A1
        top_indices = mean_tfidf.argsort()[::-1][:8]
        topics[cid] = [(str(feat_names[int(idx)]), float(mean_tfidf[int(idx)])) for idx in top_indices]

    fig, ax = plt.subplots(figsize=(16, 12))
    cmap = plt.colormaps.get_cmap('tab20')

    for cid in sorted(set(labels)):
        member_mask = labels == cid
        if cid == -1:
            ax.scatter(x_2d[member_mask, 0], x_2d[member_mask, 1], c='lightgrey', alpha=0.1, s=4)
            continue

        keywords = topics.get(cid, [('?', 0.0)])
        ax.scatter(
            x_2d[member_mask, 0],
            x_2d[member_mask, 1],
            c=[cmap(cid % 20)],
            alpha=0.4,
            s=10,
            edgecolors='none',
            label=f'T{cid}: {", ".join([kw[0] for kw in keywords[:3]])}',
        )
        center_x = x_2d[member_mask, 0].mean()
        center_y = x_2d[member_mask, 1].mean()
        ax.annotate(
            f'{cid}:{keywords[0][0]}',
            (center_x, center_y),
            fontsize=5,
            fontweight='bold',
            ha='center',
            bbox=dict(
                boxstyle='round,pad=0.2',
                fc='white',
                alpha=0.7,
                ec='gray',
                lw=0.5,
            ),
        )

    ax.set_title(
        f'{best_method} Topic Map — Investigator View',
        fontsize=14,
        fontweight='bold',
    )
    ax.legend(
        fontsize=4.5,
        loc='center left',
        bbox_to_anchor=(1, 0.5),
        ncol=2,
        framealpha=0.9,
    )
    plt.tight_layout()
    fig.savefig(
        str(FIG_DIR / 'best_method_topic_map.png'),
        dpi=300,
        bbox_inches='tight',
    )
    plt.show()
    plt.close(fig)


def export_results(
    df: pd.DataFrame,
    results: dict[str, dict[str, Any]],
    output_path: str = '4method_results.csv',
) -> None:
    """Export per-conversation clustering assignments."""
    export_df = df[['convo_id', 'num_messages', 'num_users', 'word_count', '_gt_prompt']].copy()

    for name, result in results.items():
        safe_name = name.lower().replace('-', '_').replace(' ', '_')
        export_df[f'{safe_name}_hdbscan'] = result['labels']
        export_df[f'{safe_name}_km36'] = result['km36']

    export_df.to_csv(output_path, index=False)


def print_final_ranking(all_metrics: dict[str, dict[str, float | int]]) -> None:
    """Print the final ranking by NMI."""
    print('\n' + '=' * 70)
    print('FINAL RANKING (by NMI)')
    print('=' * 70)

    ranked = sorted(
        all_metrics,
        key=lambda method: float(all_metrics[method]['nmi']),
        reverse=True,
    )
    for rank, name in enumerate(ranked, 1):
        metrics = all_metrics[name]
        print(
            f'  #{rank} {name:<12} '
            f'NMI={metrics["nmi"]:.4f}  '
            f'ARI={metrics["ari"]:.4f}  '
            f'Purity={metrics["mean_pur"]:.1%}  '
            f'Hi-Pur={metrics["hi_pur"]}  '
            f'Clusters={metrics["nc"]}  '
            f'Noise={metrics["nn_pct"]:.1%}'
        )


def main() -> None:
    """Run the full clustering analysis pipeline."""
    setup_environment()
    print('Dependencies installed.')

    stopwords = get_all_stopwords()

    df, all_msg_texts = load_dataset()
    df = preprocess_dataframe(df, stopwords)

    print(f'Conversations: {len(df):,}')
    print(f'Hidden prompts: {df["_gt_prompt"].nunique()} (NOT used in pipeline)')

    embeddings, x_tfidf_sparse, feat_names = build_all_embeddings(
        df,
        all_msg_texts,
        stopwords,
    )

    results = run_clustering(embeddings)
    gt_labels = df['_gt_label'].to_numpy(dtype=int)
    all_metrics = compute_metrics_for_all_methods(results, gt_labels)

    print_comparison_table(all_metrics)
    plot_method_vs_ground_truth(results, all_metrics, df)
    plot_cluster_purity(results, df)
    plot_head_to_head_metrics(all_metrics)

    best_method = max(all_metrics, key=lambda method: float(all_metrics[method]['nmi']))
    print(f'Best method by NMI: {best_method}')
    plot_best_method_topic_map(
        best_method,
        results,
        x_tfidf_sparse,
        feat_names,
    )

    export_results(df, results)
    print_final_ranking(all_metrics)


if __name__ == '__main__':
    main()
