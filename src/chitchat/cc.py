import gc
import os
import re
import time

from collections import Counter
from pathlib import Path

import chitchat_dataset as ccc
import hdbscan
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap

from fastembed import TextEmbedding
from gensim.models import Word2Vec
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
FIG_DIR.mkdir(parents=True, exist_ok=True)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# Force CPU for embeddings (more stable)
# os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
# Install only what we need — avoid pulling in tensorflow
# !pip install -q chitchat-dataset fastembed scikit-learn umap-learn hdbscan gensim wordcloud


gc.collect()
print('Dependencies installed.')


dataset = ccc.Dataset()
records = []
all_msg_texts = []

for k in list(dataset.keys()):
    convo = dataset[k]
    texts, senders, mc = [], set(), 0
    for mg in convo['messages']:
        for msg in mg:
            texts.append(msg['text'])
            senders.add(msg['sender'])
            mc += 1
            all_msg_texts.append(msg['text'])
    prompt = convo.get('prompt', '').strip() or 'NO_PROMPT'
    records.append({
        'convo_id': k,
        '_gt_prompt': prompt,
        'chat_text': ' '.join(texts),
        'num_messages': mc,
        'num_users': len(senders),
    })

df = pd.DataFrame(records)


def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


chat_sw = set([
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
])
all_stopwords = set(ENGLISH_STOP_WORDS) | chat_sw

df['clean_text'] = df['chat_text'].apply(clean_text)
df['tokens'] = df['clean_text'].apply(lambda x: [w for w in x.split() if w not in all_stopwords and len(w) > 1])
df['word_count'] = df['tokens'].apply(len)
df = df[df['word_count'] >= 10].reset_index(drop=True)

prompt_to_id = {p: i for i, p in enumerate(sorted(df['_gt_prompt'].unique()))}
df['_gt_label'] = df['_gt_prompt'].map(prompt_to_id)

print(f'Conversations: {len(df):,}')
print(f'Hidden prompts: {df["_gt_prompt"].nunique()} (NOT used in pipeline)')


print('Loading Jina v2 small...')
t0 = time.time()
jina_model = TextEmbedding('jinaai/jina-embeddings-v2-small-en')

# Encode in batches to manage memory
print('Encoding conversations...')
jina_vecs = np.array(list(jina_model.embed(df['chat_text'].tolist(), batch_size=32)))
jina_vecs = normalize(jina_vecs)
print(f'  Jina v2: {jina_vecs.shape}, Time: {time.time() - t0:.1f}s')

# Free model from memory
del jina_model

gc.collect()


print('Loading all-MiniLM-L6-v2...')
t0 = time.time()
minilm_model = TextEmbedding('sentence-transformers/all-MiniLM-L6-v2')

print('Encoding conversations...')
minilm_vecs = np.array(list(minilm_model.embed(df['chat_text'].tolist(), batch_size=32)))
minilm_vecs = normalize(minilm_vecs)
print(f'  MiniLM: {minilm_vecs.shape}, Time: {time.time() - t0:.1f}s')

del minilm_model
gc.collect()


t0 = time.time()
tfidf = TfidfVectorizer(
    max_features=5000, min_df=5, max_df=0.75, ngram_range=(1, 2), stop_words=list(all_stopwords), sublinear_tf=True
)
X_tfidf_sparse = tfidf.fit_transform(df['clean_text'])
feat_names = tfidf.get_feature_names_out()

svd_tf = TruncatedSVD(n_components=100, random_state=42)
tfidf_vecs = svd_tf.fit_transform(X_tfidf_sparse)
print(
    f'  TF-IDF SVD: {tfidf_vecs.shape}, Variance: {svd_tf.explained_variance_ratio_.sum():.1%}, Time: {time.time() - t0:.1f}s'  # noqa: E501
)

t0 = time.time()
# Tokenize individual messages for training
all_msg_tokens = []
for text in all_msg_texts:
    tokens = [w for w in clean_text(text).split() if w not in all_stopwords and len(w) > 1]
    if len(tokens) >= 3:
        all_msg_tokens.append(tokens)

sentences = df['tokens'].tolist()
print(f'Training W2V on {len(all_msg_tokens) + len(sentences):,} sequences...')
w2v = Word2Vec(
    sentences=all_msg_tokens + sentences,
    vector_size=300,
    window=8,
    min_count=3,
    sg=1,
    workers=4,
    epochs=10,
    seed=42,
    sample=1e-4,
)

# SIF weighting
word_freq = Counter()
for t in sentences:
    word_freq.update(t)
total = sum(word_freq.values())
wp = {w: c / total for w, c in word_freq.items()}
SIF_A = 1e-3

X_sif = np.zeros((len(sentences), 300))
for i, tokens in enumerate(sentences):
    vecs, wts = [], []
    for w in tokens:
        if w in w2v.wv:
            wts.append(SIF_A / (SIF_A + wp.get(w, 1e-8)))
            vecs.append(w2v.wv[w])
    if vecs:
        vecs_arr = np.array(vecs)
        wts_arr = np.array(wts).reshape(-1, 1)
        X_sif[i] = (vecs_arr * wts_arr).sum(axis=0) / wts_arr.sum()

# Remove first PC + normalize
svd1 = TruncatedSVD(n_components=1, random_state=42)
svd1.fit(X_sif)
X_sif = X_sif - X_sif.dot(svd1.components_.T).dot(svd1.components_)
sif_vecs = normalize(X_sif)
print(f'  W2V-SIF: {sif_vecs.shape}, Vocab: {len(w2v.wv):,}, Time: {time.time() - t0:.1f}s')

# Free W2V model
del w2v, all_msg_tokens, all_msg_texts
gc.collect()

# Collect all embeddings
embeddings = {
    'Jina-v2': jina_vecs,
    'MiniLM': minilm_vecs,
    'TF-IDF': tfidf_vecs,
    'W2V-SIF': sif_vecs,
}
print(f'\nAll 4 embeddings ready: {list(embeddings.keys())}')


results = {}

for name, X_in in embeddings.items():
    print(f'\n{"=" * 50}')
    print(f'{name} ({X_in.shape[1]}d)')
    print(f'{"=" * 50}')
    t0 = time.time()

    uc = umap.UMAP(n_components=15, n_neighbors=30, min_dist=0.0, metric='cosine', random_state=42).fit_transform(X_in)
    uv = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.15, metric='cosine', random_state=42).fit_transform(X_in)

    labels = hdbscan.HDBSCAN(
        min_cluster_size=30, min_samples=10, metric='euclidean', cluster_selection_method='eom'
    ).fit_predict(uc)  # type: ignore
    nc = len(set(labels)) - (1 if -1 in labels else 0)
    nn = (labels == -1).sum()

    km36 = MiniBatchKMeans(n_clusters=36, random_state=42, batch_size=1000, n_init=10)
    km36_labels = km36.fit_predict(X_in)

    results[name] = {'X_in': X_in, 'X_uc': uc, 'X_2d': uv, 'labels': labels, 'km36': km36_labels, 'nc': nc, 'nn': nn}
    print(f'  Clusters: {nc}, Noise: {nn} ({nn / len(labels):.1%}), Time: {time.time() - t0:.1f}s')


gt = df['_gt_label'].values


def compute_all_metrics(labels, X_embed, gt_labels, km36_labels, X_in):
    mask = labels >= 0
    nc = len(set(labels)) - (1 if -1 in labels else 0)
    nn = (labels == -1).sum()
    sil = silhouette_score(X_embed[mask], labels[mask]) if mask.sum() > 1 and len(set(labels[mask])) > 1 else 0
    ch = calinski_harabasz_score(X_embed[mask], labels[mask]) if mask.sum() > 1 and len(set(labels[mask])) > 1 else 0
    db = davies_bouldin_score(X_embed[mask], labels[mask]) if mask.sum() > 1 and len(set(labels[mask])) > 1 else 0
    ari = adjusted_rand_score(gt_labels[mask], labels[mask])
    nmi = normalized_mutual_info_score(gt_labels[mask], labels[mask])
    vm = v_measure_score(gt_labels[mask], labels[mask])
    hom = homogeneity_score(gt_labels[mask], labels[mask])
    comp = completeness_score(gt_labels[mask], labels[mask])
    km_ari = adjusted_rand_score(gt_labels, km36_labels)
    km_nmi = normalized_mutual_info_score(gt_labels, km36_labels)
    purs, szs = [], []
    for cid in sorted(set(labels)):
        if cid == -1:
            continue
        m = labels == cid
        dist = Counter(gt_labels[m])
        purs.append(dist.most_common(1)[0][1] / m.sum())
        szs.append(m.sum())
    ami = adjusted_mutual_info_score(gt_labels[mask], labels[mask])
    fmi = fowlkes_mallows_score(gt_labels[mask], labels[mask])

    cluster_sizes = [np.sum(labels == cid) for cid in set(labels) if cid != -1]
    largest_cluster_pct = max(cluster_sizes) / len(labels) if cluster_sizes else 0
    mean_cluster_size = float(np.mean(cluster_sizes)) if cluster_sizes else 0
    median_cluster_size = float(np.median(cluster_sizes)) if cluster_sizes else 0

    prompt_fragmentation = []
    for p in np.unique(gt_labels):
        m = gt_labels == p
        assigned = labels[m]
        assigned = assigned[assigned >= 0]
        prompt_fragmentation.append(len(set(assigned)))

    mean_prompt_fragmentation = float(np.mean(prompt_fragmentation)) if prompt_fragmentation else 0

    cluster_contamination = []
    for cid in set(labels):
        if cid == -1:
            continue
        m = labels == cid
        cluster_contamination.append(len(set(gt_labels[m])))

    mean_cluster_contamination = float(np.mean(cluster_contamination)) if cluster_contamination else 0
    return {
        'nc': nc,
        'nn': nn,
        'nn_pct': nn / len(labels),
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
        'mean_pur': np.mean(purs) if purs else 0,
        'wt_pur': np.average(purs, weights=szs) if purs else 0,
        'hi_pur': sum(1 for p in purs if p >= 0.7),
        'largest_cluster_pct': largest_cluster_pct,
        'mean_cluster_size': mean_cluster_size,
        'median_cluster_size': median_cluster_size,
        'mean_prompt_fragmentation': mean_prompt_fragmentation,
        'mean_cluster_contamination': mean_cluster_contamination,
    }


all_metrics = {}
for name in results:
    r = results[name]
    all_metrics[name] = compute_all_metrics(r['labels'], r['X_uc'], gt, r['km36'], r['X_in'])

# ── Print comparison table ──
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
    ('NMI (↑)', 'nmi', 'f'),
    ('V-Measure (↑)', 'vm', 'f'),
    ('Homogeneity (↑)', 'hom', 'f'),
    ('Completeness (↑)', 'comp', 'f'),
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
    vals = [all_metrics[m][key] for m in methods]
    best_idx = np.argmax(vals) if fmt != 'f' or key != 'db' else np.argmin(vals)
    for i, v in enumerate(vals):
        if fmt == 'f':
            s = f'{v:.4f}'
        elif fmt == 'f1':
            s = f'{v:.1f}'
        elif fmt == '%':
            s = f'{v:.1%}'
        elif fmt == 'd':
            s = f'{v}'
        else:
            s = str(v)
        marker = ' ◀' if i == best_idx and fmt is not None else '  '
        line += f' {s:>10}{marker}'
    print(line)

# Highlight winner
print(f'\n{"=" * len(header)}')
nmi_winner = max(all_metrics, key=lambda m: all_metrics[m]['nmi'])
ari_winner = max(all_metrics, key=lambda m: all_metrics[m]['ari'])
pur_winner = max(all_metrics, key=lambda m: all_metrics[m]['mean_pur'])
print(f'  Best by NMI:    {nmi_winner} ({all_metrics[nmi_winner]["nmi"]:.4f})')
print(f'  Best by ARI:    {ari_winner} ({all_metrics[ari_winner]["ari"]:.4f})')
print(f'  Best by Purity: {pur_winner} ({all_metrics[pur_winner]["mean_pur"]:.1%})')


sns.set_theme(style='whitegrid', font_scale=1.1)

fig, axes = plt.subplots(1, 5, figsize=(32, 6))

for i, name in enumerate(methods):
    r = results[name]
    labels = r['labels']
    X_2d = r['X_2d']
    nc = r['nc']
    cmap = plt.colormaps.get_cmap('tab20')
    colors = np.array(['lightgrey'] * len(labels), dtype=object)
    for cid in range(nc):
        m = labels == cid
        colors[m] = matplotlib.colors.to_hex(cmap(cid % 20))  # type: ignore
    axes[i].scatter(X_2d[:, 0], X_2d[:, 1], c=colors, alpha=0.35, s=6, edgecolors='none')
    m = all_metrics[name]
    axes[i].set_title(
        f'{name}\n{nc} clusters | NMI={m["nmi"]:.3f} | Pur={m["mean_pur"]:.0%}', fontsize=10, fontweight='bold'
    )
    axes[i].set_xlabel('UMAP-1')
    if i == 0:
        axes[i].set_ylabel('UMAP-2')

# Ground truth
X_2d_gt = results[methods[0]]['X_2d']
axes[4].scatter(X_2d_gt[:, 0], X_2d_gt[:, 1], c=df['_gt_label'], cmap='tab20', alpha=0.35, s=6, edgecolors='none')
axes[4].set_title('Ground Truth\n(36 hidden prompts)', fontsize=10, fontweight='bold')
axes[4].set_xlabel('UMAP-1')

fig.suptitle('4-Method Comparison: Blind Clustering vs Ground Truth', fontsize=14, fontweight='bold', y=1.03)

plt.tight_layout()
fig.savefig(str(FIG_DIR / '4method_comparison_vs_ground_truth.png'), dpi=300, bbox_inches='tight')
plt.show()
plt.close(fig)


fig, axes = plt.subplots(4, 1, figsize=(16, 16))

for i, name in enumerate(methods):
    labels = results[name]['labels']
    prompts = df['_gt_prompt'].values
    pm = {}
    for cid in sorted(set(labels)):
        if cid == -1:
            continue
        m = labels == cid
        dist = Counter(prompts[m])
        tp, tc = dist.most_common(1)[0]
        pm[cid] = {'purity': tc / m.sum(), 'size': m.sum(), 'prompt': tp}

    cids = sorted(pm.keys(), key=lambda c: pm[c]['purity'], reverse=True)
    ps = [pm[c]['purity'] for c in cids]
    colors = ['#4CAF50' if p >= 0.7 else '#FF9800' if p >= 0.3 else '#f44336' for p in ps]

    axes[i].bar(range(len(cids)), ps, color=colors, edgecolor='white', lw=0.5)
    hi = sum(1 for p in ps if p >= 0.7)
    lo = sum(1 for p in ps if p < 0.3)
    axes[i].set_title(f'{name} — {hi} high-purity, {lo} mixed (mean={np.mean(ps):.2f})', fontweight='bold')
    axes[i].set_ylabel('Purity')
    axes[i].set_xticks(range(len(cids)))
    axes[i].set_xticklabels([f'C{c}' for c in cids], fontsize=5, rotation=90)
    axes[i].axhline(y=np.mean(ps), color='red', ls='--', alpha=0.5)
    axes[i].legend(
        handles=[
            Patch(fc='#4CAF50', label=f'High≥70% ({hi})'),
            Patch(fc='#FF9800', label='Med'),
            Patch(fc='#f44336', label=f'Low<30% ({lo})'),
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
fig.savefig(str(FIG_DIR / 'cluster_purity_all_methods.png'), dpi=300, bbox_inches='tight')
plt.show()
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']
x_methods = np.arange(len(methods))
w = 0.18

# Panel 1: External metrics (HDBSCAN)
for j, (key, label) in enumerate([('ari', 'ARI'), ('nmi', 'NMI'), ('vm', 'V-Meas')]):
    vals = [all_metrics[m][key] for m in methods]
    axes[0].bar(x_methods + j * w - w, vals, w, label=label, edgecolor='white', alpha=0.85)
axes[0].set_title('HDBSCAN — External Metrics', fontweight='bold')
axes[0].set_xticks(x_methods)
axes[0].set_xticklabels(methods, rotation=15)
axes[0].legend()
axes[0].set_ylabel('Score')

# Panel 2: Purity
for j, (key, label) in enumerate([('mean_pur', 'Mean'), ('wt_pur', 'Weighted')]):
    vals = [all_metrics[m][key] for m in methods]
    axes[1].bar(x_methods + j * w - w / 2, vals, w, label=label, edgecolor='white', alpha=0.85)
axes[1].set_title('HDBSCAN — Purity', fontweight='bold')
axes[1].set_xticks(x_methods)
axes[1].set_xticklabels(methods, rotation=15)
axes[1].legend()
axes[1].set_ylabel('Purity')

# Panel 3: KMeans-36
for j, (key, label) in enumerate([('km_ari', 'ARI'), ('km_nmi', 'NMI')]):
    vals = [all_metrics[m][key] for m in methods]
    axes[2].bar(x_methods + j * w - w / 2, vals, w, label=label, edgecolor='white', alpha=0.85)
axes[2].set_title('KMeans-36 — External Metrics', fontweight='bold')
axes[2].set_xticks(x_methods)
axes[2].set_xticklabels(methods, rotation=15)
axes[2].legend()
axes[2].set_ylabel('Score')

fig.suptitle('Head-to-Head: All 4 Methods', fontsize=14, fontweight='bold', y=1.03)
plt.tight_layout()
plt.show()


best = max(all_metrics, key=lambda m: all_metrics[m]['nmi'])
print(f'Best method by NMI: {best}')

r = results[best]
labels = r['labels']
X_2d = r['X_2d']

# Keywords per cluster
topics = {}
for cid in sorted(set(labels)):
    if cid == -1:
        continue
    m = labels == cid
    mt = X_tfidf_sparse[m].mean(axis=0).A1  # type: ignore
    top = mt.argsort()[::-1][:8]
    topics[cid] = [(feat_names[i], mt[i]) for i in top]

fig, ax = plt.subplots(figsize=(16, 12))
cmap = plt.colormaps.get_cmap('tab20')

for cid in sorted(set(labels)):
    m = labels == cid
    if cid == -1:
        ax.scatter(X_2d[m, 0], X_2d[m, 1], c='lightgrey', alpha=0.1, s=4)
        continue
    kw = topics.get(cid, [('?',)])
    ax.scatter(
        X_2d[m, 0],
        X_2d[m, 1],
        c=[cmap(cid % 20)],
        alpha=0.4,
        s=10,
        edgecolors='none',
        label=f'T{cid}: {", ".join([t[0] for t in kw[:3]])}',
    )
    cx, cy = X_2d[m, 0].mean(), X_2d[m, 1].mean()
    ax.annotate(
        f'{cid}:{kw[0][0]}',
        (cx, cy),
        fontsize=5,
        fontweight='bold',
        ha='center',
        bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7, ec='gray', lw=0.5),
    )

ax.set_title(f'{best} Topic Map — Investigator View', fontsize=14, fontweight='bold')
ax.legend(fontsize=4.5, loc='center left', bbox_to_anchor=(1, 0.5), ncol=2, framealpha=0.9)
plt.tight_layout()
fig.savefig(str(FIG_DIR / 'best_method_topic_map.png'), dpi=300, bbox_inches='tight')
plt.show()
plt.close()

export = df[['convo_id', 'num_messages', 'num_users', 'word_count', '_gt_prompt']].copy()
for name in results:
    safe = name.lower().replace('-', '_').replace(' ', '_')
    export[f'{safe}_hdbscan'] = results[name]['labels']
    export[f'{safe}_km36'] = results[name]['km36']
export.to_csv('4method_results.csv', index=False)

# Final ranked summary
print('\n' + '=' * 70)
print('FINAL RANKING (by NMI)')
print('=' * 70)
for rank, name in enumerate(sorted(all_metrics, key=lambda m: all_metrics[m]['nmi'], reverse=True), 1):
    m = all_metrics[name]
    print(
        f'  #{rank} {name:<12} NMI={m["nmi"]:.4f}  ARI={m["ari"]:.4f}  '
        f'Purity={m["mean_pur"]:.1%}  Hi-Pur={m["hi_pur"]}  '
        f'Clusters={m["nc"]}  Noise={m["nn_pct"]:.1%}'
    )
