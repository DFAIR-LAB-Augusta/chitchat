from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from matplotlib.colors import to_hex
from matplotlib.patches import Patch

from .config import FIG_DIR

if TYPE_CHECKING:
    import pandas as pd

    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from .cc_types import ClusteringResult, MetricResult


def save_and_close(fig: Figure, filename: str) -> None:
    """Save, display, and close a matplotlib figure."""
    output_path = FIG_DIR / filename
    fig.savefig(
        str(output_path),
        dpi=300,
        bbox_inches='tight',
    )
    plt.show()
    plt.close(fig)


def plot_method_vs_ground_truth(
    results: dict[str, ClusteringResult],
    all_metrics: dict[str, MetricResult],
    df: pd.DataFrame,
) -> None:
    """Plot 2D clustering visualizations for each method and ground truth."""
    methods = list(all_metrics.keys())
    sns.set_theme(style='whitegrid', font_scale=1.1)

    fig, axes = plt.subplots(1, 5, figsize=(32, 6))

    for idx, name in enumerate(methods):
        result = results[name]
        labels = result.labels
        x_2d = result.x_2d
        n_clusters = result.n_clusters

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
            f'{name}\n{n_clusters} clusters | NMI={metrics.nmi:.3f} | Pur={metrics.mean_pur:.0%}',
            fontsize=10,
            fontweight='bold',
        )
        axes[idx].set_xlabel('UMAP-1')

        if idx == 0:
            axes[idx].set_ylabel('UMAP-2')

    x_2d_gt = results[methods[0]].x_2d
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
    save_and_close(fig, '4method_comparison_vs_ground_truth.png')


def plot_cluster_purity(
    results: dict[str, ClusteringResult],
    df: pd.DataFrame,
) -> None:
    """Plot cluster purity bars for each method."""
    methods = list(results.keys())
    fig, axes = plt.subplots(4, 1, figsize=(16, 16))

    prompts = df['_gt_prompt'].to_numpy()

    for idx, name in enumerate(methods):
        labels = results[name].labels
        purity_map: dict[int, dict[str, Any]] = {}

        for cid in sorted(set(labels)):
            if cid == -1:
                continue

            member_mask = labels == cid
            dist = Counter(prompts[member_mask])
            top_prompt, top_count = dist.most_common(1)[0]

            purity_map[cid] = {
                'purity': top_count / int(member_mask.sum()),
                'size': int(member_mask.sum()),
                'prompt': top_prompt,
            }

        cluster_ids = sorted(
            purity_map.keys(),
            key=lambda cid: float(purity_map[cid]['purity']),
            reverse=True,
        )
        purities = [float(purity_map[cid]['purity']) for cid in cluster_ids]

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
        mean_purity = float(np.mean(purities)) if purities else 0.0

        axes[idx].set_title(
            f'{name} — {n_high} high-purity, {n_low} mixed (mean={mean_purity:.2f})',
            fontweight='bold',
        )
        axes[idx].set_ylabel('Purity')
        axes[idx].set_xticks(range(len(cluster_ids)))
        axes[idx].set_xticklabels(
            [f'C{cid}' for cid in cluster_ids],
            fontsize=5,
            rotation=90,
        )
        axes[idx].axhline(y=mean_purity, color='red', ls='--', alpha=0.5)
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
    save_and_close(fig, 'cluster_purity_all_methods.png')


def plot_head_to_head_metrics(
    all_metrics: dict[str, MetricResult],
) -> None:
    """Plot bar charts comparing key metrics across methods."""
    methods = list(all_metrics.keys())
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    x_methods = np.arange(len(methods))
    width = 0.18

    for idx, (key, label) in enumerate([('ari', 'ARI'), ('nmi', 'NMI'), ('vm', 'V-Meas')]):
        values = [getattr(all_metrics[method], key) for method in methods]
        axes[0].bar(
            x_methods + idx * width - width,
            values,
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
        values = [getattr(all_metrics[method], key) for method in methods]
        axes[1].bar(
            x_methods + idx * width - width / 2,
            values,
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
        values = [getattr(all_metrics[method], key) for method in methods]
        axes[2].bar(
            x_methods + idx * width - width / 2,
            values,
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
    save_and_close(fig, 'head_to_head_all_4_methods.png')


def plot_best_method_topic_map(
    best_method: str,
    results: dict[str, ClusteringResult],
    x_tfidf_sparse: Any,
    feat_names: NDArray[np.str_],
) -> None:
    """Plot the topic map for the best-performing method."""
    result = results[best_method]
    labels = result.labels
    x_2d = result.x_2d

    topics: dict[int, list[tuple[str, float]]] = {}

    for cid in sorted(set(labels)):
        if cid == -1:
            continue

        member_mask = labels == cid
        mean_tfidf = x_tfidf_sparse[member_mask].mean(axis=0).A1
        top_indices = mean_tfidf.argsort()[::-1][:8]

        topics[cid] = [
            (str(feat_names[int(feature_idx)]), float(mean_tfidf[int(feature_idx)])) for feature_idx in top_indices
        ]

    fig, ax = plt.subplots(figsize=(16, 12))
    cmap = plt.colormaps.get_cmap('tab20')

    for cid in sorted(set(labels)):
        member_mask = labels == cid

        if cid == -1:
            ax.scatter(
                x_2d[member_mask, 0],
                x_2d[member_mask, 1],
                c='lightgrey',
                alpha=0.1,
                s=4,
            )
            continue

        keywords = topics.get(cid, [('?', 0.0)])
        ax.scatter(
            x_2d[member_mask, 0],
            x_2d[member_mask, 1],
            c=[cmap(cid % 20)],
            alpha=0.4,
            s=10,
            edgecolors='none',
            label=f'T{cid}: {", ".join(keyword for keyword, _ in keywords[:3])}',
        )

        center_x = float(x_2d[member_mask, 0].mean())
        center_y = float(x_2d[member_mask, 1].mean())

        ax.annotate(
            f'{cid}:{keywords[0][0]}',
            (center_x, center_y),
            fontsize=5,
            fontweight='bold',
            ha='center',
            bbox={
                'boxstyle': 'round,pad=0.2',
                'fc': 'white',
                'alpha': 0.7,
                'ec': 'gray',
                'lw': 0.5,
            },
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
    save_and_close(fig, 'best_method_topic_map.png')
