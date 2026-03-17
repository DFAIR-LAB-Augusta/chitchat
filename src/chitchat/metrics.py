from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np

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

from .cc_types import ClusteringResult, MetricResult

if TYPE_CHECKING:
    from numpy.typing import NDArray


def compute_all_metrics(
    labels: NDArray[np.int64],
    x_embed: NDArray[np.float64],
    gt_labels: NDArray[np.int64],
    km36_labels: NDArray[np.int64],
) -> MetricResult:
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

    if mask.sum() > 0:
        ari = float(adjusted_rand_score(gt_labels[mask], labels[mask]))
        ami = float(adjusted_mutual_info_score(gt_labels[mask], labels[mask]))
        nmi = float(normalized_mutual_info_score(gt_labels[mask], labels[mask]))
        vm = float(v_measure_score(gt_labels[mask], labels[mask]))
        hom = float(homogeneity_score(gt_labels[mask], labels[mask]))
        comp = float(completeness_score(gt_labels[mask], labels[mask]))
        fmi = float(fowlkes_mallows_score(gt_labels[mask], labels[mask]))
    else:
        ari = 0.0
        ami = 0.0
        nmi = 0.0
        vm = 0.0
        hom = 0.0
        comp = 0.0
        fmi = 0.0

    km_ari = float(adjusted_rand_score(gt_labels, km36_labels))
    km_nmi = float(normalized_mutual_info_score(gt_labels, km36_labels))

    purities: list[float] = []
    cluster_sizes_for_purity: list[int] = []

    for cid in sorted(set(labels)):
        if cid == -1:
            continue

        member_mask = labels == cid
        dist = Counter(gt_labels[member_mask])
        dominant_count = dist.most_common(1)[0][1]
        purities.append(dominant_count / int(member_mask.sum()))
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

    mean_purity = float(np.mean(purities)) if purities else 0.0
    weighted_purity = float(np.average(purities, weights=cluster_sizes_for_purity)) if purities else 0.0
    high_purity_count = sum(1 for purity in purities if purity >= 0.7)

    return MetricResult(
        nc=n_clusters,
        nn=n_noise,
        nn_pct=n_noise / len(labels),
        sil=sil,
        ch=ch,
        db=db,
        ari=ari,
        ami=ami,
        nmi=nmi,
        vm=vm,
        hom=hom,
        comp=comp,
        fmi=fmi,
        km_ari=km_ari,
        km_nmi=km_nmi,
        mean_pur=mean_purity,
        wt_pur=weighted_purity,
        hi_pur=high_purity_count,
        largest_cluster_pct=largest_cluster_pct,
        mean_cluster_size=mean_cluster_size,
        median_cluster_size=median_cluster_size,
        mean_prompt_fragmentation=mean_prompt_fragmentation,
        mean_cluster_contamination=mean_cluster_contamination,
    )


def compute_metrics_for_all_methods(
    results: dict[str, ClusteringResult],
    gt_labels: NDArray[np.int64],
) -> dict[str, MetricResult]:
    """Compute metrics for every embedding/clustering result."""
    all_metrics: dict[str, MetricResult] = {}

    for name, result in results.items():
        all_metrics[name] = compute_all_metrics(
            labels=result.labels,
            x_embed=result.x_uc,
            gt_labels=gt_labels,
            km36_labels=result.km36,
        )

    return all_metrics
