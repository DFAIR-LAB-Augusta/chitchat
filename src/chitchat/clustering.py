from __future__ import annotations

import time

from typing import TYPE_CHECKING

import hdbscan
import numpy as np
import umap

from sklearn.cluster import MiniBatchKMeans

from .cc_types import ClusteringResult
from .config import (
    HDBSCAN_MIN_CLUSTER_SIZE,
    HDBSCAN_MIN_SAMPLES,
    KMEANS_BATCH_SIZE,
    KMEANS_CLUSTERS,
    KMEANS_N_INIT,
    RANDOM_STATE,
    UMAP_2D_MIN_DIST,
    UMAP_HIGH_DIM_COMPONENTS,
    UMAP_HIGH_DIM_MIN_DIST,
    UMAP_N_NEIGHBORS,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


def run_clustering(
    embeddings: dict[str, NDArray[np.float64]],
) -> dict[str, ClusteringResult]:
    """Run UMAP, HDBSCAN, and KMeans for each embedding type."""
    results: dict[str, ClusteringResult] = {}

    for name, x_in in embeddings.items():
        print(f'\n{"=" * 50}')
        print(f'{name} ({x_in.shape[1]}d)')
        print(f'{"=" * 50}')
        start_time = time.time()

        x_uc = umap.UMAP(
            n_components=UMAP_HIGH_DIM_COMPONENTS,
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_HIGH_DIM_MIN_DIST,
            metric='cosine',
            random_state=RANDOM_STATE,
        ).fit_transform(x_in)
        x_uc = np.asarray(x_uc, dtype=np.float64)

        x_2d = umap.UMAP(
            n_components=2,
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_2D_MIN_DIST,
            metric='cosine',
            random_state=RANDOM_STATE,
        ).fit_transform(x_in)
        x_2d = np.asarray(x_2d, dtype=np.float64)

        labels = hdbscan.HDBSCAN(
            min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
            min_samples=HDBSCAN_MIN_SAMPLES,
            metric='euclidean',
            cluster_selection_method='eom',
        ).fit_predict(x_uc)
        labels = np.asarray(labels, dtype=np.int64)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int((labels == -1).sum())

        kmeans = MiniBatchKMeans(
            n_clusters=KMEANS_CLUSTERS,
            random_state=RANDOM_STATE,
            batch_size=KMEANS_BATCH_SIZE,
            n_init=KMEANS_N_INIT,
        )
        km_labels = kmeans.fit_predict(x_in)
        km_labels = np.asarray(km_labels, dtype=np.int64)

        results[name] = ClusteringResult(
            x_in=np.asarray(x_in, dtype=np.float64),
            x_uc=x_uc,
            x_2d=x_2d,
            labels=labels,
            km36=km_labels,
            n_clusters=n_clusters,
            n_noise=n_noise,
        )

        elapsed = time.time() - start_time
        print(f'  Clusters: {n_clusters}, Noise: {n_noise} ({n_noise / len(labels):.1%}), Time: {elapsed:.1f}s')

    return results
