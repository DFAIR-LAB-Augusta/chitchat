from dataclasses import dataclass
from typing import Any

import numpy as np

from numpy.typing import NDArray


@dataclass(slots=True)
class ClusteringResult:
    x_in: NDArray[np.float64]
    x_uc: NDArray[np.float64]
    x_2d: NDArray[np.float64]
    labels: NDArray[np.int64]
    km36: NDArray[np.int64]
    n_clusters: int
    n_noise: int


@dataclass(slots=True)
class MetricResult:
    nc: int
    nn: int
    nn_pct: float
    sil: float
    ch: float
    db: float
    ari: float
    ami: float
    nmi: float
    vm: float
    hom: float
    comp: float
    fmi: float
    km_ari: float
    km_nmi: float
    mean_pur: float
    wt_pur: float
    hi_pur: int
    largest_cluster_pct: float
    mean_cluster_size: float
    median_cluster_size: float
    mean_prompt_fragmentation: float
    mean_cluster_contamination: float


@dataclass(slots=True)
class EmbeddingBundle:
    embeddings: dict[str, NDArray[np.float64]]
    x_tfidf_sparse: Any
    feat_names: NDArray[np.str_]
