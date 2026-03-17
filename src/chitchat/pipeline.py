from __future__ import annotations

from .clustering import run_clustering
from .dataset import load_dataset
from .embeddings import build_all_embeddings
from .environment import setup_environment
from .export import export_results
from .metrics import compute_metrics_for_all_methods
from .plotting import (
    plot_best_method_topic_map,
    plot_cluster_purity,
    plot_head_to_head_metrics,
    plot_method_vs_ground_truth,
)
from .preprocessing import get_all_stopwords, preprocess_dataframe
from .reporting import print_comparison_table, print_final_ranking


def run_pipeline() -> None:
    """Run the full clustering analysis pipeline."""
    setup_environment()
    print('Dependencies installed.')

    stopwords = get_all_stopwords()

    df, all_msg_texts = load_dataset()
    df = preprocess_dataframe(df, stopwords)

    print(f'Conversations: {len(df):,}')
    print(f'Hidden prompts: {df["_gt_prompt"].nunique()} (NOT used in pipeline)')

    embedding_bundle = build_all_embeddings(
        df,
        all_msg_texts,
        stopwords,
    )

    results = run_clustering(embedding_bundle.embeddings)
    gt_labels = df['_gt_label'].to_numpy(dtype=int)
    all_metrics = compute_metrics_for_all_methods(results, gt_labels)

    print_comparison_table(all_metrics)
    plot_method_vs_ground_truth(results, all_metrics, df)
    plot_cluster_purity(results, df)
    plot_head_to_head_metrics(all_metrics)

    best_method = max(
        all_metrics,
        key=lambda method: all_metrics[method].nmi,
    )
    print(f'Best method by NMI: {best_method}')

    plot_best_method_topic_map(
        best_method,
        results,
        embedding_bundle.x_tfidf_sparse,
        embedding_bundle.feat_names,
    )

    export_results(df, results)
    print_final_ranking(all_metrics)
