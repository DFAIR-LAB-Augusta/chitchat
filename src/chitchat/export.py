from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from .cc_types import ClusteringResult


def export_results(
    df: pd.DataFrame,
    results: dict[str, ClusteringResult],
    output_path: str = '4method_results.csv',
) -> None:
    """Export per-conversation clustering assignments."""
    export_df = df[['convo_id', 'num_messages', 'num_users', 'word_count', '_gt_prompt']].copy()

    for name, result in results.items():
        safe_name = name.lower().replace('-', '_').replace(' ', '_')
        export_df[f'{safe_name}_hdbscan'] = result.labels
        export_df[f'{safe_name}_km36'] = result.km36

    export_df.to_csv(output_path, index=False)
