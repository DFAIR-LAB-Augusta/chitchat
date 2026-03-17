from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .cc_types import MetricResult


def print_comparison_table(
    all_metrics: dict[str, MetricResult],
) -> None:
    """Print the summary comparison table."""
    methods = list(all_metrics.keys())
    header = f'{"Metric":<28}' + ''.join(f' {method:>12}' for method in methods)
    separator = '-' * len(header)

    print('\n' + '=' * len(header))
    print('HEAD-TO-HEAD COMPARISON — ALL 4 METHODS')
    print('=' * len(header))
    print(header)
    print(separator)

    rows: list[tuple[str, str | None, str | None]] = [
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

    for label, attr_name, fmt in rows:
        if label == '---':
            print(separator)
            continue

        if attr_name is None or fmt is None:
            continue

        line = f'{label:<28}'
        values = [getattr(all_metrics[method], attr_name) for method in methods]

        if attr_name == 'db':
            best_idx = int(np.argmin(values))
        else:
            best_idx = int(np.argmax(values))

        for idx, value in enumerate(values):
            if fmt == 'f':
                text = f'{float(value):.4f}'
            elif fmt == 'f1':
                text = f'{float(value):.1f}'
            elif fmt == '%':
                text = f'{float(value):.1%}'
            elif fmt == 'd':
                text = f'{int(value)}'
            else:
                text = str(value)

            marker = ' ◀' if idx == best_idx else '  '
            line += f' {text:>10}{marker}'

        print(line)

    nmi_winner = max(all_metrics, key=lambda method: all_metrics[method].nmi)
    ari_winner = max(all_metrics, key=lambda method: all_metrics[method].ari)
    purity_winner = max(all_metrics, key=lambda method: all_metrics[method].mean_pur)

    print(f'\n{"=" * len(header)}')
    print(f'  Best by NMI:    {nmi_winner} ({all_metrics[nmi_winner].nmi:.4f})')
    print(f'  Best by ARI:    {ari_winner} ({all_metrics[ari_winner].ari:.4f})')
    print(f'  Best by Purity: {purity_winner} ({all_metrics[purity_winner].mean_pur:.1%})')


def print_final_ranking(
    all_metrics: dict[str, MetricResult],
) -> None:
    """Print the final ranking by NMI."""
    print('\n' + '=' * 70)
    print('FINAL RANKING (by NMI)')
    print('=' * 70)

    ranked = sorted(
        all_metrics,
        key=lambda method: all_metrics[method].nmi,
        reverse=True,
    )

    for rank, name in enumerate(ranked, start=1):
        metrics = all_metrics[name]
        print(
            f'  #{rank} {name:<12} '
            f'NMI={metrics.nmi:.4f}  '
            f'ARI={metrics.ari:.4f}  '
            f'Purity={metrics.mean_pur:.1%}  '
            f'Hi-Pur={metrics.hi_pur}  '
            f'Clusters={metrics.nc}  '
            f'Noise={metrics.nn_pct:.1%}'
        )
