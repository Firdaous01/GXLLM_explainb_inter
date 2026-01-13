"""
Benchmark Visualization

Comprehensive plots for benchmark results.
"""

from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_model_comparison_heatmap(
    results_df: pd.DataFrame,
    metric: str = 'fidelity_positive_mean',
    row_var: str = 'gnn_model',
    col_var: str = 'llm_model',
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    figsize: tuple = (10, 8),
    cmap: str = 'YlGnBu'
) -> plt.Figure:
    """
    Plot heatmap comparing GNN x LLM combinations.
    
    Args:
        results_df: DataFrame with benchmark results
        metric: Metric to visualize
        row_var: Variable for rows
        col_var: Variable for columns
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        cmap: Colormap
        
    Returns:
        Matplotlib figure
    """
    # Pivot table
    pivot = results_df.pivot_table(
        values=metric,
        index=row_var,
        columns=col_var,
        aggfunc='mean'
    )
    
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(
        pivot,
        annot=True,
        fmt='.3f',
        cmap=cmap,
        ax=ax,
        cbar_kws={'label': metric}
    )
    
    if title is None:
        title = f'{metric} by {row_var} x {col_var}'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(col_var.replace('_', ' ').title())
    ax.set_ylabel(row_var.replace('_', ' ').title())
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_explainer_comparison_bars(
    results_df: pd.DataFrame,
    metrics: List[str] = None,
    group_by: str = 'explainer',
    title: str = "Explainer Comparison",
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6)
) -> plt.Figure:
    """
    Plot bar chart comparing explainer methods.
    
    Args:
        results_df: DataFrame with benchmark results
        metrics: Metrics to compare
        group_by: Column to group by
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    if metrics is None:
        metrics = ['fidelity_positive_mean', 'fidelity_negative_mean', 'sparsity_mean']
    
    # Filter to existing columns
    metrics = [m for m in metrics if m in results_df.columns]
    
    # Aggregate
    agg_data = results_df.groupby(group_by)[metrics].mean()
    agg_std = results_df.groupby(group_by)[metrics].std()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(len(agg_data.index))
    width = 0.8 / len(metrics)
    
    colors = sns.color_palette("husl", len(metrics))
    
    for i, metric in enumerate(metrics):
        offset = (i - len(metrics) / 2 + 0.5) * width
        bars = ax.bar(
            x + offset,
            agg_data[metric],
            width,
            label=metric.replace('_', ' ').title(),
            color=colors[i],
            yerr=agg_std[metric] if metric in agg_std else None,
            capsize=3
        )
    
    ax.set_xlabel(group_by.replace('_', ' ').title())
    ax.set_ylabel('Score')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(agg_data.index, rotation=45, ha='right')
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_fidelity_sparsity_tradeoff(
    results_df: pd.DataFrame,
    color_by: str = 'explainer',
    title: str = "Fidelity vs Sparsity Trade-off",
    save_path: Optional[str] = None,
    figsize: tuple = (10, 8)
) -> plt.Figure:
    """
    Plot fidelity vs sparsity scatter plot.
    
    Args:
        results_df: DataFrame with benchmark results
        color_by: Column to use for color coding
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Get unique categories
    categories = results_df[color_by].unique()
    colors = sns.color_palette("husl", len(categories))
    
    for cat, color in zip(categories, colors):
        mask = results_df[color_by] == cat
        ax.scatter(
            results_df.loc[mask, 'sparsity_mean'],
            results_df.loc[mask, 'fidelity_positive_mean'],
            c=[color],
            label=cat,
            alpha=0.7,
            s=100
        )
    
    ax.set_xlabel('Sparsity (lower is better)', fontsize=12)
    ax.set_ylabel('Fidelity+ (higher is better)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(title=color_by.replace('_', ' ').title())
    ax.grid(True, alpha=0.3)
    
    # Add ideal region annotation
    ax.annotate('Ideal Region\n(Low Sparsity, High Fidelity)',
               xy=(0.1, 0.9), xycoords='axes fraction',
               fontsize=10, style='italic', color='green')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_dataset_performance_radar(
    results_df: pd.DataFrame,
    metrics: List[str] = None,
    group_by: str = 'dataset',
    title: str = "Performance Across Datasets",
    save_path: Optional[str] = None,
    figsize: tuple = (10, 10)
) -> plt.Figure:
    """
    Plot radar chart of performance across datasets.
    
    Args:
        results_df: DataFrame with benchmark results
        metrics: Metrics to include in radar
        group_by: Column to group by
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    if metrics is None:
        metrics = ['fidelity_positive_mean', 'fidelity_negative_mean']
    
    metrics = [m for m in metrics if m in results_df.columns]
    
    # Aggregate by group
    agg_data = results_df.groupby(group_by)[metrics].mean()
    
    # Normalize to [0, 1]
    normalized = (agg_data - agg_data.min()) / (agg_data.max() - agg_data.min() + 1e-8)
    
    # Radar chart setup
    categories = metrics
    N = len(categories)
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the circle
    
    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))
    
    colors = sns.color_palette("husl", len(normalized.index))
    
    for (group_name, values), color in zip(normalized.iterrows(), colors):
        values_list = values.tolist()
        values_list += values_list[:1]
        
        ax.plot(angles, values_list, 'o-', linewidth=2, 
               label=group_name, color=color)
        ax.fill(angles, values_list, alpha=0.25, color=color)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.replace('_', '\n') for m in categories], size=9)
    ax.set_title(title, fontsize=14, fontweight='bold', y=1.08)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def generate_latex_tables(
    results_df: pd.DataFrame,
    save_dir: str = "./experiments/tables",
    decimal_places: int = 3
) -> Dict[str, str]:
    """
    Generate LaTeX tables from results.
    
    Args:
        results_df: DataFrame with benchmark results
        save_dir: Directory to save tables
        decimal_places: Decimal places for formatting
        
    Returns:
        Dictionary mapping table name to LaTeX string
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    tables = {}
    
    # Main results table by explainer
    explainer_summary = results_df.groupby('explainer').agg({
        'fidelity_positive_mean': ['mean', 'std'],
        'fidelity_negative_mean': ['mean', 'std'],
        'sparsity_mean': ['mean', 'std']
    }).round(decimal_places)
    
    explainer_summary.columns = ['Fid+ Mean', 'Fid+ Std', 
                                  'Fid- Mean', 'Fid- Std',
                                  'Spars Mean', 'Spars Std']
    
    latex_explainer = explainer_summary.to_latex(
        caption='Explainability Metrics by Method',
        label='tab:explainer_results',
        float_format=f"%.{decimal_places}f"
    )
    tables['explainer_results'] = latex_explainer
    
    # Save to file
    with open(save_dir / 'explainer_results.tex', 'w') as f:
        f.write(latex_explainer)
    
    # Results by dataset
    if 'dataset' in results_df.columns:
        dataset_summary = results_df.groupby('dataset').agg({
            'fidelity_positive_mean': 'mean',
            'fidelity_negative_mean': 'mean',
            'sparsity_mean': 'mean'
        }).round(decimal_places)
        
        latex_dataset = dataset_summary.to_latex(
            caption='Performance by Dataset',
            label='tab:dataset_results',
            float_format=f"%.{decimal_places}f"
        )
        tables['dataset_results'] = latex_dataset
        
        with open(save_dir / 'dataset_results.tex', 'w') as f:
            f.write(latex_dataset)
    
    return tables


def plot_ablation_results(
    ablation_df: pd.DataFrame,
    variable: str,
    metric: str = 'fidelity_positive_mean',
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    figsize: tuple = (10, 6)
) -> plt.Figure:
    """
    Plot ablation study results.
    
    Args:
        ablation_df: DataFrame with ablation results
        variable: Variable being ablated
        metric: Metric to plot
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Aggregate by variable
    agg = ablation_df.groupby(variable)[metric].agg(['mean', 'std'])
    
    x = range(len(agg.index))
    ax.bar(x, agg['mean'], yerr=agg['std'], capsize=5,
          color='steelblue', alpha=0.8)
    
    ax.set_xlabel(variable.replace('_', ' ').title())
    ax.set_ylabel(metric.replace('_', ' ').title())
    ax.set_xticks(x)
    ax.set_xticklabels(agg.index)
    ax.grid(axis='y', alpha=0.3)
    
    if title is None:
        title = f'Ablation: Effect of {variable}'
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig
