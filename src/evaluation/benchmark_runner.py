"""
Benchmark Runner

Orchestrates experiments across models, datasets, and explainers.
"""

from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from datetime import datetime
import json
import itertools

import pandas as pd
import numpy as np
import torch
from tqdm import tqdm

from .metrics import compute_all_metrics
from .explainability_metrics import evaluate_all_metrics
from .statistical_tests import compare_methods


class BenchmarkRunner:
    """
    Runs experiments across all combinations of models, datasets, and explainers.
    
    Supports multiple seeds, wandb logging, and result aggregation.
    """
    
    def __init__(
        self,
        gnn_models: List[str],
        llm_models: List[str],
        datasets: List[str],
        explainers: List[str],
        seeds: List[int] = [0, 1, 2],
        results_dir: str = "./experiments/results",
        use_wandb: bool = False
    ):
        """
        Initialize benchmark runner.
        
        Args:
            gnn_models: List of GNN model names
            llm_models: List of LLM model names
            datasets: List of dataset names
            explainers: List of explainer names
            seeds: Random seeds for reproducibility
            results_dir: Directory to save results
            use_wandb: Whether to use wandb logging
        """
        self.gnn_models = gnn_models
        self.llm_models = llm_models
        self.datasets = datasets
        self.explainers = explainers
        self.seeds = seeds
        
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        self.use_wandb = use_wandb
        self.results = []
    
    def get_all_configs(self) -> List[Dict[str, Any]]:
        """
        Get all experiment configurations.
        
        Returns:
            List of configuration dictionaries
        """
        configs = []
        
        for gnn, llm, dataset, explainer, seed in itertools.product(
            self.gnn_models,
            self.llm_models,
            self.datasets,
            self.explainers,
            self.seeds
        ):
            configs.append({
                'gnn_model': gnn,
                'llm_model': llm,
                'dataset': dataset,
                'explainer': explainer,
                'seed': seed
            })
        
        return configs
    
    def run_single_experiment(
        self,
        config: Dict[str, Any],
        gnn_model,
        data,
        explainer,
        num_test_nodes: int = 100
    ) -> Dict[str, Any]:
        """
        Run a single experiment configuration.
        
        Args:
            config: Experiment configuration
            gnn_model: Trained GNN model
            data: Graph data
            explainer: Explainer instance
            num_test_nodes: Number of nodes to explain
            
        Returns:
            Dictionary with results
        """
        # Select test nodes
        test_indices = data.test_mask.nonzero(as_tuple=True)[0]
        test_indices = test_indices[:num_test_nodes].tolist()
        
        # Generate explanations
        explanations = []
        for node_idx in test_indices:
            try:
                expl = explainer.explain_node(node_idx)
                explanations.append(expl)
            except Exception as e:
                print(f"Error explaining node {node_idx}: {e}")
                continue
        
        # Evaluate
        if explanations:
            metrics = evaluate_all_metrics(
                model=gnn_model,
                data=data,
                explanations=explanations
            )
        else:
            metrics = {
                'fidelity_positive': {'mean': 0.0, 'std': 0.0},
                'fidelity_negative': {'mean': 0.0, 'std': 0.0},
                'sparsity': {'mean': 0.0, 'std': 0.0},
                'explanation_accuracy': {'mean': 0.0, 'std': 0.0}
            }
        
        result = {
            **config,
            'fidelity_positive_mean': metrics['fidelity_positive']['mean'],
            'fidelity_positive_std': metrics['fidelity_positive']['std'],
            'fidelity_negative_mean': metrics['fidelity_negative']['mean'],
            'fidelity_negative_std': metrics['fidelity_negative']['std'],
            'sparsity_mean': metrics['sparsity']['mean'],
            'sparsity_std': metrics['sparsity']['std'],
            'num_explanations': len(explanations),
            'timestamp': datetime.now().isoformat()
        }
        
        return result
    
    def add_result(self, result: Dict[str, Any]):
        """Add a single result."""
        self.results.append(result)
    
    def save_results(self, filename: str = "benchmark_results.csv"):
        """
        Save results to CSV.
        
        Args:
            filename: Output filename
        """
        df = pd.DataFrame(self.results)
        output_path = self.results_dir / filename
        df.to_csv(output_path, index=False)
        print(f"Results saved to {output_path}")
        return df
    
    def load_results(self, filename: str = "benchmark_results.csv") -> pd.DataFrame:
        """
        Load results from CSV.
        
        Args:
            filename: Input filename
            
        Returns:
            DataFrame with results
        """
        input_path = self.results_dir / filename
        df = pd.read_csv(input_path)
        self.results = df.to_dict('records')
        return df
    
    def aggregate_results(
        self,
        group_by: List[str] = None
    ) -> pd.DataFrame:
        """
        Aggregate results across seeds.
        
        Args:
            group_by: Columns to group by
            
        Returns:
            Aggregated DataFrame
        """
        if group_by is None:
            group_by = ['gnn_model', 'llm_model', 'dataset', 'explainer']
        
        df = pd.DataFrame(self.results)
        
        agg_funcs = {
            'fidelity_positive_mean': ['mean', 'std'],
            'fidelity_negative_mean': ['mean', 'std'],
            'sparsity_mean': ['mean', 'std'],
            'num_explanations': 'sum'
        }
        
        # Only aggregate columns that exist
        existing_cols = {k: v for k, v in agg_funcs.items() if k in df.columns}
        
        aggregated = df.groupby(group_by).agg(existing_cols)
        
        # Flatten column names
        aggregated.columns = [
            f"{col}_{agg}" if agg != 'mean' else col
            for col, agg in aggregated.columns
        ]
        
        return aggregated.reset_index()
    
    def get_summary_by_explainer(self) -> pd.DataFrame:
        """
        Get summary grouped by explainer.
        
        Returns:
            DataFrame with explainer summary
        """
        df = pd.DataFrame(self.results)
        
        summary = df.groupby('explainer').agg({
            'fidelity_positive_mean': ['mean', 'std'],
            'fidelity_negative_mean': ['mean', 'std'],
            'sparsity_mean': ['mean', 'std']
        }).round(4)
        
        return summary
    
    def get_summary_by_gnn(self) -> pd.DataFrame:
        """
        Get summary grouped by GNN model.
        
        Returns:
            DataFrame with GNN summary
        """
        df = pd.DataFrame(self.results)
        
        summary = df.groupby('gnn_model').agg({
            'fidelity_positive_mean': ['mean', 'std'],
            'fidelity_negative_mean': ['mean', 'std'],
            'sparsity_mean': ['mean', 'std']
        }).round(4)
        
        return summary
    
    def get_summary_by_dataset(self) -> pd.DataFrame:
        """
        Get summary grouped by dataset.
        
        Returns:
            DataFrame with dataset summary
        """
        df = pd.DataFrame(self.results)
        
        summary = df.groupby('dataset').agg({
            'fidelity_positive_mean': ['mean', 'std'],
            'fidelity_negative_mean': ['mean', 'std'],
            'sparsity_mean': ['mean', 'std']
        }).round(4)
        
        return summary
    
    def get_best_config(
        self,
        metric: str = 'fidelity_positive_mean',
        maximize: bool = True
    ) -> Dict[str, Any]:
        """
        Get the best configuration based on a metric.
        
        Args:
            metric: Metric to optimize
            maximize: Whether to maximize (True) or minimize (False)
            
        Returns:
            Best configuration dictionary
        """
        df = pd.DataFrame(self.results)
        
        if maximize:
            idx = df[metric].idxmax()
        else:
            idx = df[metric].idxmin()
        
        return df.loc[idx].to_dict()
    
    def compare_explainers(
        self,
        metric: str = 'fidelity_positive_mean'
    ) -> Dict[str, Any]:
        """
        Statistical comparison of explainers.
        
        Args:
            metric: Metric to compare
            
        Returns:
            Comparison results
        """
        df = pd.DataFrame(self.results)
        
        method_scores = {}
        for explainer in self.explainers:
            scores = df[df['explainer'] == explainer][metric].tolist()
            if scores:
                method_scores[explainer] = scores
        
        return compare_methods(method_scores)
    
    def to_latex(
        self,
        df: pd.DataFrame = None,
        caption: str = "Benchmark Results",
        label: str = "tab:benchmark"
    ) -> str:
        """
        Convert results to LaTeX table.
        
        Args:
            df: DataFrame to convert (uses aggregated results if None)
            caption: Table caption
            label: Table label
            
        Returns:
            LaTeX table string
        """
        if df is None:
            df = self.aggregate_results()
        
        latex = df.to_latex(
            index=False,
            float_format="%.3f",
            caption=caption,
            label=label
        )
        
        return latex
    
    def summary(self) -> str:
        """
        Get a text summary of results.
        
        Returns:
            Summary string
        """
        if not self.results:
            return "No results available"
        
        df = pd.DataFrame(self.results)
        
        summary = [
            "=" * 50,
            "BENCHMARK SUMMARY",
            "=" * 50,
            f"Total experiments: {len(self.results)}",
            f"GNN models: {', '.join(self.gnn_models)}",
            f"LLM models: {', '.join(self.llm_models)}",
            f"Datasets: {', '.join(self.datasets)}",
            f"Explainers: {', '.join(self.explainers)}",
            f"Seeds: {self.seeds}",
            "",
            "Best Fidelity+ configuration:",
            str(self.get_best_config('fidelity_positive_mean')),
            "",
            "Mean metrics by explainer:",
            str(self.get_summary_by_explainer()),
            "=" * 50
        ]
        
        return "\n".join(summary)
