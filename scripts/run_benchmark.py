#!/usr/bin/env python
"""
Run Full Benchmark

Execute complete benchmark across all configurations.
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pandas as pd
from tqdm import tqdm

from src.data import DatasetRegistry, DatasetLoader, TextGenerator
from src.models.gnn import GNNFactory
from src.models.llm import LLMFactory
from src.models.projector import ProjectorFactory
from src.models.explainers import ExplainerFactory
from src.training import Trainer
from src.evaluation import BenchmarkRunner, evaluate_all_metrics
from src.visualization import (
    plot_explainer_comparison_bars,
    plot_fidelity_sparsity_tradeoff,
    plot_model_comparison_heatmap,
    generate_latex_tables,
    generate_report
)


def main():
    parser = argparse.ArgumentParser(description='Run full GXLLM benchmark')
    
    # Configuration
    parser.add_argument('--gnns', nargs='+',
                       default=['gcn', 'graphsage'],
                       help='GNN models to benchmark (optimized for explainability)')
    parser.add_argument('--llms', nargs='+',
                       default=['sentence-bert'],
                       help='LLM models to benchmark (optimized for explainability)')
    parser.add_argument('--datasets', nargs='+',
                       default=['cora', 'citeseer', 'pubmed'],
                       help='Datasets to benchmark')
    parser.add_argument('--explainers', nargs='+',
                       default=['gxllm', 'gnnexplainer', 'pgexplainer', 
                               'random', 'attention'],
                       help='Explainers to benchmark')
    parser.add_argument('--seeds', nargs='+', type=int,
                       default=[0, 1, 2],
                       help='Random seeds')
    
    # Experiment settings
    parser.add_argument('--num-test-nodes', type=int, default=50,
                       help='Number of test nodes per experiment')
    parser.add_argument('--gnn-epochs', type=int, default=200,
                       help='GNN training epochs')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda/cpu)')
    
    # Output
    parser.add_argument('--output-dir', type=str,
                       default='./experiments/results',
                       help='Output directory')
    parser.add_argument('--figures-dir', type=str,
                       default='./experiments/figures',
                       help='Figures directory')
    
    args = parser.parse_args()
    
    # Setup
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = Path(args.output_dir)
    figures_dir = Path(args.figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("GXLLM Full Benchmark")
    print("=" * 70)
    print(f"GNNs: {args.gnns}")
    print(f"LLMs: {args.llms}")
    print(f"Datasets: {args.datasets}")
    print(f"Explainers: {args.explainers}")
    print(f"Seeds: {args.seeds}")
    print(f"Total configurations: {len(args.gnns) * len(args.llms) * len(args.datasets) * len(args.explainers) * len(args.seeds)}")
    print("=" * 70)
    
    # Initialize benchmark runner
    runner = BenchmarkRunner(
        gnn_models=args.gnns,
        llm_models=args.llms,
        datasets=args.datasets,
        explainers=args.explainers,
        seeds=args.seeds,
        results_dir=str(output_dir)
    )
    
    # Cache for trained models
    gnn_cache = {}
    llm_cache = {}
    
    # Run experiments
    configs = runner.get_all_configs()
    
    for config in tqdm(configs, desc="Running experiments"):
        gnn_name = config['gnn_model']
        llm_name = config['llm_model']
        dataset_name = config['dataset']
        explainer_name = config['explainer']
        seed = config['seed']
        
        try:
            # Set seed
            torch.manual_seed(seed)
            
            # Load dataset
            loader = DatasetLoader(dataset_name)
            data = loader.get_full_data().to(device)
            
            # Get or train GNN
            gnn_key = f"{gnn_name}_{dataset_name}_{seed}"
            if gnn_key not in gnn_cache:
                gnn_model = GNNFactory.create(
                    gnn_name,
                    in_channels=loader.num_features,
                    out_channels=loader.num_classes
                ).to(device)
                
                trainer = Trainer(experiment_name=gnn_key)
                trainer.train_gnn(gnn_model, data)
                gnn_cache[gnn_key] = gnn_model
            else:
                gnn_model = gnn_cache[gnn_key]
            
            # Get or load LLM
            if llm_name not in llm_cache:
                llm_wrapper = LLMFactory.create(llm_name, device=device)
                llm_wrapper.ensure_loaded()
                llm_cache[llm_name] = llm_wrapper
            else:
                llm_wrapper = llm_cache[llm_name]
            
            # Create text generator
            text_generator = TextGenerator.from_dataset_loader(loader)
            
            # Create explainer
            if explainer_name == 'gxllm':
                projector = ProjectorFactory.create(
                    'mlp',
                    gnn_dim=gnn_model.embedding_dim,
                    llm_dim=llm_wrapper.embedding_dim
                ).to(device)
                
                explainer = ExplainerFactory.create_gxllm(
                    model=gnn_model,
                    data=data,
                    projector=projector,
                    llm_wrapper=llm_wrapper,
                    text_generator=text_generator
                )
            else:
                explainer = ExplainerFactory.create(
                    explainer_name,
                    model=gnn_model,
                    data=data
                )
            
            # Run experiment
            result = runner.run_single_experiment(
                config=config,
                gnn_model=gnn_model,
                data=data,
                explainer=explainer,
                num_test_nodes=args.num_test_nodes
            )
            
            runner.add_result(result)
            
        except Exception as e:
            print(f"Error in config {config}: {e}")
            continue
        
        # Save intermediate results
        if len(runner.results) % 10 == 0:
            runner.save_results('benchmark_results_temp.csv')
    
    # Save final results
    print("\nSaving results...")
    df = runner.save_results('benchmark_results.csv')
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    plot_explainer_comparison_bars(
        df,
        save_path=str(figures_dir / 'explainer_comparison.png')
    )
    
    plot_fidelity_sparsity_tradeoff(
        df,
        save_path=str(figures_dir / 'fidelity_sparsity.png')
    )
    
    if len(args.gnns) > 1 and len(args.llms) > 1:
        plot_model_comparison_heatmap(
            df,
            save_path=str(figures_dir / 'model_heatmap.png')
        )
    
    # Generate LaTeX tables
    print("\nGenerating LaTeX tables...")
    generate_latex_tables(df, save_dir=str(output_dir / 'tables'))
    
    # Generate report
    print("\nGenerating report...")
    generate_report(
        df,
        figures_dir=str(figures_dir),
        output_path=str(output_dir / 'benchmark_report.md')
    )
    
    # Print summary
    print("\n" + runner.summary())
    
    print("\nBenchmark complete!")
    print(f"Results saved to: {output_dir}")
    print(f"Figures saved to: {figures_dir}")


if __name__ == '__main__':
    main()
