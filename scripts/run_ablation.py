#!/usr/bin/env python
"""
Run Ablation Studies

Ablation studies for GXLLM hyperparameters.
"""

import argparse
import sys
from pathlib import Path
import itertools

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pandas as pd
from tqdm import tqdm

from src.data import DatasetLoader, TextGenerator
from src.models.gnn import GNNFactory
from src.models.llm import LLMFactory
from src.models.projector import ProjectorFactory
from src.models.explainers import ExplainerFactory
from src.training import Trainer
from src.evaluation import evaluate_all_metrics
from src.visualization import plot_ablation_results


def main():
    parser = argparse.ArgumentParser(description='Run GXLLM ablation studies')
    
    parser.add_argument('--dataset', type=str, default='cora',
                       help='Dataset for ablation')
    parser.add_argument('--gnn', type=str, default='gcn',
                       help='GNN model')
    parser.add_argument('--llm', type=str, default='bert-base-uncased',
                       help='LLM model')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--num-test-nodes', type=int, default=50,
                       help='Number of test nodes')
    parser.add_argument('--output-dir', type=str,
                       default='./experiments/ablation',
                       help='Output directory')
    
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("GXLLM Ablation Studies")
    print("=" * 60)
    
    # Load dataset and train GNN once
    loader = DatasetLoader(args.dataset)
    data = loader.get_full_data().to(device)
    
    gnn_model = GNNFactory.create(
        args.gnn,
        in_channels=loader.num_features,
        out_channels=loader.num_classes
    ).to(device)
    
    trainer = Trainer()
    trainer.train_gnn(gnn_model, data)
    
    # Load LLM
    llm_wrapper = LLMFactory.create(args.llm, device=device)
    llm_wrapper.ensure_loaded()
    
    text_generator = TextGenerator.from_dataset_loader(loader)
    
    results = []
    
    # Ablation 1: Number of soft tokens
    print("\n--- Ablation: Number of Soft Tokens ---")
    soft_tokens_values = [1, 3, 5, 10]
    
    for num_tokens in tqdm(soft_tokens_values, desc="Soft tokens"):
        projector = ProjectorFactory.create(
            'mlp',
            gnn_dim=gnn_model.embedding_dim,
            llm_dim=llm_wrapper.embedding_dim,
            num_soft_tokens=num_tokens
        ).to(device)
        
        explainer = ExplainerFactory.create_gxllm(
            model=gnn_model,
            data=data,
            projector=projector,
            llm_wrapper=llm_wrapper,
            text_generator=text_generator
        )
        
        test_indices = data.test_mask.nonzero(as_tuple=True)[0][:args.num_test_nodes]
        explanations = [explainer.explain_node(idx.item()) for idx in test_indices]
        metrics = evaluate_all_metrics(gnn_model, data, explanations)
        
        results.append({
            'ablation': 'num_soft_tokens',
            'value': num_tokens,
            'fidelity_positive_mean': metrics['fidelity_positive']['mean'],
            'fidelity_negative_mean': metrics['fidelity_negative']['mean'],
            'sparsity_mean': metrics['sparsity']['mean']
        })
    
    # Ablation 2: Projector hidden dimension
    print("\n--- Ablation: Projector Hidden Dimension ---")
    hidden_dims_values = [256, 512, 1024]
    
    for hidden_dim in tqdm(hidden_dims_values, desc="Hidden dim"):
        projector = ProjectorFactory.create(
            'mlp',
            gnn_dim=gnn_model.embedding_dim,
            llm_dim=llm_wrapper.embedding_dim,
            hidden_dims=[hidden_dim, hidden_dim]
        ).to(device)
        
        explainer = ExplainerFactory.create_gxllm(
            model=gnn_model,
            data=data,
            projector=projector,
            llm_wrapper=llm_wrapper,
            text_generator=text_generator
        )
        
        test_indices = data.test_mask.nonzero(as_tuple=True)[0][:args.num_test_nodes]
        explanations = [explainer.explain_node(idx.item()) for idx in test_indices]
        metrics = evaluate_all_metrics(gnn_model, data, explanations)
        
        results.append({
            'ablation': 'hidden_dim',
            'value': hidden_dim,
            'fidelity_positive_mean': metrics['fidelity_positive']['mean'],
            'fidelity_negative_mean': metrics['fidelity_negative']['mean'],
            'sparsity_mean': metrics['sparsity']['mean']
        })
    
    # Ablation 3: Top-k nodes
    print("\n--- Ablation: Top-K Nodes ---")
    top_k_values = [5, 10, 15, 20]
    
    projector = ProjectorFactory.create(
        'mlp',
        gnn_dim=gnn_model.embedding_dim,
        llm_dim=llm_wrapper.embedding_dim
    ).to(device)
    
    for top_k in tqdm(top_k_values, desc="Top-K"):
        explainer = ExplainerFactory.create_gxllm(
            model=gnn_model,
            data=data,
            projector=projector,
            llm_wrapper=llm_wrapper,
            text_generator=text_generator,
            top_k_nodes=top_k
        )
        
        test_indices = data.test_mask.nonzero(as_tuple=True)[0][:args.num_test_nodes]
        explanations = [explainer.explain_node(idx.item()) for idx in test_indices]
        metrics = evaluate_all_metrics(gnn_model, data, explanations)
        
        results.append({
            'ablation': 'top_k_nodes',
            'value': top_k,
            'fidelity_positive_mean': metrics['fidelity_positive']['mean'],
            'fidelity_negative_mean': metrics['fidelity_negative']['mean'],
            'sparsity_mean': metrics['sparsity']['mean']
        })
    
    # Ablation 4: Number of hops
    print("\n--- Ablation: Number of Hops ---")
    num_hops_values = [1, 2, 3]
    
    for num_hops in tqdm(num_hops_values, desc="Num hops"):
        explainer = ExplainerFactory.create_gxllm(
            model=gnn_model,
            data=data,
            projector=projector,
            llm_wrapper=llm_wrapper,
            text_generator=text_generator,
            num_hops=num_hops
        )
        
        test_indices = data.test_mask.nonzero(as_tuple=True)[0][:args.num_test_nodes]
        explanations = [explainer.explain_node(idx.item()) for idx in test_indices]
        metrics = evaluate_all_metrics(gnn_model, data, explanations)
        
        results.append({
            'ablation': 'num_hops',
            'value': num_hops,
            'fidelity_positive_mean': metrics['fidelity_positive']['mean'],
            'fidelity_negative_mean': metrics['fidelity_negative']['mean'],
            'sparsity_mean': metrics['sparsity']['mean']
        })
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv(output_dir / 'ablation_results.csv', index=False)
    
    # Generate plots
    for ablation_type in df['ablation'].unique():
        ablation_df = df[df['ablation'] == ablation_type]
        plot_ablation_results(
            ablation_df.rename(columns={'value': ablation_type}),
            variable=ablation_type,
            save_path=str(output_dir / f'ablation_{ablation_type}.png')
        )
    
    print("\n" + "=" * 60)
    print("ABLATION RESULTS")
    print("=" * 60)
    print(df.to_string(index=False))
    print(f"\nResults saved to: {output_dir}")


if __name__ == '__main__':
    main()
