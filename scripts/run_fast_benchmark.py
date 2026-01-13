#!/usr/bin/env python
"""
Run GNN-Only Benchmark (Fast)

Runs benchmark without LLM components for faster execution.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pandas as pd
from datetime import datetime
from tqdm import tqdm

from src.data import get_dataset
from src.models.gnn import GNNFactory
from src.models.explainers import RandomExplainer, NodeOnlyExplainer, AttentionExplainer
from src.training import train_gnn
from src.evaluation import evaluate_all_metrics

print("=" * 70)
print("GXLLM Fast Benchmark (GNN-Only)")
print("=" * 70)

# Configuration - Optimized for explainability research
gnns = ['gcn', 'gat', 'graphsage', 'gin']  # 4 GNNs
datasets = ['cora', 'citeseer', 'pubmed']   # 3 citation networks
explainers = ['random', 'attention', 'node_only']
seeds = [0, 1]
num_test_nodes = 30

print(f"GNNs: {gnns}")
print(f"Datasets: {datasets}")
print(f"Explainers: {explainers}")
print(f"Seeds: {seeds}")
total = len(gnns) * len(datasets) * len(explainers) * len(seeds)
print(f"Total experiments: {total}")
print("=" * 70)

results = []
gnn_cache = {}

# Run experiments
for ds_name in datasets:
    print(f"\nLoading {ds_name}...")
    data = get_dataset(ds_name)
    
    for gnn_name in gnns:
        for seed in seeds:
            # Set seed
            torch.manual_seed(seed)
            
            # Train or retrieve GNN
            cache_key = f"{gnn_name}_{ds_name}_{seed}"
            if cache_key not in gnn_cache:
                model = GNNFactory.create(gnn_name, in_channels=data.num_features, 
                                          out_channels=data.y.max().item()+1)
                print(f"  Training {gnn_name} on {ds_name} (seed={seed})...")
                history = train_gnn(model, data, epochs=100, patience=20, verbose=False)
                gnn_cache[cache_key] = (model, history['final_test_acc'])
            
            model, test_acc = gnn_cache[cache_key]
            
            for exp_name in explainers:
                # Create explainer
                if exp_name == 'random':
                    explainer = RandomExplainer(model, data, top_k_nodes=10)
                elif exp_name == 'attention':
                    explainer = AttentionExplainer(model, data, top_k_nodes=10)
                else:
                    explainer = NodeOnlyExplainer(model, data)
                
                # Generate explanations
                test_indices = data.test_mask.nonzero(as_tuple=True)[0][:num_test_nodes]
                explanations = []
                for idx in test_indices:
                    try:
                        expl = explainer.explain_node(idx.item())
                        explanations.append(expl)
                    except:
                        pass
                
                # Evaluate
                if explanations:
                    metrics = evaluate_all_metrics(model, data, explanations)
                    fid_pos = metrics['fidelity_positive']['mean']
                    fid_neg = metrics['fidelity_negative']['mean']
                    sparsity = metrics['sparsity']['mean']
                else:
                    fid_pos = fid_neg = sparsity = 0.0
                
                results.append({
                    'gnn_model': gnn_name,
                    'dataset': ds_name,
                    'explainer': exp_name,
                    'seed': seed,
                    'test_acc': test_acc,
                    'fidelity_positive': fid_pos,
                    'fidelity_negative': fid_neg,
                    'sparsity': sparsity,
                    'num_explanations': len(explanations)
                })
                
                print(f"    {exp_name}: fid+={fid_pos:.3f}, fid-={fid_neg:.3f}, sparsity={sparsity:.3f}")

# Save results
output_dir = Path('./experiments/results')
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(results)
df.to_csv(output_dir / 'fast_benchmark_results.csv', index=False)

# Summary
print("\n" + "=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)

print("\n--- By Explainer ---")
expl_summary = df.groupby('explainer').agg({
    'fidelity_positive': ['mean', 'std'],
    'fidelity_negative': ['mean', 'std'],
    'sparsity': ['mean', 'std']
}).round(4)
print(expl_summary)

print("\n--- By GNN ---")
gnn_summary = df.groupby('gnn_model').agg({
    'test_acc': 'mean',
    'fidelity_positive': 'mean'
}).round(4)
print(gnn_summary)

print("\n--- By Dataset ---")
ds_summary = df.groupby('dataset').agg({
    'test_acc': 'mean',
    'fidelity_positive': 'mean'
}).round(4)
print(ds_summary)

print("\n" + "=" * 70)
print(f"Results saved to: {output_dir / 'fast_benchmark_results.csv'}")
print("Benchmark complete!")
