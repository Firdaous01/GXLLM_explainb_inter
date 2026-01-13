#!/usr/bin/env python
"""
Run Fast Ablation Studies

Ablation studies for GNN-based explainers.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pandas as pd
from tqdm import tqdm

from src.data import get_dataset
from src.models.gnn import GNNFactory
from src.models.explainers import RandomExplainer
from src.training import train_gnn
from src.evaluation import evaluate_all_metrics

print("=" * 60)
print("GXLLM Ablation Studies")
print("=" * 60)

# Setup
data = get_dataset('cora')
model = GNNFactory.create('gcn', in_channels=data.num_features, out_channels=7)
train_gnn(model, data, epochs=100, patience=20, verbose=False)
print("Base model trained on CORA")

results = []
num_test_nodes = 50
test_indices = data.test_mask.nonzero(as_tuple=True)[0][:num_test_nodes]

# Ablation 1: Top-K nodes
print("\n--- Ablation: Top-K Nodes ---")
for top_k in [3, 5, 10, 15, 20]:
    explainer = RandomExplainer(model, data, top_k_nodes=top_k)
    explanations = [explainer.explain_node(idx.item()) for idx in test_indices]
    metrics = evaluate_all_metrics(model, data, explanations)
    
    results.append({
        'ablation': 'top_k_nodes',
        'value': top_k,
        'fidelity_positive': metrics['fidelity_positive']['mean'],
        'fidelity_negative': metrics['fidelity_negative']['mean'],
        'sparsity': metrics['sparsity']['mean']
    })
    print(f"  top_k={top_k}: fid+={metrics['fidelity_positive']['mean']:.3f}")

# Ablation 2: Number of hops
print("\n--- Ablation: Number of Hops ---")
for num_hops in [1, 2, 3]:
    explainer = RandomExplainer(model, data, num_hops=num_hops, top_k_nodes=10)
    explanations = [explainer.explain_node(idx.item()) for idx in test_indices]
    metrics = evaluate_all_metrics(model, data, explanations)
    
    results.append({
        'ablation': 'num_hops',
        'value': num_hops,
        'fidelity_positive': metrics['fidelity_positive']['mean'],
        'fidelity_negative': metrics['fidelity_negative']['mean'],
        'sparsity': metrics['sparsity']['mean']
    })
    print(f"  num_hops={num_hops}: fid+={metrics['fidelity_positive']['mean']:.3f}")

# Ablation 3: GNN architecture
print("\n--- Ablation: GNN Architecture ---")
for gnn_name in ['gcn', 'gat', 'graphsage', 'gin', 'appnp']:
    m = GNNFactory.create(gnn_name, in_channels=data.num_features, out_channels=7)
    train_gnn(m, data, epochs=100, patience=20, verbose=False)
    
    explainer = RandomExplainer(m, data, top_k_nodes=10)
    explanations = [explainer.explain_node(idx.item()) for idx in test_indices]
    metrics = evaluate_all_metrics(m, data, explanations)
    
    results.append({
        'ablation': 'gnn_architecture',
        'value': gnn_name,
        'fidelity_positive': metrics['fidelity_positive']['mean'],
        'fidelity_negative': metrics['fidelity_negative']['mean'],
        'sparsity': metrics['sparsity']['mean']
    })
    print(f"  {gnn_name}: fid+={metrics['fidelity_positive']['mean']:.3f}")

# Save
output_dir = Path('./experiments/ablation')
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(results)
df.to_csv(output_dir / 'ablation_results.csv', index=False)

print("\n" + "=" * 60)
print("ABLATION RESULTS")
print("=" * 60)
print(df.to_string(index=False))
print(f"\nResults saved to: {output_dir / 'ablation_results.csv'}")
