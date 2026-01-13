#!/usr/bin/env python
"""
Quick Demo Benchmark - CORA Only
Shows model comparison metrics quickly
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pandas as pd
from datetime import datetime

from src.data import get_dataset
from src.models.gnn import GNNFactory
from src.models.explainers import RandomExplainer, NodeOnlyExplainer, AttentionExplainer
from src.training import train_gnn
from src.evaluation import evaluate_all_metrics

print("=" * 70)
print("GXLLM Quick Demo - CORA Dataset Only")
print("=" * 70)

# Configuration - Just CORA with 4 GNNs
gnns = ['gcn', 'gat', 'graphsage', 'gin']
dataset_name = 'cora'
explainers = ['random', 'attention', 'node_only']
seed = 0
num_test_nodes = 20  # Reduced for speed

print(f"GNNs: {gnns}")
print(f"Dataset: {dataset_name}")
print(f"Explainers: {explainers}")
print(f"Seed: {seed}")
total = len(gnns) * len(explainers)
print(f"Total experiments: {total}")
print("=" * 70)

results = []

# Load dataset once
print(f"\nLoading {dataset_name}...")
data = get_dataset(dataset_name)
print(f"Nodes: {data.num_nodes}, Edges: {data.num_edges}, Classes: {data.y.max().item()+1}")

# Train all GNNs
trained_models = {}
torch.manual_seed(seed)

for gnn_name in gnns:
    print(f"\n{'='*60}")
    print(f"Training {gnn_name.upper()}...")
    print('='*60)

    model = GNNFactory.create(gnn_name,
                              in_channels=data.num_features,
                              out_channels=data.y.max().item()+1)

    history = train_gnn(model, data, epochs=100, patience=20, verbose=True)
    test_acc = history['final_test_acc']
    test_f1 = history.get('final_test_f1', 0.0)

    trained_models[gnn_name] = (model, test_acc, test_f1)
    print(f"\n{gnn_name.upper()} Results:")
    print(f"  Test Accuracy: {test_acc:.4f}")
    print(f"  Test F1: {test_f1:.4f}")

# Test explainers
print(f"\n{'='*60}")
print("Generating Explanations and Computing Metrics")
print('='*60)

test_indices = data.test_mask.nonzero(as_tuple=True)[0][:num_test_nodes]

for gnn_name in gnns:
    model, test_acc, test_f1 = trained_models[gnn_name]

    for exp_name in explainers:
        print(f"\n{gnn_name.upper()} + {exp_name}...")

        # Create explainer
        if exp_name == 'random':
            explainer = RandomExplainer(model, data, top_k_nodes=10)
        elif exp_name == 'attention':
            explainer = AttentionExplainer(model, data, top_k_nodes=10)
        else:
            explainer = NodeOnlyExplainer(model, data)

        # Generate explanations
        explanations = []
        for idx in test_indices:
            try:
                expl = explainer.explain_node(idx.item())
                explanations.append(expl)
            except Exception as e:
                print(f"  Warning: Failed to explain node {idx}: {e}")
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
            'gnn_model': gnn_name.upper(),
            'explainer': exp_name,
            'test_acc': test_acc,
            'test_f1': test_f1,
            'fidelity_positive': fid_pos,
            'fidelity_negative': fid_neg,
            'sparsity': sparsity,
            'num_explanations': len(explanations)
        })

        print(f"  Fidelity+: {fid_pos:.4f}")
        print(f"  Fidelity-: {fid_neg:.4f}")
        print(f"  Sparsity: {sparsity:.4f}")

# Save results
output_dir = Path('./experiments/results')
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.DataFrame(results)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_file = output_dir / f'quick_demo_results_{timestamp}.csv'
df.to_csv(csv_file, index=False)

# Display summary
print("\n" + "=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)

print("\n--- GNN Model Performance ---")
gnn_perf = df.groupby('gnn_model').agg({
    'test_acc': 'mean',
    'test_f1': 'mean',
    'fidelity_positive': 'mean'
}).round(4)
print(gnn_perf)

print("\n--- Explainer Comparison ---")
expl_comp = df.groupby('explainer').agg({
    'fidelity_positive': ['mean', 'std'],
    'fidelity_negative': ['mean', 'std'],
    'sparsity': ['mean', 'std']
}).round(4)
print(expl_comp)

print("\n--- Full Results Table ---")
print(df.to_string(index=False))

print("\n" + "=" * 70)
print(f"Results saved to: {csv_file}")
print("Demo complete!")
print("=" * 70)
