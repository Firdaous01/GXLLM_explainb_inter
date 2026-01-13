#!/usr/bin/env python
"""
Quick Demo Script

Demonstrates the GXLLM benchmark on CORA dataset.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
print('Starting GXLLM Demo Experiment...')
print('=' * 50)

# Load data
from src.data import get_dataset
print('Loading CORA dataset...')
data = get_dataset('cora')
print(f'CORA loaded: {data.num_nodes} nodes, {data.edge_index.size(1)} edges')

# Create GNN
from src.models.gnn import GNNFactory
model = GNNFactory.create('gcn', in_channels=data.num_features, out_channels=7)
print(f'Created model: {model}')

# Quick training
from src.training import train_gnn
print('Training GNN (50 epochs)...')
history = train_gnn(model, data, epochs=50, patience=10, verbose=False)
test_acc = history["final_test_acc"]
print(f'Test Accuracy: {test_acc:.4f}')

# Generate explanations
from src.models.explainers import RandomExplainer
explainer = RandomExplainer(model, data, top_k_nodes=5)

print('Generating explanations for 5 test nodes...')
test_nodes = data.test_mask.nonzero(as_tuple=True)[0][:5]
for node_idx in test_nodes:
    expl = explainer.explain_node(node_idx.item())
    pred = expl.prediction
    fid = expl.fidelity_positive
    num_nodes = len(expl.explanation_nodes)
    print(f'  Node {node_idx.item()}: pred={pred}, fid+={fid:.2f}, nodes={num_nodes}')

print('=' * 50)
print('Demo completed successfully!')
