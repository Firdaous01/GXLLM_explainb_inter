#!/usr/bin/env python
"""
Run Single Experiment

Execute a single GXLLM experiment with specified configuration.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import random

from src.data import DatasetRegistry, DatasetLoader, TextGenerator
from src.models.gnn import GNNFactory
from src.models.llm import LLMFactory
from src.models.projector import ProjectorFactory
from src.models.explainers import ExplainerFactory
from src.training import Trainer
from src.evaluation import evaluate_all_metrics


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def main():
    parser = argparse.ArgumentParser(description='Run single GXLLM experiment')
    
    # Model arguments (optimized for explainability)
    parser.add_argument('--gnn', type=str, default='gcn',
                       choices=['gcn', 'gat', 'graphsage', 'gin'],
                       help='GNN model type (4 models optimized for explainability)')
    parser.add_argument('--llm', type=str, default='bert-base-uncased',
                       choices=['bert-base-uncased', 'scibert', 'sentence-bert'],
                       help='LLM model name (3 models optimized for explainability)')
    
    # Dataset arguments
    parser.add_argument('--dataset', type=str, default='cora',
                       choices=['cora', 'citeseer', 'pubmed'],
                       help='Dataset name (citation networks only)')
    
    # Explainer arguments
    parser.add_argument('--explainer', type=str, default='gxllm',
                       choices=['gxllm', 'gnnexplainer', 'pgexplainer', 
                               'random', 'attention', 'node_only'],
                       help='Explainer method')
    
    # Training arguments
    parser.add_argument('--gnn-epochs', type=int, default=200,
                       help='GNN training epochs')
    parser.add_argument('--projector-epochs', type=int, default=100,
                       help='Projector training epochs')
    parser.add_argument('--lr', type=float, default=0.01,
                       help='Learning rate')
    
    # Experiment arguments
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--num-test-nodes', type=int, default=100,
                       help='Number of test nodes to explain')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda/cpu)')
    
    # Output arguments
    parser.add_argument('--output-dir', type=str, 
                       default='./experiments/results',
                       help='Output directory')
    parser.add_argument('--save-model', action='store_true',
                       help='Save trained models')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("GXLLM Single Experiment")
    print("=" * 60)
    print(f"GNN: {args.gnn}")
    print(f"LLM: {args.llm}")
    print(f"Dataset: {args.dataset}")
    print(f"Explainer: {args.explainer}")
    print(f"Seed: {args.seed}")
    print("=" * 60)
    
    # Set seed
    set_seed(args.seed)
    
    # Device
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    print("\nLoading dataset...")
    loader = DatasetLoader(args.dataset)
    data = loader.get_full_data().to(device)
    print(f"Dataset: {loader.summary()}")
    
    # Create GNN model
    print("\nCreating GNN model...")
    gnn_model = GNNFactory.create(
        args.gnn,
        in_channels=loader.num_features,
        out_channels=loader.num_classes
    ).to(device)
    print(f"GNN: {gnn_model}")
    
    # Train GNN
    print("\nTraining GNN...")
    trainer = Trainer(
        config={'training': {'gnn': {'epochs': args.gnn_epochs, 'learning_rate': args.lr}}},
        experiment_name=f"{args.gnn}_{args.dataset}_{args.seed}"
    )
    gnn_history = trainer.train_gnn(gnn_model, data)
    print(f"GNN Test Accuracy: {gnn_history['final_test_acc']:.4f}")
    
    # Load LLM
    print("\nLoading LLM...")
    llm_wrapper = LLMFactory.create(args.llm, device=device)
    llm_wrapper.ensure_loaded()
    print(f"LLM: {llm_wrapper}")
    
    # Create text generator
    text_generator = TextGenerator.from_dataset_loader(loader)
    
    # Create projector
    print("\nCreating projector...")
    projector = ProjectorFactory.create(
        'mlp',
        gnn_dim=gnn_model.embedding_dim,
        llm_dim=llm_wrapper.embedding_dim
    ).to(device)
    
    # Train projector (if using GXLLM)
    if args.explainer == 'gxllm':
        print("\nTraining projector...")
        with torch.no_grad():
            gnn_embeddings = gnn_model.get_embeddings(data.x, data.edge_index)
        
        texts = text_generator.get_all_texts()
        text_embeddings = llm_wrapper.get_batch_embeddings(texts)
        
        trainer.train_projector(
            projector,
            gnn_embeddings.cpu(),
            text_embeddings.cpu(),
            data.y.cpu()
        )
    
    # Create explainer
    print(f"\nCreating {args.explainer} explainer...")
    if args.explainer == 'gxllm':
        explainer = ExplainerFactory.create_gxllm(
            model=gnn_model,
            data=data,
            projector=projector,
            llm_wrapper=llm_wrapper,
            text_generator=text_generator
        )
    else:
        explainer = ExplainerFactory.create(
            args.explainer,
            model=gnn_model,
            data=data
        )
    
    # Generate explanations
    print(f"\nGenerating explanations for {args.num_test_nodes} nodes...")
    test_indices = data.test_mask.nonzero(as_tuple=True)[0][:args.num_test_nodes]
    
    explanations = []
    for idx in test_indices:
        try:
            expl = explainer.explain_node(idx.item())
            explanations.append(expl)
        except Exception as e:
            print(f"Error explaining node {idx}: {e}")
    
    print(f"Generated {len(explanations)} explanations")
    
    # Evaluate
    print("\nEvaluating explanations...")
    metrics = evaluate_all_metrics(gnn_model, data, explanations)
    
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Fidelity+: {metrics['fidelity_positive']['mean']:.4f} ± {metrics['fidelity_positive']['std']:.4f}")
    print(f"Fidelity-: {metrics['fidelity_negative']['mean']:.4f} ± {metrics['fidelity_negative']['std']:.4f}")
    print(f"Sparsity: {metrics['sparsity']['mean']:.4f} ± {metrics['sparsity']['std']:.4f}")
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    result = {
        'gnn_model': args.gnn,
        'llm_model': args.llm,
        'dataset': args.dataset,
        'explainer': args.explainer,
        'seed': args.seed,
        'gnn_test_acc': gnn_history['final_test_acc'],
        'fidelity_positive_mean': metrics['fidelity_positive']['mean'],
        'fidelity_negative_mean': metrics['fidelity_negative']['mean'],
        'sparsity_mean': metrics['sparsity']['mean'],
        'num_explanations': len(explanations)
    }
    
    import json
    result_file = output_dir / f"result_{args.gnn}_{args.llm}_{args.dataset}_{args.explainer}_{args.seed}.json"
    with open(result_file, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nResults saved to {result_file}")
    
    return result


if __name__ == '__main__':
    main()
