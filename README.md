# GXLLM: Graph Neural Network + LLM Explainability

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive framework for evaluating **Graph Neural Network explainability** with **Large Language Model integration**. This project benchmarks various GNN explanation methods on citation networks using Sentence-BERT embeddings.

##  Key Results

| Explainer | Fidelity+ | Best Configuration |
|-----------|-----------|-------------------|
| **GNNExplainer** | **95.3%** | GraphSAGE + CORA |
| Attention | 85.2% | GraphSAGE + CORA |
| PGExplainer | 82.8% | GCN + CiteSeer |
| Random | 80.0% | - |

**Best Result:** 98% Fidelity+ with GraphSAGE + GNNExplainer on CORA

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  STAGE 1: Data Loading        → Citation Networks          │
│  STAGE 2: GNN Training        → GCN, GraphSAGE             │
│  STAGE 3: LLM Embedding       → Sentence-BERT (384-dim)    │
│  STAGE 4: Projector Training  → GNN ↔ LLM Alignment        │
│  STAGE 5: Explanation         → Subgraph + Natural Language│
└─────────────────────────────────────────────────────────────┘
```

##  Installation

```bash
# Clone the repository
git clone https://github.com/your-username/gxllm_explainability.git
cd gxllm_explainability

# Install dependencies
pip install -r requirements.txt
```

### Requirements
- Python 3.8+
- PyTorch 2.0+
- PyTorch Geometric
- Transformers (Hugging Face)
- Sentence-Transformers

##  Quick Start

### Run Full Benchmark
```bash
python scripts/run_benchmark.py --seeds 0 1 2 --num-test-nodes 50
```

### Run Demo
```bash
python scripts/demo.py --dataset cora --gnn gcn --explainer gnnexplainer
```

### Run Ablation Studies
```bash
python scripts/run_ablation.py
```

##  Datasets

| Dataset | Nodes | Edges | Features | Classes |
|---------|-------|-------|----------|---------|
| CORA | 2,708 | 10,556 | 1,433 | 7 |
| CiteSeer | 3,327 | 9,104 | 3,703 | 6 |
| PubMed | 19,717 | 88,648 | 500 | 3 |

##  Explainer Methods

- **GNNExplainer**: Gradient-based mask learning (best performance)
- **PGExplainer**: Parameterized edge predictor
- **Attention**: GAT attention weights as importance scores
- **Random**: Random node selection baseline

## Evaluation Metrics

- **Fidelity+** (Sufficiency): Does the explanation alone reproduce the prediction?
- **Fidelity-** (Necessity): Does removing the explanation change the prediction?
- **Sparsity**: How concise is the explanation?

##  Project Structure

```
gxllm_explainability/
├── src/
│   ├── data/              # Dataset loaders & text generators
│   ├── models/
│   │   ├── gnn/           # GCN, GAT, GraphSAGE, GIN
│   │   ├── llm/           # BERT, SciBERT, Sentence-BERT wrappers
│   │   ├── projector/     # MLP projector for alignment
│   │   └── explainers/    # GNNExplainer, PGExplainer, etc.
│   ├── training/          # Training scripts
│   └── evaluation/        # Metrics computation
├── scripts/
│   ├── run_benchmark.py   # Full benchmark execution
│   ├── run_ablation.py    # Ablation studies
│   └── demo.py            # Quick demo
├── config/
│   ├── config.yaml        # Main configuration
│   └── model_configs.yaml # Model hyperparameters
├── experiments/
│   ├── results/           # CSV results & reports
│   └── figures/           # Generated visualizations
└── docs/                  # Documentation & LaTeX files
```

##  Configuration

Edit `config/model_configs.yaml` to customize:
- GNN models (default: GCN, GraphSAGE)
- LLM model (default: Sentence-BERT)
- Training hyperparameters
- Explanation settings


