# GXLLM Explainability Benchmark
# Main package initialization

__version__ = "1.0.0"
__author__ = "GXLLM Research Team"

from pathlib import Path

# Package root directory
PACKAGE_ROOT = Path(__file__).parent.parent
CONFIG_DIR = PACKAGE_ROOT / "config"
DATA_DIR = PACKAGE_ROOT / "data"
EXPERIMENTS_DIR = PACKAGE_ROOT / "experiments"
