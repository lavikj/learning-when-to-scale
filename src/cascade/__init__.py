"""
Adaptive LLM Cascade System

Routes queries across a pool of LLMs using:
- Ex-ante: Expected Reward Prediction (ERP) via linear probes
- Post-hoc: Semantic entropy from sampled answers

Based on:
- Dekoninck et al. (2025) - Cascade Routing
- Hasanaliyev et al. (2025) - Expected Reward Prediction
- Farquhar et al. (2024) - Semantic Entropy

Note: Heavy imports (torch, transformers, etc.) are deferred to avoid
loading them when the package is imported. Import specific modules directly.
"""

# Only import lightweight config module at package level
from .config import CascadeConfig, ModelConfig

# Defer heavy imports - users should import directly from submodules:
#   from cascade.data import TriviaQADataset
#   from cascade.erp import ERPPredictor
#   etc.

__all__ = [
    "CascadeConfig",
    "ModelConfig",
]

