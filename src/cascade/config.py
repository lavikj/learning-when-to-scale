"""Configuration for the adaptive cascade system."""

from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for a single LLM in the cascade."""
    name: str  # HuggingFace model name
    short_name: str  # Display name
    cost_per_1k_tokens: float  # Estimated cost in USD
    max_new_tokens: int = 64
    
    # Model-specific settings
    is_chat_model: bool = True
    requires_gpu: bool = True
    

# Default model pool: Llama 3.x family (1B, 3B, 8B)
LLAMA_3_MODELS = [
    ModelConfig(
        name="meta-llama/Llama-3.2-1B-Instruct",
        short_name="llama-3.2-1b",
        cost_per_1k_tokens=0.0001,  # Cheapest
        max_new_tokens=64,
    ),
    ModelConfig(
        name="meta-llama/Llama-3.2-3B-Instruct",
        short_name="llama-3.2-3b",
        cost_per_1k_tokens=0.0003,  # Medium
        max_new_tokens=64,
    ),
    ModelConfig(
        name="meta-llama/Llama-3.1-8B-Instruct",
        short_name="llama-3.1-8b",
        cost_per_1k_tokens=0.001,  # Most expensive
        max_new_tokens=64,
    ),
]


@dataclass
class CascadeConfig:
    """Global configuration for cascade experiments."""
    
    # Model pool
    models: List[ModelConfig] = field(default_factory=lambda: LLAMA_3_MODELS)
    
    # Data settings
    dataset_name: str = "trivia_qa"
    num_samples: int = 500
    num_few_shot: int = 5
    random_seed: int = 42
    train_split: float = 0.6  # 60% train, 40% test
    
    # Inference settings
    num_generations: int = 5  # For semantic entropy
    temperature_greedy: float = 0.1
    temperature_sample: float = 0.7
    
    # ERP settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    
    # Semantic entropy settings
    entailment_model: str = "microsoft/deberta-v2-xlarge-mnli"
    strict_entailment: bool = False  # Use lax entailment by default
    
    # Cascade routing settings
    max_expected_cost: float = 0.0005  # Budget per query
    force_order: bool = True  # Query models in cost order
    
    # Paths
    data_dir: Path = field(default_factory=lambda: Path("data"))
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    cache_dir: Path = field(default_factory=lambda: Path("cache"))
    
    def __post_init__(self):
        """Create directories if they don't exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    @property
    def model_names(self) -> List[str]:
        """Return list of model HuggingFace names."""
        return [m.name for m in self.models]
    
    @property
    def model_short_names(self) -> List[str]:
        """Return list of model display names."""
        return [m.short_name for m in self.models]


# Global default config
DEFAULT_CONFIG = CascadeConfig()

