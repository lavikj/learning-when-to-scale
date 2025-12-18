"""
Cost Computer for cascade routing.

Estimates the cost of running each model based on token counts.
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, TYPE_CHECKING

import numpy as np

# Add cascade-routing to path
CASCADE_ROUTING_PATH = Path(__file__).parent.parent.parent / "related-works" / "cascade-routing" / "src"
sys.path.insert(0, str(CASCADE_ROUTING_PATH))

# Import directly to avoid langchain dependency
from selection.cost_computer import BaseCostComputer

if TYPE_CHECKING:
    from .config import ModelConfig


class TokenCostComputer(BaseCostComputer):
    """
    Estimates cost based on token counts and per-model pricing.
    
    Cost = (input_tokens + output_tokens) * cost_per_1k_tokens / 1000
    """
    
    def __init__(
        self,
        model_configs: List,  # List[ModelConfig]
        default_input_tokens: int = 100,
        default_output_tokens: int = 30,
    ):
        """
        Initialize token cost computer.
        
        Args:
            model_configs: List of model configurations with pricing
            default_input_tokens: Default input tokens if not available
            default_output_tokens: Default output tokens if not available
        """
        super().__init__()
        self.model_configs = {m.short_name: m for m in model_configs}
        self.model_names = [m.short_name for m in model_configs]
        self.default_input_tokens = default_input_tokens
        self.default_output_tokens = default_output_tokens
    
    def predict(
        self,
        questions: List[str],
        model_answers: List[List[Optional[Dict]]],
    ) -> np.ndarray:
        """
        Predict cost for each model on each question.
        
        Args:
            questions: List of question strings
            model_answers: model_answers[i][j] = response dict for question i, model j
        
        Returns:
            costs: Array of shape (n_questions, n_models)
        """
        n_questions = len(questions)
        n_models = len(self.model_names)
        
        costs = np.zeros((n_questions, n_models))
        
        for i in range(n_questions):
            for j, model_name in enumerate(self.model_names):
                config = self.model_configs[model_name]
                answer_info = model_answers[i][j] if model_answers[i] else None
                
                if answer_info is not None:
                    # Use actual token counts
                    input_tokens = answer_info.get("input_tokens", self.default_input_tokens)
                    output_tokens = answer_info.get("output_tokens", self.default_output_tokens)
                else:
                    # Use estimates
                    input_tokens = self.default_input_tokens
                    output_tokens = self.default_output_tokens
                
                total_tokens = input_tokens + output_tokens
                cost = total_tokens * config.cost_per_1k_tokens / 1000
                
                costs[i, j] = cost
        
        return costs


class ConstantCostComputer(BaseCostComputer):
    """
    Simple cost computer with fixed costs per model.
    
    Useful for testing when token counts aren't available.
    """
    
    def __init__(
        self,
        model_costs: Dict[str, float],
        model_names: List[str],
    ):
        """
        Initialize constant cost computer.
        
        Args:
            model_costs: Dict mapping model name to cost
            model_names: List of model names in order
        """
        super().__init__()
        self.model_costs = model_costs
        self.model_names = model_names
    
    def predict(
        self,
        questions: List[str],
        model_answers: List[List[Optional[Dict]]],
    ) -> np.ndarray:
        """Return fixed costs for each model."""
        n_questions = len(questions)
        n_models = len(self.model_names)
        
        costs = np.zeros((n_questions, n_models))
        for i in range(n_questions):
            for j, name in enumerate(self.model_names):
                costs[i, j] = self.model_costs[name]
        
        return costs

