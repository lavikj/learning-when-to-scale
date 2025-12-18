"""
Quality Computer implementations for cascade routing.

These classes integrate ERP and semantic entropy with the cascade-routing
framework from Dekoninck et al. (2025).
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, TYPE_CHECKING

import numpy as np

# Add cascade-routing to path and import only what we need
CASCADE_ROUTING_PATH = Path(__file__).parent.parent.parent / "related-works" / "cascade-routing" / "src"
sys.path.insert(0, str(CASCADE_ROUTING_PATH))

# Import directly from source files to avoid langchain dependency in __init__.py
from selection.quality_computer import BaseQualityComputer

if TYPE_CHECKING:
    from .erp import ERPPredictor
    from .semantic_entropy import SemanticEntropyComputer


class ERPQualityComputer(BaseQualityComputer):
    """
    Quality computer using Expected Reward Prediction.
    
    - Before a model runs: Returns ERP prediction (linear probe on embeddings)
    - After a model runs: Returns actual observed accuracy
    """
    
    def __init__(
        self,
        erp_predictor,  # ERPPredictor
        model_names: List[str],
        n_samples: int = 100,
    ):
        """
        Initialize ERP quality computer.
        
        Args:
            erp_predictor: Trained ERP predictor
            model_names: List of model names in order
            n_samples: Samples for supermodel quality estimation
        """
        super().__init__(n_samples=n_samples)
        self.erp_predictor = erp_predictor
        self.model_names = model_names
    
    def predict(
        self,
        questions: List[str],
        model_answers: List[List[Optional[Dict]]],
    ) -> Tuple[np.ndarray, List[Optional[np.ndarray]]]:
        """
        Predict quality for each model on each question.
        
        Args:
            questions: List of question strings
            model_answers: model_answers[i][j] = response dict for question i, model j
                          (None if model hasn't run yet)
        
        Returns:
            qualities: Array of shape (n_questions, n_models)
            sigma_qualities: List of covariance matrices (or None)
        """
        n_questions = len(questions)
        n_models = len(self.model_names)
        
        # Get ERP predictions for all questions
        erp_preds = self.erp_predictor.predict(questions, self.model_names)
        
        qualities = np.zeros((n_questions, n_models))
        
        for i, q in enumerate(questions):
            for j, model_name in enumerate(self.model_names):
                answer_info = model_answers[i][j] if model_answers[i] else None
                
                if answer_info is not None:
                    # Model has already run - use actual accuracy
                    qualities[i, j] = answer_info.get("accuracy", 0.0)
                else:
                    # Model hasn't run - use ERP prediction
                    qualities[i, j] = erp_preds[model_name][i]
        
        # Use default covariance prediction
        sigma_qualities = self.predict_covariances(questions, model_answers)
        
        return qualities, sigma_qualities


class SemanticEntropyQualityComputer(BaseQualityComputer):
    """
    Quality computer using semantic entropy as post-hoc signal.
    
    - Before a model runs: Returns prior (e.g., average quality)
    - After a model runs: Returns confidence (1 - normalized_entropy)
    """
    
    def __init__(
        self,
        semantic_entropy_computer,  # SemanticEntropyComputer
        model_names: List[str],
        prior_qualities: Optional[Dict[str, float]] = None,
        n_samples: int = 100,
    ):
        """
        Initialize semantic entropy quality computer.
        
        Args:
            semantic_entropy_computer: Semantic entropy computer
            model_names: List of model names in order
            prior_qualities: Default quality for models that haven't run
            n_samples: Samples for supermodel quality estimation
        """
        super().__init__(n_samples=n_samples)
        self.se_computer = semantic_entropy_computer
        self.model_names = model_names
        
        # Default priors based on model order (larger = better)
        if prior_qualities is None:
            prior_qualities = {
                name: 0.3 + 0.2 * i  # 0.3, 0.5, 0.7 for 3 models
                for i, name in enumerate(model_names)
            }
        self.prior_qualities = prior_qualities
    
    def predict(
        self,
        questions: List[str],
        model_answers: List[List[Optional[Dict]]],
    ) -> Tuple[np.ndarray, List[Optional[np.ndarray]]]:
        """
        Predict quality using semantic entropy.
        
        For models that have run, quality = confidence from semantic entropy.
        For models that haven't run, quality = prior.
        """
        n_questions = len(questions)
        n_models = len(self.model_names)
        
        qualities = np.zeros((n_questions, n_models))
        
        for i in range(n_questions):
            for j, model_name in enumerate(self.model_names):
                answer_info = model_answers[i][j] if model_answers[i] else None
                
                if answer_info is not None and "samples" in answer_info:
                    # Model has run - compute confidence from semantic entropy
                    samples = answer_info["samples"]
                    if samples:
                        confidence = self.se_computer.compute_confidence(samples)
                        qualities[i, j] = confidence
                    else:
                        qualities[i, j] = self.prior_qualities[model_name]
                else:
                    # Model hasn't run - use prior
                    qualities[i, j] = self.prior_qualities[model_name]
        
        sigma_qualities = self.predict_covariances(questions, model_answers)
        
        return qualities, sigma_qualities


class CombinedQualityComputer(BaseQualityComputer):
    """
    Combines ERP (ex-ante) and semantic entropy (post-hoc) quality estimation.
    
    - Before a model runs: Uses ERP prediction
    - After a model runs: Uses weighted combination of accuracy and SE confidence
    """
    
    def __init__(
        self,
        erp_predictor,  # ERPPredictor
        semantic_entropy_computer,  # SemanticEntropyComputer
        model_names: List[str],
        se_weight: float = 0.3,  # Weight for semantic entropy in post-hoc
        n_samples: int = 100,
    ):
        """
        Initialize combined quality computer.
        
        Args:
            erp_predictor: Trained ERP predictor
            semantic_entropy_computer: Semantic entropy computer
            model_names: List of model names in order
            se_weight: Weight for SE confidence (vs accuracy) in post-hoc estimate
            n_samples: Samples for supermodel quality estimation
        """
        super().__init__(n_samples=n_samples)
        self.erp_predictor = erp_predictor
        self.se_computer = semantic_entropy_computer
        self.model_names = model_names
        self.se_weight = se_weight
    
    def predict(
        self,
        questions: List[str],
        model_answers: List[List[Optional[Dict]]],
    ) -> Tuple[np.ndarray, List[Optional[np.ndarray]]]:
        """
        Predict quality using combined ERP and semantic entropy.
        """
        n_questions = len(questions)
        n_models = len(self.model_names)
        
        # Get ERP predictions
        erp_preds = self.erp_predictor.predict(questions, self.model_names)
        
        qualities = np.zeros((n_questions, n_models))
        
        for i in range(n_questions):
            for j, model_name in enumerate(self.model_names):
                answer_info = model_answers[i][j] if model_answers[i] else None
                
                if answer_info is not None:
                    # Model has run - combine accuracy with SE confidence
                    accuracy = answer_info.get("accuracy", 0.0)
                    
                    if "samples" in answer_info and answer_info["samples"]:
                        se_conf = self.se_computer.compute_confidence(answer_info["samples"])
                    else:
                        se_conf = accuracy  # Fallback to accuracy
                    
                    # Weighted combination
                    qualities[i, j] = (1 - self.se_weight) * accuracy + self.se_weight * se_conf
                else:
                    # Model hasn't run - use ERP prediction
                    qualities[i, j] = erp_preds[model_name][i]
        
        sigma_qualities = self.predict_covariances(questions, model_answers)
        
        return qualities, sigma_qualities


class GroundTruthQualityComputer(BaseQualityComputer):
    """
    Quality computer using ground truth accuracy (for upper bound baseline).
    """
    
    def __init__(
        self,
        ground_truth: Dict[str, Dict[str, float]],  # question -> model -> accuracy
        model_names: List[str],
        n_samples: int = 100,
    ):
        super().__init__(n_samples=n_samples)
        self.ground_truth = ground_truth
        self.model_names = model_names
    
    def predict(
        self,
        questions: List[str],
        model_answers: List[List[Optional[Dict]]],
    ) -> Tuple[np.ndarray, List[Optional[np.ndarray]]]:
        """Return ground truth accuracy."""
        n_questions = len(questions)
        n_models = len(self.model_names)
        
        qualities = np.zeros((n_questions, n_models))
        
        for i, q in enumerate(questions):
            for j, model_name in enumerate(self.model_names):
                if q in self.ground_truth and model_name in self.ground_truth[q]:
                    qualities[i, j] = self.ground_truth[q][model_name]
        
        return qualities, [None] * n_questions

