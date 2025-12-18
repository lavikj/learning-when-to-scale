"""
Expected Reward Prediction (ERP) module.

Implements linear probes on prompt embeddings to predict model quality,
based on Hasanaliyev et al. (2025).
"""

import pickle
from typing import List, Dict, Optional, Tuple, TYPE_CHECKING
from pathlib import Path

import numpy as np

if TYPE_CHECKING:
    from .inference import GenerationResult


class ERPPredictor:
    """
    Expected Reward Predictor using linear probes on prompt embeddings.
    
    For each model in the pool, trains a separate linear probe to predict
    the expected reward (accuracy) from the prompt embedding.
    """
    
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim: int = 384,
    ):
        """
        Initialize the ERP predictor.
        
        Args:
            embedding_model: HuggingFace model for prompt embeddings
            embedding_dim: Dimension of embeddings
        """
        self.embedding_model_name = embedding_model
        self.embedding_dim = embedding_dim
        
        # Will be loaded lazily
        self._embedding_model = None
        
        # Per-model linear probes: model_name -> Ridge regression
        self.probes: Dict[str, Ridge] = {}
        self.scalers: Dict[str, StandardScaler] = {}
        
        # Cache for embeddings
        self._embedding_cache: Dict[str, np.ndarray] = {}
    
    @property
    def embedding_model(self):
        """Lazy load the embedding model."""
        if self._embedding_model is None:
            from sentence_transformers import SentenceTransformer
            print(f"Loading embedding model: {self.embedding_model_name}")
            self._embedding_model = SentenceTransformer(self.embedding_model_name)
        return self._embedding_model
    
    def embed_questions(
        self,
        questions: List[str],
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Embed a list of questions.
        
        Args:
            questions: List of question strings
            show_progress: Whether to show progress bar
        
        Returns:
            Array of shape (n_questions, embedding_dim)
        """
        # Check cache
        uncached_indices = []
        uncached_questions = []
        
        for i, q in enumerate(questions):
            if q not in self._embedding_cache:
                uncached_indices.append(i)
                uncached_questions.append(q)
        
        # Embed uncached questions
        if uncached_questions:
            embeddings = self.embedding_model.encode(
                uncached_questions,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
            )
            
            # Update cache
            for q, emb in zip(uncached_questions, embeddings):
                self._embedding_cache[q] = emb
        
        # Gather all embeddings
        result = np.zeros((len(questions), self.embedding_dim))
        for i, q in enumerate(questions):
            result[i] = self._embedding_cache[q]
        
        return result
    
    def fit(
        self,
        train_results: List,  # List[GenerationResult]
        model_names: List[str],
        alpha: float = 1.0,
    ):
        """
        Train ERP probes on training data.
        
        Args:
            train_results: Generation results with ground truth accuracy
            model_names: List of model names to train probes for
            alpha: Ridge regression regularization strength
        """
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        
        print("Training ERP probes...")
        
        # Extract questions and embed
        questions = [r.question for r in train_results]
        X = self.embed_questions(questions)
        
        # Train a probe for each model
        for model_name in model_names:
            print(f"  Training probe for {model_name}...")
            
            # Extract accuracies for this model
            y = np.array([
                r.model_responses.get(model_name, {}).get("accuracy", 0.0)
                for r in train_results
            ])
            
            # Standardize features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # Train Ridge regression
            probe = Ridge(alpha=alpha)
            probe.fit(X_scaled, y)
            
            self.probes[model_name] = probe
            self.scalers[model_name] = scaler
            
            # Report training performance
            y_pred = probe.predict(X_scaled)
            mse = np.mean((y - y_pred) ** 2)
            corr = np.corrcoef(y, y_pred)[0, 1] if np.std(y) > 0 else 0
            print(f"    MSE: {mse:.4f}, Correlation: {corr:.4f}")
    
    def predict(
        self,
        questions: List[str],
        model_names: Optional[List[str]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Predict expected reward for each model on given questions.
        
        Args:
            questions: List of question strings
            model_names: Models to predict for (default: all trained models)
        
        Returns:
            Dict mapping model_name -> array of predicted rewards
        """
        if model_names is None:
            model_names = list(self.probes.keys())
        
        # Embed questions
        X = self.embed_questions(questions, show_progress=False)
        
        predictions = {}
        for model_name in model_names:
            if model_name not in self.probes:
                raise ValueError(f"No trained probe for model: {model_name}")
            
            X_scaled = self.scalers[model_name].transform(X)
            y_pred = self.probes[model_name].predict(X_scaled)
            
            # Clip to [0, 1] since we're predicting probabilities
            y_pred = np.clip(y_pred, 0.0, 1.0)
            
            predictions[model_name] = y_pred
        
        return predictions
    
    def predict_single(
        self,
        question: str,
        model_name: str,
    ) -> float:
        """Predict expected reward for a single question and model."""
        predictions = self.predict([question], [model_name])
        return predictions[model_name][0]
    
    def evaluate(
        self,
        test_results: List,  # List[GenerationResult]
        model_names: List[str],
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate ERP probes on test data.
        
        Returns:
            Dict mapping model_name -> {mse, correlation, accuracy}
        """
        questions = [r.question for r in test_results]
        predictions = self.predict(questions, model_names)
        
        metrics = {}
        for model_name in model_names:
            y_true = np.array([
                r.model_responses.get(model_name, {}).get("accuracy", 0.0)
                for r in test_results
            ])
            y_pred = predictions[model_name]
            
            mse = np.mean((y_true - y_pred) ** 2)
            corr = np.corrcoef(y_true, y_pred)[0, 1] if np.std(y_true) > 0 else 0
            
            # Accuracy of binary prediction (threshold 0.5)
            binary_pred = (y_pred >= 0.5).astype(float)
            acc = np.mean(y_true == binary_pred)
            
            metrics[model_name] = {
                "mse": mse,
                "correlation": corr,
                "binary_accuracy": acc,
            }
        
        return metrics
    
    def save(self, path: Path):
        """Save trained probes to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        
        save_data = {
            "embedding_model": self.embedding_model_name,
            "embedding_dim": self.embedding_dim,
            "probes": self.probes,
            "scalers": self.scalers,
        }
        
        with open(path, "wb") as f:
            pickle.dump(save_data, f)
        
        print(f"Saved ERP predictor to {path}")
    
    @classmethod
    def load(cls, path: Path) -> "ERPPredictor":
        """Load trained probes from disk."""
        with open(path, "rb") as f:
            save_data = pickle.load(f)
        
        predictor = cls(
            embedding_model=save_data["embedding_model"],
            embedding_dim=save_data["embedding_dim"],
        )
        predictor.probes = save_data["probes"]
        predictor.scalers = save_data["scalers"]
        
        print(f"Loaded ERP predictor from {path}")
        return predictor

