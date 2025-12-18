"""
Semantic Entropy computation for post-hoc uncertainty estimation.

Based on Farquhar et al. (2024) - "Detecting Hallucinations in Large
Language Models Using Semantic Entropy"

Uses DeBERTa-based entailment to cluster answers by semantic equivalence,
then computes entropy over the cluster distribution.
"""

from typing import List, Dict, Optional, Tuple
import numpy as np


class EntailmentDeberta:
    """
    DeBERTa-based entailment checker.
    
    Loads the model locally or uses Modal for GPU acceleration.
    """
    
    def __init__(self, use_modal: bool = False):
        """
        Initialize the entailment model.
        
        Args:
            use_modal: If True, use Modal GPU; otherwise load locally
        """
        self.use_modal = use_modal
        self._model = None
        self._tokenizer = None
        self._device = None
    
    def _load_local(self):
        """Load model locally."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        
        model_name = "microsoft/deberta-v2-xlarge-mnli"
        print(f"Loading entailment model: {model_name}")
        
        self._device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self._model = self._model.to(self._device)
        self._model.eval()
        
        print(f"Loaded on device: {self._device}")
    
    def check_implication(self, text1: str, text2: str) -> int:
        """
        Check if text1 implies text2.
        
        Returns:
            0 = contradiction
            1 = neutral
            2 = entailment
        """
        if self.use_modal:
            return self._check_implication_modal(text1, text2)
        else:
            return self._check_implication_local(text1, text2)
    
    def _check_implication_local(self, text1: str, text2: str) -> int:
        """Check implication using local model."""
        import torch
        import torch.nn.functional as F
        
        if self._model is None:
            self._load_local()
        
        inputs = self._tokenizer(
            text1, text2,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self._device)
        
        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits
            prediction = torch.argmax(F.softmax(logits, dim=1)).cpu().item()
        
        return prediction
    
    def _check_implication_modal(self, text1: str, text2: str) -> int:
        """Check implication using Modal GPU."""
        import modal
        
        DeBERTaEntailment = modal.Cls.from_name("adaptive-cascade", "DeBERTaEntailment")
        entailment = DeBERTaEntailment()
        results = entailment.check_entailment_batch.remote([(text1, text2)])
        return results[0]
    
    def check_implication_batch(self, pairs: List[Tuple[str, str]]) -> List[int]:
        """Check implication for a batch of pairs."""
        if self.use_modal:
            import modal
            DeBERTaEntailment = modal.Cls.from_name("adaptive-cascade", "DeBERTaEntailment")
            entailment = DeBERTaEntailment()
            return entailment.check_entailment_batch.remote(pairs)
        else:
            return [self._check_implication_local(t1, t2) for t1, t2 in pairs]


def get_semantic_ids(
    answers: List[str],
    entailment_model: EntailmentDeberta,
    strict_entailment: bool = False,
) -> List[int]:
    """
    Group answers into semantic equivalence classes.
    
    Args:
        answers: List of answer strings
        entailment_model: Entailment checker
        strict_entailment: If True, require bidirectional entailment
    
    Returns:
        List of cluster IDs (same ID = semantically equivalent)
    """
    def are_equivalent(text1: str, text2: str) -> bool:
        implication_1 = entailment_model.check_implication(text1, text2)
        implication_2 = entailment_model.check_implication(text2, text1)
        
        if strict_entailment:
            # Both must entail each other
            return (implication_1 == 2) and (implication_2 == 2)
        else:
            # Lax: no contradiction, and not both neutral
            implications = [implication_1, implication_2]
            return (0 not in implications) and (implications != [1, 1])
    
    # Initialize all IDs to -1
    semantic_ids = [-1] * len(answers)
    next_id = 0
    
    for i, answer1 in enumerate(answers):
        if semantic_ids[i] == -1:
            # Assign new cluster ID
            semantic_ids[i] = next_id
            
            # Find all equivalent answers
            for j in range(i + 1, len(answers)):
                if semantic_ids[j] == -1 and are_equivalent(answer1, answers[j]):
                    semantic_ids[j] = next_id
            
            next_id += 1
    
    return semantic_ids


def cluster_assignment_entropy(semantic_ids: List[int]) -> float:
    """
    Compute entropy of the cluster assignment distribution.
    
    Higher entropy = more uncertainty (answers spread across many clusters)
    Lower entropy = more certainty (answers concentrated in few clusters)
    
    Args:
        semantic_ids: List of cluster assignments
    
    Returns:
        Entropy value (0 = all same cluster, log(n) = uniform distribution)
    """
    n = len(semantic_ids)
    counts = np.bincount(semantic_ids)
    probabilities = counts / n
    
    # Compute entropy, avoiding log(0)
    entropy = 0.0
    for p in probabilities:
        if p > 0:
            entropy -= p * np.log(p)
    
    return entropy


def normalized_entropy(semantic_ids: List[int]) -> float:
    """
    Compute normalized entropy (0-1 scale).
    
    Returns:
        0 = all answers equivalent
        1 = all answers different
    """
    n = len(semantic_ids)
    if n <= 1:
        return 0.0
    
    entropy = cluster_assignment_entropy(semantic_ids)
    max_entropy = np.log(n)  # Maximum when all answers are different
    
    return entropy / max_entropy if max_entropy > 0 else 0.0


class SemanticEntropyComputer:
    """
    Computes semantic entropy for model responses.
    
    Used as a post-hoc uncertainty signal in the cascade.
    """
    
    def __init__(
        self,
        use_modal: bool = False,
        strict_entailment: bool = False,
    ):
        """
        Initialize the semantic entropy computer.
        
        Args:
            use_modal: Use Modal GPU for entailment checking
            strict_entailment: Use strict (vs lax) entailment
        """
        self.entailment_model = EntailmentDeberta(use_modal=use_modal)
        self.strict_entailment = strict_entailment
        
        # Cache: (tuple of answers) -> semantic entropy
        self._cache: Dict[tuple, float] = {}
    
    def compute(self, answers: List[str]) -> float:
        """
        Compute semantic entropy for a list of sampled answers.
        
        Args:
            answers: List of sampled answer strings
        
        Returns:
            Semantic entropy (higher = more uncertain)
        """
        if len(answers) <= 1:
            return 0.0
        
        # Check cache
        cache_key = tuple(sorted(answers))
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        # Compute semantic IDs
        semantic_ids = get_semantic_ids(
            answers,
            self.entailment_model,
            self.strict_entailment,
        )
        
        # Compute entropy
        entropy = cluster_assignment_entropy(semantic_ids)
        
        # Cache and return
        self._cache[cache_key] = entropy
        return entropy
    
    def compute_confidence(self, answers: List[str]) -> float:
        """
        Compute confidence score (inverse of uncertainty).
        
        Returns:
            1 - normalized_entropy (higher = more confident)
        """
        if len(answers) <= 1:
            return 1.0
        
        semantic_ids = get_semantic_ids(
            answers,
            self.entailment_model,
            self.strict_entailment,
        )
        
        norm_entropy = normalized_entropy(semantic_ids)
        return 1.0 - norm_entropy
    
    def compute_batch(
        self,
        answers_list: List[List[str]],
    ) -> List[float]:
        """
        Compute semantic entropy for multiple sets of answers.
        
        Args:
            answers_list: List of answer lists
        
        Returns:
            List of semantic entropy values
        """
        return [self.compute(answers) for answers in answers_list]

