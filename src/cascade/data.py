"""
TriviaQA data loading and prompt formatting.

Based on the semantic_uncertainty repo's data loading patterns.
"""

import hashlib
import random
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass


@dataclass
class QAExample:
    """A single QA example."""
    id: str
    question: str
    context: str
    answers: List[str]  # List of acceptable answers
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "context": self.context,
            "answers": self.answers,
        }


class TriviaQADataset:
    """TriviaQA dataset wrapper with train/test split."""
    
    def __init__(
        self,
        num_samples: int = 500,
        train_split: float = 0.6,
        seed: int = 42,
    ):
        self.num_samples = num_samples
        self.train_split = train_split
        self.seed = seed
        
        self.train_examples: List[QAExample] = []
        self.test_examples: List[QAExample] = []
        
        self._load_data()
    
    def _load_data(self):
        """Load TriviaQA from HuggingFace and split into train/test."""
        # Lazy import to avoid loading at module import time
        import datasets
        from tqdm import tqdm
        
        print("Loading TriviaQA dataset...")
        
        # Load the SQuAD-format version (easier to work with)
        dataset = datasets.load_dataset('TimoImhof/TriviaQA-in-SQuAD-format')['unmodified']
        
        # Shuffle and sample
        random.seed(self.seed)
        indices = list(range(len(dataset)))
        random.shuffle(indices)
        indices = indices[:self.num_samples]
        
        # Convert to QAExample objects
        examples = []
        for idx in tqdm(indices, desc="Processing examples"):
            item = dataset[idx]
            example = QAExample(
                id=item['id'],
                question=item['question'],
                context=item.get('context', ''),
                answers=item['answers']['text'] if isinstance(item['answers'], dict) else item['answers'],
            )
            examples.append(example)
        
        # Split into train/test
        split_idx = int(len(examples) * self.train_split)
        self.train_examples = examples[:split_idx]
        self.test_examples = examples[split_idx:]
        
        print(f"Loaded {len(self.train_examples)} train, {len(self.test_examples)} test examples")
    
    def get_train_data(self) -> List[QAExample]:
        """Return training examples."""
        return self.train_examples
    
    def get_test_data(self) -> List[QAExample]:
        """Return test examples."""
        return self.test_examples
    
    def get_few_shot_examples(self, n: int = 5) -> List[QAExample]:
        """Return n examples for few-shot prompting (from train set)."""
        return self.train_examples[:n]


# Prompt templates
SYSTEM_PROMPT = """You are a helpful assistant that answers trivia questions accurately and concisely. 
Answer with just the answer, no explanation needed."""

FEW_SHOT_TEMPLATE = """Question: {question}
Answer: {answer}"""

QUERY_TEMPLATE = """Question: {question}
Answer:"""


def format_prompt(
    question: str,
    few_shot_examples: Optional[List[QAExample]] = None,
    include_system: bool = True,
) -> str:
    """
    Format a prompt for the LLM.
    
    Args:
        question: The question to answer
        few_shot_examples: Optional list of examples for few-shot prompting
        include_system: Whether to include system prompt
    
    Returns:
        Formatted prompt string
    """
    parts = []
    
    if include_system:
        parts.append(SYSTEM_PROMPT)
        parts.append("")
    
    if few_shot_examples:
        for ex in few_shot_examples:
            # Use first answer as the example answer
            answer = ex.answers[0] if ex.answers else ""
            parts.append(FEW_SHOT_TEMPLATE.format(
                question=ex.question,
                answer=answer,
            ))
        parts.append("")
    
    parts.append(QUERY_TEMPLATE.format(question=question))
    
    return "\n".join(parts)


def format_chat_prompt(
    question: str,
    few_shot_examples: Optional[List[QAExample]] = None,
) -> List[Dict[str, str]]:
    """
    Format a chat-style prompt for instruction-tuned models.
    
    Returns:
        List of message dicts with 'role' and 'content'
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]
    
    if few_shot_examples:
        for ex in few_shot_examples:
            answer = ex.answers[0] if ex.answers else ""
            messages.append({"role": "user", "content": f"Question: {ex.question}"})
            messages.append({"role": "assistant", "content": answer})
    
    messages.append({"role": "user", "content": f"Question: {question}"})
    
    return messages


def check_answer_correctness(
    predicted: str,
    gold_answers: List[str],
    normalize: bool = True,
) -> bool:
    """
    Check if predicted answer matches any gold answer.
    
    Uses contains-based matching (more lenient than exact match).
    """
    if normalize:
        predicted = predicted.lower().strip()
        gold_answers = [a.lower().strip() for a in gold_answers]
    
    # Check exact match
    if predicted in gold_answers:
        return True
    
    # Check if any gold answer is contained in prediction
    for gold in gold_answers:
        if gold in predicted:
            return True
        if predicted in gold:
            return True
    
    return False


def compute_accuracy(
    predictions: List[str],
    examples: List[QAExample],
) -> float:
    """Compute accuracy over a list of predictions."""
    correct = 0
    for pred, ex in zip(predictions, examples):
        if check_answer_correctness(pred, ex.answers):
            correct += 1
    return correct / len(predictions) if predictions else 0.0

