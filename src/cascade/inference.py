"""
Inference utilities for generating model responses.

Supports both Modal (GPU) and local (CPU) inference.
"""

import json
from typing import List, Dict, Any, Optional, TYPE_CHECKING
from pathlib import Path
from dataclasses import dataclass, field

if TYPE_CHECKING:
    from .config import CascadeConfig, ModelConfig
    from .data import QAExample


@dataclass
class GenerationResult:
    """Result of generating responses for one example."""
    example_id: str
    question: str
    gold_answers: List[str]
    
    # Per-model results
    model_responses: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # model_responses[model_name] = {
    #     "greedy": str,  # Low-temp response
    #     "samples": List[str],  # High-temp samples for semantic entropy
    #     "input_tokens": int,
    #     "output_tokens": List[int],
    #     "accuracy": float,  # 0 or 1
    # }
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "example_id": self.example_id,
            "question": self.question,
            "gold_answers": self.gold_answers,
            "model_responses": self.model_responses,
        }
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GenerationResult":
        return cls(
            example_id=d["example_id"],
            question=d["question"],
            gold_answers=d["gold_answers"],
            model_responses=d["model_responses"],
        )


def run_modal_inference(
    examples: List,  # List[QAExample]
    config,  # CascadeConfig
    few_shot_examples: Optional[List] = None,
    batch_size: int = 10,
    checkpoint_path: Optional[Path] = None,
) -> List[GenerationResult]:
    """
    Run inference on Modal GPUs for all models.
    
    Args:
        examples: List of QA examples to process
        config: Cascade configuration
        few_shot_examples: Examples for few-shot prompting
        batch_size: Number of prompts per Modal call
        checkpoint_path: Path to save/load checkpoints for resumption
    
    Returns:
        List of GenerationResult objects
    """
    from tqdm import tqdm
    from .data import format_prompt, check_answer_correctness
    
    # Import Modal classes (assumes modal_app.py is deployed)
    import modal
    
    # Get references to deployed functions (Modal API v0.60+)
    LlamaModel = modal.Cls.from_name("adaptive-cascade", "LlamaModel")
    
    # Format prompts
    prompts = []
    for ex in examples:
        prompt = format_prompt(ex.question, few_shot_examples)
        prompts.append(prompt)
    
    # Try to load checkpoint if exists
    results = []
    completed_models = set()
    if checkpoint_path and checkpoint_path.exists():
        print(f"Loading checkpoint from {checkpoint_path}...")
        loaded = load_results(checkpoint_path)
        results = loaded
        # Check which models are already done
        if results and results[0].model_responses:
            completed_models = set(results[0].model_responses.keys())
            print(f"Resuming - already completed: {completed_models}")
    
    if not results:
        for ex in examples:
            results.append(GenerationResult(
                example_id=ex.id,
                question=ex.question,
                gold_answers=ex.answers,
            ))
    
    # Run inference for each model
    for model_config in config.models:
        # Skip if already completed (from checkpoint)
        if model_config.short_name in completed_models:
            print(f"\nSkipping {model_config.short_name} (already completed)")
            continue
            
        print(f"\nRunning inference for {model_config.short_name}...")
        
        # Get Modal model instance
        model = LlamaModel(model_name=model_config.name)
        
        # Process in batches
        for batch_start in tqdm(range(0, len(prompts), batch_size)):
            batch_end = min(batch_start + batch_size, len(prompts))
            batch_prompts = prompts[batch_start:batch_end]
            batch_examples = examples[batch_start:batch_end]
            
            # Greedy generation (low temperature)
            greedy_results = model.generate.remote(
                prompts=batch_prompts,
                max_new_tokens=model_config.max_new_tokens,
                temperature=config.temperature_greedy,
                do_sample=False,
                num_return_sequences=1,
            )
            
            # Sampled generations (high temperature) for semantic entropy
            sample_results = model.generate.remote(
                prompts=batch_prompts,
                max_new_tokens=model_config.max_new_tokens,
                temperature=config.temperature_sample,
                do_sample=True,
                num_return_sequences=config.num_generations,
            )
            
            # Store results
            for i, (ex, greedy, samples) in enumerate(zip(
                batch_examples, greedy_results, sample_results
            )):
                idx = batch_start + i
                
                greedy_response = greedy["responses"][0].strip()
                sampled_responses = [r.strip() for r in samples["responses"]]
                
                # Check accuracy
                accuracy = 1.0 if check_answer_correctness(greedy_response, ex.answers) else 0.0
                
                results[idx].model_responses[model_config.short_name] = {
                    "greedy": greedy_response,
                    "samples": sampled_responses,
                    "input_tokens": greedy["input_tokens"],
                    "output_tokens": greedy["output_tokens"][0],
                    "accuracy": accuracy,
                }
        
        # Save checkpoint after each model completes
        if checkpoint_path:
            save_results(results, checkpoint_path)
            print(f"  Checkpoint saved: {model_config.short_name} complete")
    
    return results


def run_local_inference(
    examples: List,  # List[QAExample]
    config,  # CascadeConfig
    few_shot_examples: Optional[List] = None,
    model_name: Optional[str] = None,
) -> List[GenerationResult]:
    """
    Run inference locally (CPU or local GPU).
    
    Useful for testing with smaller models.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tqdm import tqdm
    from .data import format_prompt, check_answer_correctness
    
    # Select models to run
    models_to_run = config.models
    if model_name:
        models_to_run = [m for m in config.models if m.name == model_name or m.short_name == model_name]
    
    # Format prompts
    prompts = [format_prompt(ex.question, few_shot_examples) for ex in examples]
    
    results = []
    for ex in examples:
        results.append(GenerationResult(
            example_id=ex.id,
            question=ex.question,
            gold_answers=ex.answers,
        ))
    
    # Determine device
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    for model_config in models_to_run:
        print(f"\nLoading {model_config.short_name}...")
        
        tokenizer = AutoTokenizer.from_pretrained(model_config.name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load with appropriate dtype
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(
            model_config.name,
            torch_dtype=dtype,
            device_map="auto" if device != "cpu" else None,
        )
        if device == "cpu":
            model = model.to(device)
        model.eval()
        
        print(f"Running inference for {model_config.short_name}...")
        
        for i, (prompt, ex) in enumerate(tqdm(zip(prompts, examples))):
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            
            # Greedy generation
            with torch.no_grad():
                greedy_output = model.generate(
                    **inputs,
                    max_new_tokens=model_config.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            
            input_length = inputs["input_ids"].shape[1]
            greedy_response = tokenizer.decode(
                greedy_output[0][input_length:],
                skip_special_tokens=True
            ).strip()
            
            # Sampled generations
            sampled_responses = []
            for _ in range(config.num_generations):
                with torch.no_grad():
                    sample_output = model.generate(
                        **inputs,
                        max_new_tokens=model_config.max_new_tokens,
                        temperature=config.temperature_sample,
                        do_sample=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                response = tokenizer.decode(
                    sample_output[0][input_length:],
                    skip_special_tokens=True
                ).strip()
                sampled_responses.append(response)
            
            # Check accuracy
            accuracy = 1.0 if check_answer_correctness(greedy_response, ex.answers) else 0.0
            
            results[i].model_responses[model_config.short_name] = {
                "greedy": greedy_response,
                "samples": sampled_responses,
                "input_tokens": input_length,
                "output_tokens": len(greedy_output[0]) - input_length,
                "accuracy": accuracy,
            }
        
        # Free memory
        del model
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return results


def save_results(results: List[GenerationResult], path: Path):
    """Save generation results to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump([r.to_dict() for r in results], f, indent=2)
    print(f"Saved {len(results)} results to {path}")


def load_results(path: Path) -> List[GenerationResult]:
    """Load generation results from JSON."""
    with open(path) as f:
        data = json.load(f)
    return [GenerationResult.from_dict(d) for d in data]

