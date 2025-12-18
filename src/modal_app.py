"""
Modal app for GPU-accelerated LLM inference.

Usage:
    # Deploy the app
    modal deploy src/modal_app.py
    
    # Run inference locally (calls Modal remotely)
    python scripts/01_generate_responses.py
"""

import modal
from typing import List, Dict, Any, Optional
import os

# Create Modal app
app = modal.App("adaptive-cascade")

# Define the image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.0.0",
        "transformers>=4.36.0",
        "accelerate>=0.25.0",
        "sentencepiece>=0.1.99",
        "protobuf>=3.20.0",
        "hf_transfer",  # Fast downloads from HuggingFace
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

# Volume for caching models
model_cache = modal.Volume.from_name("model-cache", create_if_missing=True)


@app.cls(
    image=image,
    gpu="A10G",  # Good balance of cost and performance
    timeout=600,
    volumes={"/cache": model_cache},
    secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
)
class LlamaModel:
    """Modal class for Llama model inference."""
    
    model_name: str = modal.parameter()
    
    @modal.enter()
    def load_model(self):
        """Load model on container startup."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        # Set cache directory
        os.environ["HF_HOME"] = "/cache"
        os.environ["TRANSFORMERS_CACHE"] = "/cache"
        
        print(f"Loading model: {self.model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir="/cache",
            token=os.environ.get("HF_TOKEN"),
        )
        
        # Set pad token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            cache_dir="/cache",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=os.environ.get("HF_TOKEN"),
        )
        self.model.eval()
        
        print(f"Model loaded: {self.model_name}")
    
    @modal.method()
    def generate(
        self,
        prompts: List[str],
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        do_sample: bool = True,
        num_return_sequences: int = 1,
    ) -> List[Dict[str, Any]]:
        """Generate responses for a batch of prompts."""
        import torch
        
        results = []
        
        for prompt in prompts:
            # Tokenize
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(self.model.device)
            
            # Generate
            with torch.no_grad():
                if do_sample and temperature > 0:
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        do_sample=True,
                        num_return_sequences=num_return_sequences,
                        pad_token_id=self.tokenizer.pad_token_id,
                        return_dict_in_generate=True,
                        output_scores=True,
                    )
                else:
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        num_return_sequences=1,
                        pad_token_id=self.tokenizer.pad_token_id,
                        return_dict_in_generate=True,
                        output_scores=True,
                    )
            
            # Decode responses
            input_length = inputs["input_ids"].shape[1]
            generated_tokens = outputs.sequences[:, input_length:]
            responses = self.tokenizer.batch_decode(
                generated_tokens,
                skip_special_tokens=True,
            )
            
            # Compute token counts for cost estimation
            output_token_counts = [len(tokens) for tokens in generated_tokens]
            
            results.append({
                "prompt": prompt,
                "responses": responses,
                "input_tokens": input_length,
                "output_tokens": output_token_counts,
            })
        
        return results


@app.cls(
    image=image,
    gpu="A10G",
    timeout=300,
    volumes={"/cache": model_cache},
)
class DeBERTaEntailment:
    """Modal class for DeBERTa-based entailment checking."""
    
    @modal.enter()
    def load_model(self):
        """Load DeBERTa model on container startup."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        
        os.environ["HF_HOME"] = "/cache"
        
        model_name = "microsoft/deberta-v2-xlarge-mnli"
        print(f"Loading entailment model: {model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir="/cache")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            cache_dir="/cache",
        ).to("cuda")
        self.model.eval()
        
        print("Entailment model loaded")
    
    @modal.method()
    def check_entailment_batch(
        self,
        pairs: List[tuple],  # List of (text1, text2) pairs
    ) -> List[int]:
        """
        Check entailment for a batch of text pairs.
        
        Returns:
            List of predictions: 0=contradiction, 1=neutral, 2=entailment
        """
        import torch
        import torch.nn.functional as F
        
        results = []
        
        for text1, text2 in pairs:
            inputs = self.tokenizer(
                text1, text2,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                prediction = torch.argmax(F.softmax(logits, dim=1)).cpu().item()
            
            results.append(prediction)
        
        return results


# Convenience functions for local calls
@app.local_entrypoint()
def main():
    """Test the Modal deployment."""
    print("Testing Llama model...")
    
    model = LlamaModel(model_name="meta-llama/Llama-3.2-1B-Instruct")
    results = model.generate.remote(
        prompts=["What is the capital of France? Answer in one word:"],
        max_new_tokens=10,
        temperature=0.1,
        do_sample=False,
    )
    
    print(f"Results: {results}")
    
    print("\nTesting DeBERTa entailment...")
    entailment = DeBERTaEntailment()
    pairs = [
        ("Paris is the capital of France.", "The capital of France is Paris."),
        ("The sky is blue.", "Elephants can fly."),
    ]
    predictions = entailment.check_entailment_batch.remote(pairs)
    print(f"Entailment predictions: {predictions}")

