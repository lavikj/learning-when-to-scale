#!/usr/bin/env python3
"""
Test script to verify the cascade setup is working.

This script tests each component without running expensive inference:
1. Data loading
2. Prompt formatting
3. ERP embedding
4. Module imports

Usage:
    python scripts/test_setup.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from cascade.config import CascadeConfig, ModelConfig, LLAMA_3_MODELS
        print("  ✓ config")
    except Exception as e:
        print(f"  ✗ config: {e}")
        return False
    
    try:
        from cascade.data import TriviaQADataset, format_prompt, QAExample
        print("  ✓ data")
    except Exception as e:
        print(f"  ✗ data: {e}")
        return False
    
    try:
        from cascade.erp import ERPPredictor
        print("  ✓ erp")
    except Exception as e:
        print(f"  ✗ erp: {e}")
        return False
    
    try:
        from cascade.semantic_entropy import SemanticEntropyComputer
        print("  ✓ semantic_entropy")
    except Exception as e:
        print(f"  ✗ semantic_entropy: {e}")
        return False
    
    try:
        from cascade.quality_computers import ERPQualityComputer, SemanticEntropyQualityComputer
        print("  ✓ quality_computers")
    except Exception as e:
        print(f"  ✗ quality_computers: {e}")
        return False
    
    try:
        from cascade.cost_computer import TokenCostComputer
        print("  ✓ cost_computer")
    except Exception as e:
        print(f"  ✗ cost_computer: {e}")
        return False
    
    try:
        from cascade.evaluation import compute_auc, plot_cost_quality_curve
        print("  ✓ evaluation")
    except Exception as e:
        print(f"  ✗ evaluation: {e}")
        return False
    
    return True


def test_config():
    """Test configuration."""
    print("\nTesting configuration...")
    
    from cascade.config import CascadeConfig, LLAMA_3_MODELS
    
    config = CascadeConfig()
    
    print(f"  Models: {config.model_short_names}")
    print(f"  Dataset: {config.dataset_name}")
    print(f"  Num samples: {config.num_samples}")
    print(f"  Embedding model: {config.embedding_model}")
    
    assert len(config.models) == 3, "Expected 3 models"
    assert config.models[0].short_name == "llama-3.2-1b"
    
    print("  ✓ Configuration OK")
    return True


def test_data_loading():
    """Test TriviaQA data loading (small sample)."""
    print("\nTesting data loading...")
    
    from cascade.data import TriviaQADataset, format_prompt
    
    # Load just 10 samples for testing
    dataset = TriviaQADataset(num_samples=10, train_split=0.6, seed=42)
    
    train = dataset.get_train_data()
    test = dataset.get_test_data()
    
    print(f"  Train samples: {len(train)}")
    print(f"  Test samples: {len(test)}")
    
    if train:
        ex = train[0]
        print(f"  Example question: {ex.question[:50]}...")
        print(f"  Example answers: {ex.answers[:2]}")
        
        # Test prompt formatting
        prompt = format_prompt(ex.question, few_shot_examples=train[:2])
        print(f"  Formatted prompt length: {len(prompt)} chars")
    
    print("  ✓ Data loading OK")
    return True


def test_embedding():
    """Test prompt embedding (requires sentence-transformers)."""
    print("\nTesting prompt embedding...")
    
    try:
        from cascade.erp import ERPPredictor
        
        # Initialize without loading model yet
        erp = ERPPredictor()
        
        # Test embedding (this will load the model)
        questions = [
            "What is the capital of France?",
            "Who wrote Romeo and Juliet?",
        ]
        
        embeddings = erp.embed_questions(questions, show_progress=False)
        
        print(f"  Embedding shape: {embeddings.shape}")
        print(f"  Expected: (2, 384)")
        
        assert embeddings.shape == (2, 384), f"Wrong shape: {embeddings.shape}"
        
        print("  ✓ Embedding OK")
        return True
    except ImportError as e:
        print(f"  ⚠ Skipped (missing dependency): {e}")
        print("  Install with: pip install sentence-transformers")
        return True  # Not a failure, just skip


def test_cascade_routing_import():
    """Test that cascade-routing library can be imported."""
    print("\nTesting cascade-routing library...")
    
    CASCADE_ROUTING_PATH = Path(__file__).parent.parent / "related-works" / "cascade-routing" / "src"
    sys.path.insert(0, str(CASCADE_ROUTING_PATH))
    
    # Import directly from modules to avoid langchain dependency in __init__.py
    try:
        from selection.cascade_router import CascadeRouter
        from selection.lambda_strategy import ConstantStrategy
        print("  ✓ cascade_router imported")
    except Exception as e:
        print(f"  ✗ cascade_router: {e}")
        return False
    
    try:
        from selection.quality_computer import BaseQualityComputer
        from selection.cost_computer import BaseCostComputer
        print("  ✓ base computers imported")
    except Exception as e:
        print(f"  ✗ base computers: {e}")
        return False
    
    # Test our quality computers
    try:
        from cascade.quality_computers import ERPQualityComputer, SemanticEntropyQualityComputer
        print("  ✓ our quality computers imported")
    except Exception as e:
        print(f"  ✗ our quality computers: {e}")
        return False
    
    return True


def main():
    print("=" * 60)
    print("Cascade Setup Test")
    print("=" * 60)
    
    results = []
    
    results.append(("Imports", test_imports()))
    results.append(("Config", test_config()))
    results.append(("Data Loading", test_data_loading()))
    results.append(("Embedding", test_embedding()))
    results.append(("Cascade-Routing", test_cascade_routing_import()))
    
    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    print()
    if all_passed:
        print("All tests passed! Ready to run experiments.")
        print("\nNext steps:")
        print("  1. Set up Modal: modal token new")
        print("  2. Create HF secret: modal secret create huggingface-secret HF_TOKEN=...")
        print("  3. Deploy Modal app: modal deploy src/modal_app.py")
        print("  4. Generate responses: python scripts/01_generate_responses.py --use-modal")
    else:
        print("Some tests failed. Please check the errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()

