# Learning When to Scale: Adaptive Cascades for Efficient LLM Inference

This project implements an adaptive LLM cascade system that routes queries across a pool of Llama 3.x models (1B, 3B, 8B) using:

- **Ex-ante**: Expected Reward Prediction (ERP) via linear probes on prompt embeddings
- **Post-hoc**: Semantic entropy from sampled answers (using DeBERTa for entailment)

Based on:
- Dekoninck et al. (2025) - *A Unified Approach to Routing and Cascading for LLMs*
- Hasanaliyev et al. (2025) - *Expected Reward Prediction*
- Farquhar et al. (2024) - *Detecting Hallucinations Using Semantic Entropy*

## Setup

### 1. Create Conda Environment

```bash
conda create -n cascade python=3.11
conda activate cascade
pip install -r requirements.txt
```

### 2. Set Up Modal (for GPU Inference)

```bash
# Install Modal CLI
pip install modal

# Authenticate with Modal
modal token new

# Create HuggingFace secret (for Llama model access)
modal secret create huggingface-secret HF_TOKEN=<your-huggingface-token>

# Deploy the Modal app
modal deploy src/modal_app.py
```

### 3. Install the Cascade Package

```bash
# Install in editable mode
pip install -e .
```

## Running Experiments

### Step 1: Generate Responses

Generate responses from all models on TriviaQA:

```bash
# Using Modal GPUs (recommended, ~$10-15 in credits)
python scripts/01_generate_responses.py --use-modal --num-samples 500

# Or local inference (slower, for testing)
python scripts/01_generate_responses.py --local --num-samples 50
```

This creates `data/train_results.json` and `data/test_results.json`.

### Step 2: Train ERP Probes

Train linear probes for Expected Reward Prediction:

```bash
python scripts/02_train_erp.py
```

This creates `outputs/erp_predictor.pkl`.

### Step 3: Run Cascade Experiments

Run cascade routing with different quality estimators:

```bash
# With Modal for semantic entropy (faster)
python scripts/03_run_cascade.py --use-modal

# Or local (slower)
python scripts/03_run_cascade.py
```

This creates `outputs/cascade_results.json`.

### Step 4: Evaluate and Plot

Generate cost-quality curves and summary statistics:

```bash
python scripts/04_evaluate.py
```

This creates:
- `outputs/cost_quality_curve.png` - Visualization
- `outputs/evaluation_summary.json` - Summary metrics

## Project Structure

```
.
├── src/
│   ├── cascade/
│   │   ├── __init__.py
│   │   ├── config.py              # Model configs, paths, hyperparameters
│   │   ├── data.py                # TriviaQA loading and formatting
│   │   ├── inference.py           # Modal-based batched inference
│   │   ├── erp.py                 # Expected Reward Prediction
│   │   ├── semantic_entropy.py    # Semantic entropy computation
│   │   ├── quality_computers.py   # QualityComputer implementations
│   │   ├── cost_computer.py       # Token-based cost estimation
│   │   └── evaluation.py          # Cost-quality AUC curves
│   └── modal_app.py               # Modal deployment for GPU inference
├── scripts/
│   ├── 01_generate_responses.py   # Generate model responses
│   ├── 02_train_erp.py            # Train ERP linear probes
│   ├── 03_run_cascade.py          # Run cascade experiments
│   └── 04_evaluate.py             # Generate results and plots
├── related-works/                 # Reference implementations
│   ├── cascade-routing/           # Dekoninck et al.
│   ├── semantic_uncertainty/      # Farquhar et al.
│   └── long_hallucinations/       # Paragraph-length SE
├── data/                          # Generated data (gitignored)
├── outputs/                       # Experiment outputs (gitignored)
├── requirements.txt
└── README.md
```

## Key Components

### Expected Reward Prediction (ERP)

Located in `src/cascade/erp.py`:
- Embeds prompts using `sentence-transformers/all-MiniLM-L6-v2`
- Trains per-model Ridge regression probes
- Predicts accuracy from prompt embeddings before model execution

### Semantic Entropy

Located in `src/cascade/semantic_entropy.py`:
- Clusters sampled answers by semantic equivalence
- Uses DeBERTa-v2-xlarge-mnli for bidirectional entailment
- Computes entropy over cluster distribution as uncertainty signal

### Cascade Router Integration

Located in `src/cascade/quality_computers.py`:
- `ERPQualityComputer`: Uses ERP for ex-ante quality estimation
- `SemanticEntropyQualityComputer`: Uses SE for post-hoc estimation
- `CombinedQualityComputer`: Combines both signals

## Estimated Costs

| Component | Where | Cost |
|-----------|-------|------|
| Model inference (500 samples) | Modal GPU | ~$10-15 |
| DeBERTa entailment | Modal GPU | ~$2-5 |
| Prompt embedding | Local (MacBook) | Free |
| ERP training | Local | Free |

**Total**: ~$15-20 in Modal credits for the minimal proof-of-concept.

## Configuration

Edit `src/cascade/config.py` to modify:
- Model pool (default: Llama 3.2-1B, 3.2-3B, 3.1-8B)
- Number of samples (default: 500)
- Number of generations for SE (default: 5)
- Lambda values for cascade routing

## License

MIT

