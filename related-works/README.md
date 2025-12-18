# Related Works

This directory contains reference implementations for the three core pieces of our project **“Learning When to Scale: Adaptive Cascades for Efficient LLM Inference”**:

- **`cascade-routing/`** – Optimal routing, cascading, and cascade routing for LLMs.
- **`semantic_uncertainty/`** – Semantic entropy for sentence-length generations and hallucination detection.
- **`long_hallucinations/`** – Semantic entropy and confabulation detection for paragraph-length generations.

The goal is **not** to modify these repos heavily, but to:

1. Reproduce key baselines from the corresponding papers.
2. Extract reusable components (routers, uncertainty estimators, evaluation scripts).
3. Plug them into our own adaptive cascade experiments.

---

## `cascade-routing/` – Optimal routing & cascade routing

**Paper:** *A Unified Approach to Routing and Cascading for LLMs* (Dekoninck et al., ICML 2025).

### What this repo gives us

- Implementations of:
  - **Routing** policies that choose a model per query by maximizing a quality–cost tradeoff using estimated quality and cost.
  - **Cascading** as sequential routing over “supermodels” formed by running prefixes of a model chain.
  - **Cascade routing**, which generalizes both routing and cascading and is provably optimal under their assumptions.
- Experiment code for:
  - **RouterBench / SWE-Bench–style** evaluations and AUC cost–quality curves.
  - Ablations over **ex-ante vs post-hoc** quality estimation noise.
- Infrastructure for:
  - Treating quality and cost estimators as **pluggable modules**.
  - Sweeping over a **budget parameter λ** and computing cost–quality tradeoff curves.

### How we will use it

- As the **base implementation** of routing / cascading / cascade-routing in this project.
- To plug in **our own quality estimators**:
  - Ex-ante: expected reward prediction (ERP) on prompts.
  - Post-hoc: semantic-entropy-based uncertainty from the Farquhar repos.
- To reuse their **evaluation protocol** (AUC over the cost–quality frontier) as our primary metric.
- As a **sanity-check baseline**: we can rerun their original estimators and compare against our ERP + semantic-entropy variants.

When browsing the code, the most relevant pieces are the modules that implement:

- The optimal routing rule based on a tradeoff score τᵢ(x, λ) = estimated_qualityᵢ(x) − λ · estimated_costᵢ(x) (Algorithm 1 in the paper).
- The optimal cascading algorithm that treats a cascade as sequential routing over supermodels (Algorithm 2).
- The cascade-routing algorithm over supermodels with **negative marginal gain** pruning (Algorithm 3).

These are the components we intend to wrap with our own estimators rather than rewriting from scratch.

---

## `semantic_uncertainty/` – Semantic entropy for sentence-length answers

**Paper:** *Detecting hallucinations in large language models using semantic entropy* (Farquhar et al., Nature 2024).

### What this repo gives us

- Code to compute **semantic entropy** for **short-phrase and sentence-length** LLM outputs:
  - Sample multiple answers y₁,…,y_K to a question x.
  - Cluster answers into **semantic equivalence classes** via bidirectional entailment / NLI checks.
  - Estimate a distribution over clusters and compute **entropy over meanings**, not raw token sequences.
- Implementations of:
  - A **probability-based** estimator (uses token log-probs).
  - A **discrete** estimator that only needs samples (for black-box models).
- Evaluation pipelines for:
  - QA datasets such as TriviaQA, SQuAD, BioASQ, NQ-Open, and SVAMP.
  - Metrics including **AUROC** and **AURAC** (rejection-accuracy) for confabulation detection.

### How we will use it

In our cascade system, semantic entropy is our primary **post-hoc uncertainty signal** u(x, y) for **short answers**:

- Use this repo’s implementation as a drop-in module that, given a model and prompt x:
  - generates K samples,
  - computes semantic entropy H_sem(x),
  - returns a scalar uncertainty score.
- Plug H_sem(x) into:
  - Cascade stopping rules (“escalate to a larger model if semantic entropy > threshold”).
  - The **post-hoc quality estimators** inside the cascade-routing codebase.
- Reuse their evaluation scripts to sanity-check our semantic-entropy implementation before integrating it into our cascades.

In practice, we’ll likely expose a small wrapper around this repo that turns:

```python
(x, model) -> semantic_entropy_score
````

so it can be called cleanly from inside the cascade-routing policy.

---

## `long_hallucinations/` – Semantic entropy for long-form generations

**Paper:** Long-form / biography experiments accompanying Farquhar et al. (FactualBio and paragraph-length confabulations).

### What this repo gives us

* A pipeline for applying **semantic entropy to paragraph-length text**:

  * Decompose a generated paragraph into **factoids** / atomic claims.
  * For each factoid, automatically generate questions that the factoid could answer.
  * Resample answers, cluster by meaning, and compute semantic entropy *per factoid*.
* Implementations of:

  * The **discrete semantic entropy** estimator specialized to long-form generations.
  * Dataset and scripts for the **FactualBio** experiments (GPT-4 biographies).
* Tooling for:

  * Aggregating per-fact scores into an overall **uncertainty score** for a passage.
  * Comparing against baselines like **P(True)** and self-check prompts.

### How we will use it

This repo is our template for **post-hoc uncertainty on long-form answers**, which we need whenever our cascade returns multi-sentence reasoning or reports:

* Reuse their **factoid decomposition + question generation** scheme as-is or with minor modifications.
* Compute **per-fact semantic entropy**, then aggregate into:

  * A global scalar uncertainty for cascade decisions.
  * Optional **span-level flags** indicating which parts of an answer are unreliable.
* Plug this into cascade-routing in the same way as the short-answer semantic entropy, but for tasks where answers are paragraphs instead of single sentences.

---

## How these repos fit into the overall project

Our project proposal defines an **adaptive LLM cascade system** that, for each query, trades off expected reward against compute cost using:

* **Ex-ante routing** via **Expected Reward Prediction (ERP)** – a linear probe on prompt embeddings trained to predict each model’s expected reward on that prompt. 
* **Post-hoc uncertainty / confabulation detection** via **semantic entropy** (short- and long-form). 
* **A unified framework for routing, cascading, and cascade-routing** as theoretically optimal model-selection strategies under a cost budget. 

Within that picture:

* `cascade-routing/` supplies the **decision policies** and cost–quality evaluation harness we’ll use for our cascades.
* `semantic_uncertainty/` and `long_hallucinations/` supply the **post-hoc uncertainty estimators** that determine when to escalate within the cascade.
* Our own code (outside this folder) will implement the **ERP predictors**, integrate them as ex-ante quality estimators, and run the end-to-end experiments outlined in the project proposal. 
