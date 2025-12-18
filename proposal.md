# Learning When to Scale: Adaptive Cascades for Efficient LLM Inference

## Background and Motivation

Deploying large language models (LLMs) in production environments poses a fundamental cost–accuracy tradeoff. Small models offer fast and inexpensive inference but are prone to hallucinations, inconsistencies, or failure on complex tasks; conversely, large models are more robust and accurate but prohibitively costly to query on every prompt. An ideal system would dynamically allocate computational resources—using lightweight models for easy queries and escalating to stronger ones only when necessary. This motivates the development of an *adaptive model cascade system* that can automatically determine the appropriate model for each query.

Such adaptive strategies could substantially improve the robustness and efficiency of LLM-based services. For example, user-facing assistants or retrieval-augmented systems could respond faster and at lower cost without sacrificing reliability on hard cases. However, this requires mechanisms to predict, *before generation*, how well a given model will perform on a given prompt or to detect, *after generation*, when a model’s answer is unreliable. The proposed project explores both of these axes—ex-ante routing based on expected reward prediction and post-hoc escalation based on uncertainty estimation—to design an empirically validated, cost-efficient cascade for LLM deployment.

## Key Related Work

### Expected Reward Prediction (ERP)

Hasanaliyev et al. (2025) introduce a linear-probe approach to predict the *expected reward* of a model on a given prompt without generating responses. Their findings show that expected reward can be linearly predicted from prompt embeddings with surprising accuracy, enabling inference-time model routing that improves reward while reducing computation. This work demonstrates that model-level performance can be anticipated from prompt-level features, laying the groundwork for efficient routing.

### Cascade Routing

Dekoninck et al. (2025) formalize both routing and cascading as optimization problems balancing quality and cost. They propose a unified *cascade routing* framework that generalizes both paradigms and achieves theoretical optimality under realistic assumptions. Experiments show that combining routing (ex-ante quality estimation) and cascading (post-hoc quality estimation) yields substantial gains—up to 14% on benchmarks such as SWE-Bench. This analysis underscores that accurate model quality estimation, both before and after generation, is the key driver of efficiency.

### Uncertainty and Hallucination Detection

Farquhar et al. (2024) present a method for detecting hallucinations using *semantic entropy*, which estimates uncertainty at the level of meaning rather than token sequence. Their approach identifies when a model’s answers are arbitrary or ungrounded, improving reliability across open-domain tasks. This forms the foundation for post-hoc confidence estimation within a cascade: if semantic entropy or similar uncertainty measures indicate low reliability, the system can escalate to a larger model.

Together, these works establish complementary tools—ex-ante reward prediction and post-hoc uncertainty estimation—that enable dynamic, optimal model selection.

## Problem Statement

The objective of this project is to design and evaluate an **adaptive LLM cascade system** that routes queries across a hierarchy of models to optimize performance under a fixed computational budget. The core research questions are:

* How accurately can we predict the expected reward or confidence of each model on a given prompt?
* How can these predictions be integrated into a unified routing–cascading policy?
* How does such a policy compare empirically to fixed-model baselines on cost, accuracy, and robustness metrics?

### Formulation

Let ( \pi_i ) denote model ( i ) with cost ( c_i(x) ) and expected reward

[
R_i(x) = \mathbb{E}_{y \sim \pi_i(y|x)}[r(x, y)].
]

The routing objective is to learn a function ( \rho(x) ) that selects the model maximizing:

[
R_i(x) - \lambda c_i(x),
]

where ( \lambda ) controls the tradeoff between performance and cost.

In the cascading setting, queries start at a small model and escalate if a post-hoc confidence function ( u(x, y) ) (e.g., semantic entropy) falls below a threshold.
