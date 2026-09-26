# Business Entity Resolution — Documentation

Welcome to the technical documentation for the **Amazon ML Challenge 2026 Business Entity Resolution** codebase.

---

## Table of Contents

1. [Architecture & System Design](architecture.md)
   - End-to-end data flow and component diagram
   - Modular breakdown of preprocessing, blocking, feature extraction, modeling, and evaluation
   - Key engineering decisions and trade-offs

2. [Pipeline Execution Steps](pipeline_steps.md)
   - Step-by-step lifecycle from raw TSV ingestion to submission package generation
   - Candidate blocking and indexing mechanics
   - Supervised pairwise training and negative sampling
   - Macro $F_{0.5}$ decision threshold calibration
   - Test set inference and format validation

3. [Google Colab Execution Guide](colab_guide.md)
   - How to offload heavy training and inference to Google Colab
   - Running the single-script runner (`run_pipeline.py`)
   - Drive mounting, dependency installation, and fast prototyping
   - Validating outputs with `utils/validate_submission.py` and packaging the final zip

---

## Problem Summary

In large-scale commercial platforms, business identity data arrives from multiple independent sources (`Source 1`, `Source 2`, and `Source 3`) with noisy and inconsistent fields.

- **Reference Source**: `Source 1` is deduplicated.
- **Target Sources**: `Source 2` and `Source 3`.
- **Match Multiplicity**: A Source 1 entity may match zero, one, or multiple records across Source 2 and 3.
- **Geographic Coverage**: Training data covers `US` and `India`. Test data introduces `France` as an unseen open-set country.
- **Evaluation Metric**: Macro-averaged $F_{0.5}$ score across all Source 1 entities:
  $$F_{0.5} = \frac{1.25 \times \text{Precision} \times \text{Recall}}{0.25 \times \text{Precision} + \text{Recall}}$$
  Singletons (entities with zero matches) earn 1.0 when correctly identified and 0.0 when any false match is predicted.
