# Pipeline Execution Steps

This document outlines the step-by-step procedure followed by the pipeline during training, evaluation, inference, and submission generation.

---

## Process Flowchart

```mermaid
flowchart TD
    S1["Step 1: Ingest Raw TSVs & Holdout Split (15% Val)"]
    S2["Step 2: Build Partitioned Inverted Index on Targets (S2 + S3)"]
    S3["Step 3: Blocking Candidate Generation (Top-K per S1)"]
    S4["Step 4: Pairwise Feature Extraction & Balanced Negative Sampling"]
    S5["Step 5: Train Supervised LightGBM Matcher"]
    S6["Step 6: Grid Search Macro F_0.5 Threshold on Validation Split"]
    S7["Step 7: Checkpoint Model & Threshold to output/model.joblib"]
    S8["Step 8: Build Test Target Index (Including France Records)"]
    S9["Step 9: Streamed Test Inference -> candidate_pairs.tsv & matching_results.tsv"]
    S10["Step 10: Official Format Validation (utils/validate_submission.py)"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
    S7 --> S8 --> S9 --> S10
```

---

## Detailed Step-by-Step Breakdown

### Step 1: Ingestion and Validation Split
1. Reads `dataset/train/train_source1.tsv`, `dataset/train/train_source2.tsv`, and `dataset/train/train_source3.tsv` with explicit `sep="\t"`.
2. Reads `dataset/train/train_ground_truth.tsv` and maps each `source1_entity_id` to its set of true matching `entity_id`s (empty set represents singletons).
3. Holds out a random $15\%$ validation split of Source 1 entities for out-of-fold threshold tuning and blocking recall assessment.

### Step 2: Target Inverted Index Construction
1. Targets from Source 2 and Source 3 are parsed using `EntityNormalizer`.
2. Token frequencies are computed per country to identify and filter ubiquitous terms.
3. The inverted index stores postings lists for rare name tokens, character 3-grams, and postal codes partitioned by country (`US`, `India`).

### Step 3: Candidate Blocking
1. For each training Source 1 entity, the blocker looks up candidate target records in the same country.
2. Candidates are scored using token IDF weights + postal code match boosts.
3. Top-$K$ ($K=25$) candidate target IDs are kept for each Source 1 entity.
4. Recall of ground-truth links within the top-$K$ candidates is measured on the validation split.

### Step 4: Pairwise Feature Extraction & Negative Sampling
1. For each Source 1 entity in the training split:
   - Positive pairs are formed from ground truth links present in candidate lists.
   - Negative pairs are sampled from candidate IDs that are not in the ground truth at a controlled ratio (default $3:1$ negative-to-positive ratio).
2. The `PairwiseFeatureExtractor` computes 22 features per pair (RapidFuzz string metrics, token Jaccards, postal/house number matches, source flags, and rank features).

### Step 5: Supervised Model Training
1. A gradient-boosted decision tree (`LGBMClassifier`) is fitted on the pairwise feature matrix $(X, y)$.
2. The model learns non-linear decision boundaries balancing name similarity, address similarity, and structural metadata.

### Step 6: Macro $F_{0.5}$ Decision Threshold Calibration
1. Candidates for all validation Source 1 entities are evaluated through the trained model to obtain match probabilities $P(\text{match} \mid S_1, T)$.
2. A grid search over candidate thresholds $\tau \in [0.35, 0.95]$ evaluates macro $F_{0.5}$ across all validation entities using `src/business_entity_resolution/evaluation/metrics.py`.
3. The threshold $\tau^*$ achieving the highest macro $F_{0.5}$ is saved into the pipeline configuration.
4. Singletons with all candidate probabilities below $\tau^*$ receive an empty match list, successfully securing full 1.0 credit.

### Step 7: Checkpoint Serialization
1. The trained model, optimal threshold $\tau^*$, and configuration are saved to `output/model.joblib`.
2. Training metrics, blocking recall, and validation scores are recorded in `output/training_summary.json`.

### Step 8: Test Index Construction
1. Reads `dataset/test/test_source2.tsv` and `dataset/test/test_source3.tsv`.
2. Builds the test blocking index across all countries: `US`, `India`, and the zero-shot country **`France`**.

### Step 9: Streamlined Test Set Inference
1. For every entity in `dataset/test/test_source1.tsv`:
   - Retrieves candidates via the test blocker and writes them to `output/candidate_pairs.tsv`.
   - Extracts pairwise features for candidate pairs and scores them with the trained model.
   - Retains candidates with probability $P \ge \tau^*$ and writes them to `output/matching_results.tsv`.
   - If no candidates exceed $\tau^*$, an empty string is outputted (singleton).
2. Guarantees that every matched ID in `matching_results.tsv` strictly appears in `candidate_pairs.tsv`.

### Step 10: Submission Validation
1. Runs `utils/validate_submission.py` checking:
   - Exact TSV tab-delimiter formatting without commas.
   - Exact column headers (`source1_entity_id`, `matched_entity_ids` / `candidate_entity_ids`).
   - One-to-one presence of every Source 1 test entity.
   - Non-existence of duplicate IDs or self-matches.
   - Strict superset verification (matches $\subseteq$ candidates).
