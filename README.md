# Amazon ML Challenge 2026 — Business Entity Resolution

This repository contains an end-to-end Machine Learning pipeline for the **Amazon ML Challenge 2026 Business Entity Resolution (ER)** competition.

The objective is to resolve business entities across three independent, noisy data sources (`Source 1`, `Source 2`, and `Source 3`) across the **US**, **India**, and **France** (an open-set country present only in the test set). Performance is evaluated using the macro-averaged $F_{0.5}$ score, placing heavy emphasis on precision and accurate singleton identification.

---

## Repository Structure

```
AmznML2026/
├── dataset/
│   ├── train/                   # train_source1.tsv, train_source2.tsv, train_source3.tsv, train_ground_truth.tsv
│   └── test/                    # test_source1.tsv, test_source2.tsv, test_source3.tsv
├── src/
│   └── business_entity_resolution/
│       ├── blocking/            # Candidate blocking and indexing engine
│       │   ├── __init__.py
│       │   └── blocker.py       # BlockingIndex & CandidateBlocker
│       ├── models/              # Feature extraction and ML matching
│       │   ├── __init__.py
│       │   ├── features.py      # PairwiseFeatureExtractor (RapidFuzz, n-grams, tokens)
│       │   └── matcher.py       # EntityMatcher (LightGBM) & ThresholdOptimizer (Macro F_0.5)
│       ├── preprocessing/       # Normalization and cleaning utilities
│       │   ├── __init__.py
│       │   └── normalize.py     # EntityNormalizer, legal suffix, house number & postal parsing
│       ├── evaluation/          # Official evaluation metrics
│       │   ├── __init__.py
│       │   └── metrics.py       # Exact macro F_0.5 score calculation & singleton evaluation
│       └── pipeline.py          # Complete end-to-end EntityResolutionPipeline
├── notebooks/
│   └── colab_training_runner.ipynb  # Interactive Google Colab notebook for remote training & inference
├── tests/                       # Unit tests (18 tests passing)
│   ├── test_blocking.py
│   ├── test_features.py
│   ├── test_pipeline.py
│   ├── test_normalize.py
│   └── test_metrics.py
├── utils/
│   └── validate_submission.py   # Official submission schema validator
├── output/                      # Generated submission files (matching_results.tsv, candidate_pairs.tsv)
├── run_pipeline.py              # Single-script CLI runner for training and inference
├── requirements.txt             # Pinned dependencies
├── Documentation_template.md    # Methodology write-up template
└── README.md
```

---

## Quick Start: Single-Script Runner (`run_pipeline.py`)

The pipeline can be executed from a single runner script on local workstations or on Google Colab.

### 1. Fast Prototyping Run (Verify Pipeline in ~15 Seconds)
```bash
python run_pipeline.py --mode all --sample-size 500 --max-target-rows 2000 --output-dir output
```

### 2. Full End-to-End Training & Prediction
```bash
python run_pipeline.py --mode all --data-dir dataset --output-dir output
```

### 3. Training Only (Save Checkpoint & Threshold)
```bash
python run_pipeline.py --mode train --output-dir output --model-path output/model.joblib
```

### 4. Test Set Inference Only (Using Saved Checkpoint)
```bash
python run_pipeline.py --mode predict --model-path output/model.joblib --output-dir output
```

### 5. Validate Output Files
```bash
python run_pipeline.py --mode validate
```
Or directly using the official validator:
```bash
python utils/validate_submission.py \
    --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv \
    --test-dir dataset/test
```

---

## Google Colab Training (Zero-Manual-Upload Workflow)

Offload heavy model training and inference to **Google Colab** (free T4 GPU) without manually uploading gigabytes to Google Drive:

1. Open [`notebooks/colab_training_runner.ipynb`](notebooks/colab_training_runner.ipynb) in Google Colab.
2. (Recommended) Add your GitHub Personal Access Token to Colab Secrets (**🔑 icon** on left sidebar -> `GITHUB_TOKEN`).
3. Follow the numbered cells in the notebook:
   - **Step 1**: Verify GPU runtime (`!nvidia-smi`).
   - **Step 2**: Automatically clone or pull your private repository (`dhruvbansalup/AmazonMLChallange2026`).
   - **Step 3**: Stream and extract `6ab10eb3b23ba_student_resource.zip` directly from the CDN to `dataset/` (~15s).
   - **Step 4**: Install dependencies (`requirements.txt`, PyTorch, Transformers).
   - **Step 5**: Run full training (GBDT or Transformer/Hybrid ensemble).
   - **Step 6**: Run test inference (`output/matching_results.tsv` and `output/candidate_pairs.tsv`).
   - **Step 7**: Run the official submission validator (`utils/validate_submission.py`).
   - **Step 8**: Package and automatically download `submission_package.zip`.

See [docs/colab_guide.md](docs/colab_guide.md) for detailed instructions and a 1-cell bootstrap snippet.

---

## Technical Architecture

### 1. Candidate Blocking Engine (`blocking/blocker.py`)
- **Country Partitioning**: Partitions candidate indexing strictly by country (`US`, `India`, `France`), eliminating cross-country noise and reducing candidate search space by $3\times$.
- **Rare-Token & Character 3-gram Index**: Indexes non-generic business tokens and character 3-grams with IDF weighting.
- **Postal Code & House Number Matching**: Boosts candidates sharing identical postal codes and street numbers.
- **Top-K Candidate Budgeting**: Caps candidate lists per Source 1 entity (default $K=25$), guaranteeing manageable candidate files and high recall ($\ge 85\%$).

### 2. Pairwise Feature Engineering (`models/features.py`)
Computes 22 pairwise features per candidate pair:
- **Name Signals**: Exact match, RapidFuzz token sort ratio, token set ratio, Levenshtein ratio, token Jaccard, character 3-gram Jaccard, base name match (legal suffixes stripped), legal suffix compatibility.
- **Address Signals**: Full address RapidFuzz ratios, standardized address token Jaccard, house number exact match, postal code exact match.
- **Structural Signals**: Source indicator (`S2` vs `S3`), country match, and reciprocal candidate rank.

### 3. Supervised Matcher & Threshold Optimization (`models/matcher.py`)
- **LightGBM Classifier**: Trained on candidate positive and negative pairs.
- **Macro $F_{0.5}$ Threshold Calibration**: Grid-searches for optimal decision threshold $\tau$ directly on held-out validation sets.
- **Singleton Guard**: Prevents false merges by requiring high confidence before predicting matches; singletons default to empty predictions, earning full 1.0 credit.

---

## Running Unit Tests

Run the complete unit test suite (18 tests):
```bash
python -m unittest discover -s tests
```
All tests verify normalization, blocking recall bounds, feature extraction, metric accuracy, and pipeline round-tripping.