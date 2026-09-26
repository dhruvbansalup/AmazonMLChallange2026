# System Architecture & Technical Design

This document details the architectural layout, component interactions, and data flow of the Business Entity Resolution pipeline.

---

## High-Level Architecture Diagram

```mermaid
flowchart TD
    subgraph Data Layer
        A1["Train Source 1 (Reference)"]
        A2["Train Source 2 & 3 (Targets)"]
        A3["Train Ground Truth"]
        T1["Test Source 1"]
        T2["Test Source 2 & 3"]
    end

    subgraph Preprocessing & Normalization
        B1["EntityNormalizer"]
        B2["Unicode & Whitespace Cleaning"]
        B3["Legal Suffix Extraction (US, IN, FR)"]
        B4["Postal Code & House Number Extraction"]
    end

    subgraph Blocking & Candidate Generation
        C1["Country Partitioning (US, India, France)"]
        C2["Inverted Token & 3-Gram Index"]
        C3["Postal Code Matching Index"]
        C4["Top-K Candidate Selection (K=25)"]
    end

    subgraph Pairwise Feature Engineering
        D1["RapidFuzz String Similarities (Ratio, Token Sort, Token Set)"]
        D2["Token & 3-Gram Jaccard Metrics"]
        D3["House Number & Postal Code Compatibility"]
        D4["Structural Signals (Source Flag, Country, Reciprocal Rank)"]
    end

    subgraph Supervised Modeling & Calibration
        E1["LightGBM Pairwise Classifier"]
        E2["Negative Subsampling Engine"]
        E3["ThresholdOptimizer (Macro F_0.5 Calibration)"]
        E4["Singleton Decision Margin Guard"]
    end

    subgraph Output & Verification
        F1["output/candidate_pairs.tsv"]
        F2["output/matching_results.tsv"]
        F3["Submission Validator (utils/validate_submission.py)"]
    end

    A1 & A2 --> B1
    T1 & T2 --> B1
    B1 --> B2 & B3 & B4

    B2 & B3 & B4 --> C1
    C1 --> C2 & C3
    C2 & C3 --> C4

    C4 --> D1 & D2 & D3 & D4
    A3 --> E2

    D1 & D2 & D3 & D4 --> E1
    E2 --> E1
    E1 --> E3
    E3 --> E4

    E4 --> F1 & F2
    F1 & F2 --> F3
```

---

## Architectural Decomposition

### 1. Preprocessing & Normalization (`src/business_entity_resolution/preprocessing/normalize.py`)
- **`clean_text`**: Strips diacritics / accents, normalizes Unicode symbols, standardizes punctuation, expands ampersands (`&` -> `and`), and trims whitespace.
- **Legal Suffix Stripping**: Identifies country-specific legal structures:
  - **US**: Inc, Corp, LLC, LLP, PC, Ltd.
  - **India**: Pvt Ltd, Private Limited, LLP, OPC, Enterprises, Associates.
  - **France**: SARL, SAS, SASU, SA, EURL, SNC, SCI.
  Extracts the `base_name` to allow matching even when one record abbreviates or omits legal corporate designations.
- **Address Standardization**: Expands standard road/street abbreviations (`st` -> `street`, `rd` -> `road`, `ave` -> `avenue`, `blvd` -> `boulevard`, etc.).
- **Numeric & Postal Extraction**: Extracts 5-digit US zips, 6-digit Indian PIN codes, and 5-digit French postal codes using regex patterns.

---

### 2. Candidate Blocking Engine (`src/business_entity_resolution/blocking/blocker.py`)
Comparing every Source 1 entity against 10+ million target entities is computationally impossible ($\mathcal{O}(N \times M) \approx 10^{13}$ comparisons). The candidate blocking engine narrows the search space to a high-recall candidate pool ($\mathcal{O}(N \times K)$, $K \le 25$).

- **Strict Country Partitioning**: Target indices are isolated by `country`. An entity registered in `India` is never compared against records in the `US` or `France`. This immediately achieves a $3\times$ reduction in candidate search space with zero recall loss.
- **Inverted Indexing**:
  - Drops generic business stopwords ("company", "ltd", "enterprises", "solutions", etc.).
  - Builds postings lists mapping informative name tokens to target entity IDs.
  - Weights postings lists with Inverse Document Frequency (IDF) so rare business tokens produce higher candidate scores.
- **Character 3-Gram Indexing**: Supports resilient matching across typos, spelling discrepancies, and phonetic transliterations (especially valuable for French and Indian company names).
- **Postal Code Matching**: Records sharing an exact postal code receive an index boost.
- **Top-K Candidate Budgeting**: Retains up to $K=25$ highest-scoring candidate targets per Source 1 entity, ensuring strict compliance with candidate constraints and providing the candidate set required for `candidate_pairs.tsv`.

---

### 3. Pairwise Feature Engineering (`src/business_entity_resolution/models/features.py`)
For every candidate pair $(S_1, S_i)$, the feature extractor computes 22 signals:

| Feature Index | Feature Name | Description | Signal Value |
|---|---|---|---|
| 0 | `name_exact_match` | Exact string equality of normalized names | Direct true match indicator |
| 1 | `name_fuzz_ratio` | Levenshtein similarity via RapidFuzz | Character edit distance |
| 2 | `name_token_sort_ratio` | Token-sorted fuzzy ratio | Word reordering invariance |
| 3 | `name_token_set_ratio` | Token set fuzzy ratio | Substring & extra token invariance |
| 4 | `name_token_jaccard` | Word token intersection over union | Lexical overlap |
| 5 | `name_char3gram_jaccard` | Character 3-gram Jaccard similarity | Substring typo resilience |
| 6 | `name_len_diff_ratio` | Normalized absolute length difference | Length compatibility |
| 7 | `name_base_match` | Match on names with legal suffixes stripped | Corporate suffix invariance |
| 8 | `legal_suffix_match` | Compatibility of detected corporate forms | Entity type consistency |
| 9 | `address_fuzz_ratio` | Levenshtein similarity on cleaned address | Address text similarity |
| 10 | `address_token_sort_ratio` | Token sort ratio on cleaned address | Component reordering invariance |
| 11 | `address_token_set_ratio` | Token set ratio on cleaned address | Partial address invariance |
| 12 | `address_token_jaccard` | Standardized address token Jaccard | Landmark & street token overlap |
| 13 | `address_char3gram_jaccard` | Address character 3-gram Jaccard | Typo resilience in street names |
| 14 | `address_len_diff_ratio` | Normalized address length difference | Address detail disparity |
| 15 | `house_number_match` | Match status of street / municipal numbers | Building-level identity |
| 16 | `postal_code_match` | Match status of extracted postal codes | Geographic zone identity |
| 17 | `combined_token_jaccard` | Jaccard across combined name + address | Full record lexical overlap |
| 18 | `is_source2` | Binary flag for target source prefix `S2-` | Source-specific bias modeling |
| 19 | `is_source3` | Binary flag for target source prefix `S3-` | Source-specific bias modeling |
| 20 | `country_match` | Binary flag for country equality | Geographic consistency |
| 21 | `reciprocal_rank` | $1.0 / \text{rank}$ from blocking engine | Blocker confidence prior |

---

### 4. Supervised Matcher & Threshold Optimizer (`src/business_entity_resolution/models/matcher.py`)
- **LightGBM Classifier**: Trained using gradient-boosted decision trees (`objective="binary"`, `subsample=0.8`, `colsample_bytree=0.8`).
- **Precision-Heavy Optimization**: In $F_{0.5}$, Precision has $2\times$ the weight of Recall:
  - Merging two different businesses (False Positive) severely degrades the score.
  - Missing a match (False Negative) is penalized much less severely.
- **Singleton Guard**: Singletons (entities with no true matches) earn 1.0 if empty and 0.0 if any match is predicted. If the top candidate probability falls below the calibrated threshold $\tau^*$, the entity is classified as a singleton (empty list).

---

### 5. Neural Transformer Models (`src/business_entity_resolution/models/transformer_encoder.py`)
- **Multilingual Bi-Encoder (`EntityBiEncoder`)**:
  - Encodes formatted entity sequences (`Business: {name} | Address: {address} | Country: {country}`) into dense 384-dimensional L2-normalized representations using `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache 2.0, 117M parameters).
  - Robust across US, India (Hindi transliterations), and France (open-set test set).
  - Cosine similarity between embeddings provides a dense semantic matching score.
- **Deep Cross-Encoder Re-ranker (`EntityCrossEncoder`)**:
  - Concatenates pairs through deep bidirectional cross-attention: `[CLS] Entity A [SEP] Entity B [SEP]`.
  - Captures complex token-to-token interactions between noisy names, misspelled address tokens, abbreviations, and landmark descriptions.
  - Generates calibrated match probability $P(\text{match})$.

---

### 6. State-of-the-Art Hybrid Multi-Modal Ensembling (`src/business_entity_resolution/models/hybrid_matcher.py`)
- **`HybridEntityMatcher`**:
  Combines the high-throughput, structured lexical/phonetic precision of LightGBM GBDT with the deep semantic understanding of Transformer Cross-Encoders:
  $$P_{\text{hybrid}} = w_{\text{gbdt}} \cdot P_{\text{gbdt}} + w_{\text{trans}} \cdot P_{\text{transformer}}$$
- **Macro $F_{0.5}$ Tuning**: The hybrid decision threshold is calibrated specifically on the held-out validation set to optimize the precision-weighted macro $F_{0.5}$ objective.

---

### 7. Pipeline Orchestration & Execution (`src/business_entity_resolution/pipeline.py` & `run_pipeline.py`)
- Class `EntityResolutionPipeline` encapsulates the full lifecycle (`fit`, `predict`, `save`, `load`), supporting `--model-type gbdt`, `--model-type hybrid`, and `--model-type transformer`.
- The runner script `run_pipeline.py` exposes a clean command-line interface with sub-sampling support, unbuffered real-time logging, and automatic submission validation via `utils/validate_submission.py`.

