# Google Colab Execution Guide

This guide explains how to offload heavy training and test inference to **Google Colab** while continuing local development.

---

## Why Use Google Colab?

- **Compute & RAM Offloading**: Training and candidate blocking over 12+ million records can consume 8-12 GB RAM. Running on Colab keeps your local workstation responsive.
- **Pre-configured High-Speed Linux Environment**: Colab runs fast multicore CPUs and provides quick I/O.
- **Seamless Export**: Directly validates and zips the submission package on the cloud for immediate upload to the competition portal.

---

## Method 1: Using the Interactive Notebook (Recommended)

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **Upload** and upload `notebooks/colab_training_runner.ipynb` from your project folder.
3. Follow the numbered cells in the notebook:
   - **Cell 1**: Mount Google Drive where your repository or datasets reside.
   - **Cell 2**: Install dependencies (`rapidfuzz`, `lightgbm`, `scikit-learn`, `pandas`, `numpy`, `tqdm`).
   - **Cell 3**: (Optional) Run a 10,000-sample quick verification run in ~1 minute.
   - **Cell 4**: Execute full model training and threshold tuning.
   - **Cell 5**: Execute full test set inference.
   - **Cell 6**: Run `utils/validate_submission.py` to confirm zero formatting errors.
   - **Cell 7**: Create `submission_package.zip` for download.

---

## Method 2: Running via Colab Terminal or Code Cells

If running via command cells in Colab, use these commands:

### 1. Mount Google Drive
```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/AmazonMLChallange2026/AmznML2026
```

### 2. Install Required Packages
```bash
!pip install --upgrade pip
!pip install rapidfuzz lightgbm scikit-learn pandas numpy tqdm joblib
```

### 3. Run Pipeline via `run_pipeline.py`

#### A. Fast Prototyping Run (Verify Pipeline in ~15 Seconds)
```bash
!python run_pipeline.py --mode all --sample-size 500 --max-target-rows 2000 --output-dir output
```

#### B. Full End-to-End Run
```bash
!python run_pipeline.py --mode all --data-dir dataset --output-dir output
```

#### C. Training Only (Save Checkpoint & Threshold)
```bash
!python run_pipeline.py --mode train --top-k 25 --n-estimators 300 --output-dir output
```

#### D. Prediction Only (Load Saved Checkpoint)
```bash
!python run_pipeline.py --mode predict --model-path output/model.joblib --output-dir output
```

---

## Validating and Zipping Outputs

### 1. Validate Formats
```bash
!python utils/validate_submission.py \
    --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv \
    --test-dir dataset/test
```

### 2. Create the Submission Archive
```bash
!zip -r submission_package.zip \
    output/matching_results.tsv \
    output/candidate_pairs.tsv \
    src/ \
    run_pipeline.py \
    README.md \
    requirements.txt \
    Documentation_template.md
```

You can then download `submission_package.zip` directly from Colab's file explorer.
