# Google Colab Execution Guide — Zero-Manual-Upload Workflow

This guide explains how to train models and run test inference on **Google Colab** with **zero manual Drive uploads**:
- Directly clones your private repository: `https://github.com/dhruvbansalup/AmazonMLChallange2026/`
- Automatically streams and extracts the 1.09 GB dataset zip from CDN: `https://cdn.unstop.com/files/6ab10eb3b23ba_student_resource.zip`
- Verifies files, trains models (GBDT, Transformer, or SOTA Hybrid), and validates the submission package for instant download.

---

## 🔑 One-Time Setup: GitHub Access Token in Colab

Because your repository is private, Colab needs permission to clone it:

1. Generate a **Personal Access Token (PAT)** on GitHub:
   - Go to [github.com/settings/tokens](https://github.com/settings/tokens).
   - Click **Generate new token (classic)** -> Check the **repo** scope -> Click **Generate token**.
   - Copy the generated token (`ghp_...`).
2. Add it to **Google Colab Secrets**:
   - Open [Google Colab](https://colab.research.google.com/).
   - In the left sidebar, click the **Secrets** icon (🔑 key symbol).
   - Click **Add new secret**:
     - **Name**: `GITHUB_TOKEN`
     - **Value**: *(paste your token here)*
   - Toggle **Notebook access** to **ON**.

*(Note: If you prefer not to save it in Secrets, the runner will automatically prompt you securely in the notebook).*

---

## Method 1: Using the Interactive Notebook (Recommended)

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **Upload** and upload `notebooks/colab_training_runner.ipynb`.
3. Set GPU runtime: **Runtime -> Change runtime type -> Hardware accelerator -> T4 GPU** (or A100).
4. Run the numbered steps in order:
   - **Step 1**: Check GPU acceleration (`!nvidia-smi`).
   - **Step 2**: Clone or pull your private repository (`dhruvbansalup/AmazonMLChallange2026`).
   - **Step 3**: Download and extract `6ab10eb3b23ba_student_resource.zip` directly into `dataset/` (~15 seconds).
   - **Step 4**: Install project dependencies (`requirements.txt`, `transformers`, `torch`).
   - **Step 5**: (Optional) Run a 5,000-entity fast prototyping run (~1 minute).
   - **Step 6**: Execute full model training (GBDT or Hybrid Transformer Cross-Encoder).
   - **Step 7**: Run full test inference (`matching_results.tsv` and `candidate_pairs.tsv`).
   - **Step 8**: Run official submission validation (`utils/validate_submission.py`).
   - **Step 9**: Package `submission_package.zip` and automatically download to your computer.
   - **Step 10**: (Optional) Backup model checkpoint to Google Drive.

---

## Method 2: Blank Colab Notebook Quickstart (1-Cell Bootstrap)

If you start with a completely empty Colab notebook, paste and run this single setup cell:

```python
# 1. Fetch token and clone private repository
import getpass, os, urllib.parse

try:
    from google.colab import userdata
    token = userdata.get('GITHUB_TOKEN')
except Exception:
    token = None

if not token:
    token = getpass.getpass("Enter GitHub Personal Access Token (PAT): ").strip()

auth_token = urllib.parse.quote(token, safe="")
!git clone -b main https://{auth_token}@github.com/dhruvbansalup/AmazonMLChallange2026.git
%cd AmazonMLChallange2026

# 2. Download and extract competition dataset directly from CDN
!python utils/download_dataset.py

# 3. Install dependencies
!pip install -q -r requirements.txt
!pip install -q transformers sentence-transformers accelerate
```

---

## Command Reference

### Automatic Dataset Downloader
```bash
# Downloads and extracts student_resource.zip into dataset/
python utils/download_dataset.py

# Keep the downloaded 1.09 GB zip file (by default it is deleted to save space)
python utils/download_dataset.py --keep-zip

# Force re-download even if files exist
python utils/download_dataset.py --force
```

### End-to-End Pipeline Execution (`run_pipeline.py`)

#### A. Fast Prototyping Run (Verify Pipeline in ~15 Seconds)
```bash
python run_pipeline.py --mode all --sample-size 500 --max-target-rows 2000 --output-dir output
```

#### B. Full GBDT Baseline Run
```bash
python run_pipeline.py --mode all --model-type gbdt --top-k 25 --n-estimators 300 --output-dir output
```

#### C. Full SOTA Hybrid Model Run (GBDT + Cross-Encoder)
```bash
python run_pipeline.py \
    --mode all \
    --model-type hybrid \
    --cross-encoder cross-encoder/ms-marco-MiniLM-L-6-v2 \
    --bi-encoder sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
    --transformer-epochs 2 \
    --top-k 25 \
    --n-estimators 300 \
    --output-dir output
```

#### D. Validate Generated Submissions
```bash
python utils/validate_submission.py \
    --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv \
    --test-dir dataset/test
```
