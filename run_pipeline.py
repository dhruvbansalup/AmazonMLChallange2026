#!/usr/bin/env python3
"""
Business Entity Resolution — Single-Script Training & Inference Runner
ML Challenge 2026

Controls complete end-to-end model training, threshold tuning, and submission generation.
Designed to be executed effortlessly on Google Colab or local workstations.

Usage:
  # End-to-end training, prediction, and submission validation:
  python run_pipeline.py --mode all

  # Fast prototyping run with subsampling (e.g., 20,000 entities):
  python run_pipeline.py --mode all --sample-size 20000 --max-target-rows 100000

  # Train only:
  python run_pipeline.py --mode train --sample-size 50000

  # Predict test set only using saved model:
  python run_pipeline.py --mode predict --model-path output/model.joblib

  # Validate generated submission files:
  python run_pipeline.py --mode validate
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Optional
import joblib
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.business_entity_resolution.pipeline import EntityResolutionPipeline
from utils.download_dataset import ensure_dataset


def log(msg: str) -> None:
    """Print with immediate flush for real-time Colab and terminal logging."""
    print(msg, flush=True)


def load_dataset(
    data_dir: str,
    split: str = "train",
    sample_size: Optional[int] = None,
    max_target_rows: Optional[int] = None,
) -> dict:
    """Load tab-separated datasets for train or test split."""
    log(f"\n=======================================================")
    log(f" Loading {split.upper()} Datasets from {data_dir}/{split}")
    log(f"=======================================================")

    split_dir = os.path.join(data_dir, split)
    s1_path = os.path.join(split_dir, f"{split}_source1.tsv")
    s2_path = os.path.join(split_dir, f"{split}_source2.tsv")
    s3_path = os.path.join(split_dir, f"{split}_source3.tsv")

    if not os.path.exists(s1_path):
        log(f"Dataset files not found in '{split_dir}'. Attempting automatic download & extraction...")
        ensure_dataset(data_dir=data_dir)

    log(f"Reading {s1_path}...")
    if sample_size and sample_size > 0:
        s1_df = pd.read_csv(s1_path, sep="\t", nrows=sample_size * 2)
        if len(s1_df) > sample_size:
            s1_df = s1_df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        log(f"--> Subsampled S1 to {len(s1_df):,} entities for fast run.")
    else:
        s1_df = pd.read_csv(s1_path, sep="\t")

    target_nrows = max_target_rows if (max_target_rows and max_target_rows > 0) else None
    if target_nrows:
        log(f"Reading {s2_path} (limit {target_nrows:,} rows)...")
        s2_df = pd.read_csv(s2_path, sep="\t", nrows=target_nrows)
        log(f"Reading {s3_path} (limit {target_nrows:,} rows)...")
        s3_df = pd.read_csv(s3_path, sep="\t", nrows=target_nrows)
    else:
        log(f"Reading {s2_path}...")
        s2_df = pd.read_csv(s2_path, sep="\t")
        log(f"Reading {s3_path}...")
        s3_df = pd.read_csv(s3_path, sep="\t")

    data = {
        "s1": s1_df,
        "s2": s2_df,
        "s3": s3_df,
    }

    if split == "train":
        gt_path = os.path.join(split_dir, "train_ground_truth.tsv")
        log(f"Reading {gt_path}...")
        if sample_size and sample_size > 0:
            s1_set = set(s1_df["entity_id"])
            # Read ground truth and filter to selected S1 entities
            gt_df = pd.read_csv(gt_path, sep="\t")
            gt_df = gt_df[gt_df["source1_entity_id"].isin(s1_set)].reset_index(drop=True)
        else:
            gt_df = pd.read_csv(gt_path, sep="\t")
        data["ground_truth"] = gt_df

    log(f"Loaded {split} data: S1={len(s1_df):,}, S2={len(s2_df):,}, S3={len(s3_df):,}")
    return data


def run_validation_script(output_dir: str, data_dir: str) -> bool:
    """Execute official validate_submission.py check."""
    log(f"\n=======================================================")
    log(f" Running Official Submission Validator")
    log(f"=======================================================")

    matching_file = os.path.join(output_dir, "matching_results.tsv")
    candidate_file = os.path.join(output_dir, "candidate_pairs.tsv")
    test_dir = os.path.join(data_dir, "test")
    validator_script = os.path.join(PROJECT_ROOT, "utils", "validate_submission.py")

    cmd = [
        sys.executable,
        validator_script,
        "--matching", matching_file,
        "--candidate", candidate_file,
        "--test-dir", test_dir,
    ]

    log(f"Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    log("\n--- Validator Output ---")
    log(result.stdout)
    if result.stderr:
        log("--- Validator Errors ---")
        log(result.stderr)

    passed = result.returncode == 0
    if passed:
        log("[SUCCESS] Submission validation PASSED! Files are ready to upload.")
    else:
        log(f"[FAILED] Submission validation returned exit code {result.returncode}.")
    return passed


def main():
    parser = argparse.ArgumentParser(
        description="Run Business Entity Resolution Pipeline (Colab / Local)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["train", "predict", "all", "validate"],
        default="all",
        help="Pipeline execution mode",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="dataset",
        help="Root directory containing dataset/train and dataset/test",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory for predictions and validation reports",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="output/model.joblib",
        help="File path to save or load trained model checkpoint",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=0,
        help="Number of S1 records to sample for quick runs (0 for full)",
    )
    parser.add_argument(
        "--max-target-rows",
        type=int,
        default=0,
        help="Max target rows to load from S2/S3 (0 for full)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=25,
        help="Top-K candidates per Source 1 entity",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=250,
        help="Number of GBDT boosting trees",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.05,
        help="Learning rate for GBDT model",
    )
    parser.add_argument(
        "--model-type",
        choices=["gbdt", "hybrid", "transformer"],
        default="gbdt",
        help="Matching model architecture: 'gbdt' (LightGBM), 'hybrid' (GBDT + Cross-Encoder blend), or 'transformer' (Deep Cross-Encoder)",
    )
    parser.add_argument(
        "--cross-encoder",
        type=str,
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        help="HuggingFace model identifier for Transformer Cross-Encoder",
    )
    parser.add_argument(
        "--bi-encoder",
        type=str,
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        help="HuggingFace model identifier for Transformer Bi-Encoder",
    )
    parser.add_argument(
        "--transformer-epochs",
        type=int,
        default=2,
        help="Training epochs for Transformer fine-tuning",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.15,
        help="Validation split fraction for threshold calibration",
    )
    parser.add_argument(
        "--download-data",
        action="store_true",
        help="Automatically download and extract competition dataset if missing",
    )

    args = parser.parse_args()
    start_time = time.time()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.download_data:
        ensure_dataset(data_dir=args.data_dir)

    if args.mode == "validate":
        run_validation_script(args.output_dir, args.data_dir)
        return

    pipeline = EntityResolutionPipeline(
        model_type=args.model_type,
        top_k_candidates=args.top_k,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        cross_encoder_name=args.cross_encoder,
        bi_encoder_name=args.bi_encoder,
        transformer_epochs=args.transformer_epochs,
    )

    # 1. TRAIN PHASE
    if args.mode in ["train", "all"]:
        train_data = load_dataset(
            args.data_dir,
            split="train",
            sample_size=args.sample_size if args.sample_size > 0 else None,
            max_target_rows=args.max_target_rows if args.max_target_rows > 0 else None,
        )

        log("\n=======================================================")
        log(" Starting Training & Macro F_0.5 Threshold Tuning")
        log("=======================================================")

        fit_summary = pipeline.fit(
            train_s1_df=train_data["s1"],
            train_s2_df=train_data["s2"],
            train_s3_df=train_data["s3"],
            ground_truth_df=train_data["ground_truth"],
            val_frac=args.val_frac,
            verbose=True,
        )

        # Save model checkpoint
        pipeline.save(args.model_path)
        log(f"\n[Model Saved] Checkpoint written to {args.model_path}")

        # Save training & validation summary
        summary_path = os.path.join(args.output_dir, "training_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(fit_summary, f, indent=2, default=str)
        log(f"[Summary Saved] Training metrics written to {summary_path}")

        # Free train memory
        del train_data
        import gc; gc.collect()

    # 2. PREDICT PHASE
    if args.mode in ["predict", "all"]:
        if args.mode == "predict":
            log(f"Loading trained pipeline from {args.model_path}...")
            pipeline = EntityResolutionPipeline.load(args.model_path)

        test_data = load_dataset(
            args.data_dir,
            split="test",
            sample_size=args.sample_size if args.sample_size > 0 else None,
            max_target_rows=args.max_target_rows if args.max_target_rows > 0 else None,
        )

        log("\n=======================================================")
        log(" Starting Test Inference & Submission Generation")
        log("=======================================================")

        match_path, cand_path = pipeline.predict(
            test_s1_df=test_data["s1"],
            test_s2_df=test_data["s2"],
            test_s3_df=test_data["s3"],
            output_dir=args.output_dir,
            verbose=True,
        )

        # Free test memory
        del test_data
        import gc; gc.collect()

        # Run submission validation
        passed = run_validation_script(args.output_dir, args.data_dir)

    elapsed = time.time() - start_time
    log(f"\n=======================================================")
    log(f" All operations completed in {elapsed / 60.0:.2f} minutes.")
    log(f"=======================================================\n")


if __name__ == "__main__":
    main()
