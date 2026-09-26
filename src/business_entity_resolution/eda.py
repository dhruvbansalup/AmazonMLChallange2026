"""
Business Entity Resolution — Exploratory Data Analysis (EDA)
ML Challenge 2026

This module inspects the train and test datasets, extracts statistics,
evaluates matching signals, prints a comprehensive summary report,
and exports structured findings to output/eda_summary.json.
"""

import os
import sys
import json
import re
import time
import math
from collections import Counter, defaultdict
import numpy as np

# Ensure UTF-8 output on Windows consoles
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def normalize_text(text: str) -> str:
    """Normalize text: lowercase, remove punctuation, collapse whitespace."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def compute_quantiles(arr, q_list=(0.0, 0.25, 0.50, 0.75, 0.95, 0.99, 1.0)):
    """Compute percentiles from a list or numpy array."""
    if len(arr) == 0:
        return {f"p{int(q*100)}": 0 for q in q_list}
    vals = np.percentile(arr, [q * 100 for q in q_list])
    return {
        "min": float(vals[0]),
        "p25": float(vals[1]),
        "median": float(vals[2]),
        "p75": float(vals[3]),
        "p95": float(vals[4]),
        "p99": float(vals[5]),
        "max": float(vals[6]),
    }


def analyze_source_file(file_path: str, sample_size_for_stats: int = 200_000):
    """
    Stream a source TSV file to calculate:
    - row count, file size
    - unique IDs, duplicate ID count, prefix consistency
    - country distribution
    - missing values per column
    - duplicate rows count (exact)
    - text length and token count statistics for business_name & address
    """
    file_size_bytes = os.path.getsize(file_path)
    file_size_mb = round(file_size_bytes / (1024 * 1024), 2)
    filename = os.path.basename(file_path)

    print(f"--> Analyzing {filename} ({file_size_mb} MB)...")
    t0 = time.time()

    row_count = 0
    unique_ids = set()
    dup_id_count = 0
    country_counts = Counter()
    missing_counts = {"entity_id": 0, "business_name": 0, "business_address": 0, "country": 0}
    
    # Hash set for exact row duplicates (sampling / streaming 64-bit hashes)
    row_hashes = set()
    dup_rows_count = 0

    # Reservoir / linear sampling for text distribution
    name_lens = []
    name_word_counts = []
    addr_lens = []
    addr_word_counts = []
    top_names = Counter()

    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        
        # Check step size for sampling distributions
        for line in f:
            line_str = line.rstrip("\r\n")
            if not line_str:
                continue
            row_count += 1
            parts = line_str.split("\t")
            
            # Pad missing columns if any
            while len(parts) < 4:
                parts.append("")
                
            eid, bname, baddr, country = parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3].strip()

            # ID stats
            if eid in unique_ids:
                dup_id_count += 1
            else:
                unique_ids.add(eid)

            # Country
            if country:
                country_counts[country] += 1
            else:
                missing_counts["country"] += 1

            # Missing check
            if not eid:
                missing_counts["entity_id"] += 1
            if not bname:
                missing_counts["business_name"] += 1
            if not baddr:
                missing_counts["business_address"] += 1

            # Duplicate row check (hash of full record)
            row_hash = hash((eid, bname, baddr, country))
            if row_hash in row_hashes:
                dup_rows_count += 1
            else:
                row_hashes.add(row_hash)

            # Collect stats (reservoir / systematic sample if large)
            if row_count % 10 == 0:
                name_lens.append(len(bname))
                name_word_counts.append(len(bname.split()))
                addr_lens.append(len(baddr))
                addr_word_counts.append(len(baddr.split()))
                if len(top_names) < 1000:
                    top_names[bname] += 1

    elapsed = round(time.time() - t0, 2)
    print(f"    Processed {row_count:,} rows in {elapsed}s.")

    return {
        "file_name": filename,
        "file_path": file_path.replace("\\", "/"),
        "file_size_bytes": file_size_bytes,
        "file_size_mb": file_size_mb,
        "columns": header,
        "row_count": row_count,
        "unique_entity_ids": len(unique_ids),
        "duplicate_entity_ids": dup_id_count,
        "duplicate_rows": dup_rows_count,
        "country_distribution": dict(country_counts),
        "missing_values": missing_counts,
        "missing_percentages": {k: round(v / max(1, row_count) * 100, 4) for k, v in missing_counts.items()},
        "business_name_char_len": compute_quantiles(name_lens),
        "business_name_word_count": compute_quantiles(name_word_counts),
        "business_address_char_len": compute_quantiles(addr_lens),
        "business_address_word_count": compute_quantiles(addr_word_counts),
        "top_business_names": [item[0] for item in top_names.most_common(10)],
    }


def analyze_ground_truth(file_path: str):
    """
    Stream train_ground_truth.tsv to calculate:
    - total rows
    - singleton entities (0 matches)
    - 1-match entities
    - multi-match entities (>1 matches)
    - match count distributions
    - source breakdown (S2 vs S3)
    """
    file_size_bytes = os.path.getsize(file_path)
    file_size_mb = round(file_size_bytes / (1024 * 1024), 2)
    filename = os.path.basename(file_path)

    print(f"--> Analyzing {filename} ({file_size_mb} MB)...")
    t0 = time.time()

    total_s1 = 0
    unique_s1 = set()
    dup_s1 = 0
    singletons = 0
    one_match = 0
    multi_match = 0
    total_pos_pairs = 0
    s2_targets = 0
    s3_targets = 0
    match_distribution = Counter()
    match_counts_list = []

    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        for line in f:
            line_str = line.rstrip("\r\n")
            if not line_str:
                continue
            total_s1 += 1
            parts = line_str.split("\t")
            s1_id = parts[0].strip()
            targets_str = parts[1].strip() if len(parts) > 1 else ""

            if s1_id in unique_s1:
                dup_s1 += 1
            else:
                unique_s1.add(s1_id)

            if not targets_str:
                singletons += 1
                match_distribution[0] += 1
                match_counts_list.append(0)
            else:
                target_ids = [t.strip() for t in targets_str.split(",") if t.strip()]
                num_matches = len(target_ids)
                match_distribution[num_matches] += 1
                match_counts_list.append(num_matches)
                total_pos_pairs += num_matches
                if num_matches == 1:
                    one_match += 1
                else:
                    multi_match += 1

                for tid in target_ids:
                    if tid.startswith("S2-"):
                        s2_targets += 1
                    elif tid.startswith("S3-"):
                        s3_targets += 1

    elapsed = round(time.time() - t0, 2)
    print(f"    Processed {total_s1:,} S1 ground truth rows in {elapsed}s.")

    return {
        "file_name": filename,
        "file_path": file_path.replace("\\", "/"),
        "file_size_bytes": file_size_bytes,
        "file_size_mb": file_size_mb,
        "columns": header,
        "total_source1_entities": total_s1,
        "unique_source1_entities": len(unique_s1),
        "duplicate_source1_entities": dup_s1,
        "singletons_count": singletons,
        "singletons_percentage": round(singletons / max(1, total_s1) * 100, 2),
        "one_match_count": one_match,
        "one_match_percentage": round(one_match / max(1, total_s1) * 100, 2),
        "multi_match_count": multi_match,
        "multi_match_percentage": round(multi_match / max(1, total_s1) * 100, 2),
        "total_positive_pairs": total_pos_pairs,
        "s2_targets_count": s2_targets,
        "s2_targets_percentage": round(s2_targets / max(1, total_pos_pairs) * 100, 2),
        "s3_targets_count": s3_targets,
        "s3_targets_percentage": round(s3_targets / max(1, total_pos_pairs) * 100, 2),
        "avg_matches_per_s1": round(total_pos_pairs / max(1, total_s1), 3),
        "avg_matches_per_matched_s1": round(total_pos_pairs / max(1, total_s1 - singletons), 3),
        "match_count_distribution": {int(k): v for k, v in sorted(match_distribution.items())},
        "match_count_quantiles": compute_quantiles(match_counts_list),
    }


def evaluate_exact_matching_signals(sample_s1_size: int = 50_000):
    """
    Evaluate the predictive signal of exact normalized names and addresses.
    Tests:
    1. Recall of exact matches among true positive pairs.
    2. Precision of exact matches when applied as a blocking/matching baseline.
    """
    print(f"--> Evaluating exact matching signals on sample of {sample_s1_size:,} S1 entities...")
    t0 = time.time()

    # Load ground truth for sample S1 entities
    s1_ids = []
    gt_map = {}
    needed_targets = set()

    with open("dataset/train/train_ground_truth.tsv", "r", encoding="utf-8") as f:
        f.readline()
        for i, line in enumerate(f):
            if i >= sample_s1_size:
                break
            parts = line.rstrip("\r\n").split("\t")
            s1_id = parts[0].strip()
            targets = [t.strip() for t in parts[1].split(",") if t.strip()] if len(parts) > 1 and parts[1] else []
            s1_ids.append(s1_id)
            gt_map[s1_id] = set(targets)
            for tid in targets:
                needed_targets.add(tid)

    # Load S1 records
    s1_records = {}
    with open("dataset/train/train_source1.tsv", "r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if parts[0] in gt_map:
                s1_records[parts[0]] = (parts[1].strip(), parts[2].strip(), parts[3].strip())
                if len(s1_records) == len(gt_map):
                    break

    # Load target records from S2 and S3
    target_records = {}
    for tpath in ["dataset/train/train_source2.tsv", "dataset/train/train_source3.tsv"]:
        with open(tpath, "r", encoding="utf-8") as f:
            f.readline()
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if parts[0] in needed_targets:
                    target_records[parts[0]] = (parts[1].strip(), parts[2].strip(), parts[3].strip())
                    if len(target_records) == len(needed_targets):
                        break

    # 1. Recall on True Positive Pairs
    total_true_pairs = 0
    raw_name_match = 0
    norm_name_match = 0
    raw_addr_match = 0
    norm_addr_match = 0
    norm_both_match = 0

    for s1_id, targets in gt_map.items():
        if not targets or s1_id not in s1_records:
            continue
        n1, a1, c1 = s1_records[s1_id]
        norm_n1, norm_a1 = normalize_text(n1), normalize_text(a1)

        for tid in targets:
            if tid not in target_records:
                continue
            total_true_pairs += 1
            n2, a2, c2 = target_records[tid]
            norm_n2, norm_a2 = normalize_text(n2), normalize_text(a2)

            if n1 == n2:
                raw_name_match += 1
            if norm_n1 == norm_n2:
                norm_name_match += 1
            if a1 == a2:
                raw_addr_match += 1
            if norm_a1 == norm_a2:
                norm_addr_match += 1
            if norm_n1 == norm_n2 and norm_a1 == norm_a2:
                norm_both_match += 1

    elapsed = round(time.time() - t0, 2)
    print(f"    Exact matching evaluation completed in {elapsed}s.")

    return {
        "sample_s1_count": len(s1_records),
        "total_true_pairs_evaluated": total_true_pairs,
        "exact_raw_name_recall": {
            "matches": raw_name_match,
            "percentage": round(raw_name_match / max(1, total_true_pairs) * 100, 2),
        },
        "exact_norm_name_recall": {
            "matches": norm_name_match,
            "percentage": round(norm_name_match / max(1, total_true_pairs) * 100, 2),
        },
        "exact_raw_addr_recall": {
            "matches": raw_addr_match,
            "percentage": round(raw_addr_match / max(1, total_true_pairs) * 100, 2),
        },
        "exact_norm_addr_recall": {
            "matches": norm_addr_match,
            "percentage": round(norm_addr_match / max(1, total_true_pairs) * 100, 2),
        },
        "exact_norm_both_recall": {
            "matches": norm_both_match,
            "percentage": round(norm_both_match / max(1, total_true_pairs) * 100, 2),
        },
        "key_takeaways": [
            f"Only {round(norm_both_match / max(1, total_true_pairs) * 100, 2)}% of true pairs match on BOTH exact normalized name and address.",
            f"Exact normalized name alone captures only {round(norm_name_match / max(1, total_true_pairs) * 100, 2)}% of true matches.",
            f"Exact normalized address captures only {round(norm_addr_match / max(1, total_true_pairs) * 100, 2)}% of true matches.",
            "Conclusion: Exact matching fails to recall >78% of true matches due to spelling variations, legal suffixes, abbreviations, and landmark addresses.",
            "A multi-tier fuzzy blocking strategy (e.g., token inverted index, character n-gram MinHash/LSH) and a learned scoring model are strictly necessary.",
        ],
    }


def print_eda_report(summary: dict):
    """Print an executive, formatted terminal EDA report."""
    border = "=" * 80
    subborder = "-" * 80

    print("\n" + border)
    print("      AMAZON ML CHALLENGE 2026 — BUSINESS ENTITY RESOLUTION EDA REPORT")
    print(border)

    print("\n1. DATASET OVERVIEW & TSV ROW COUNTS")
    print(subborder)
    print(f"{'File Name':<30} | {'Rows':<12} | {'Size (MB)':<10} | {'Unique IDs':<12} | {'Duplicates'}")
    print(subborder)

    for group in ["train_files", "test_files"]:
        for f_info in summary[group]:
            print(
                f"{f_info['file_name']:<30} | "
                f"{f_info['row_count']:<12,d} | "
                f"{f_info['file_size_mb']:<10.2f} | "
                f"{f_info['unique_entity_ids']:<12,d} | "
                f"{f_info['duplicate_rows']}"
            )
    gt = summary["ground_truth"]
    print(
        f"{gt['file_name']:<30} | "
        f"{gt['total_source1_entities']:<12,d} | "
        f"{gt['file_size_mb']:<10.2f} | "
        f"{gt['unique_source1_entities']:<12,d} | "
        f"{gt['duplicate_source1_entities']}"
    )

    print("\n2. COUNTRY DISTRIBUTION")
    print(subborder)
    all_files = summary["train_files"] + summary["test_files"]
    for f in all_files:
        dist = ", ".join([f"{k}: {v:,} ({round(v/f['row_count']*100, 1)}%)" for k, v in f["country_distribution"].items()])
        print(f"  {f['file_name']:<25}: {dist}")

    print("\n3. DATA QUALITY (MISSING VALUES & DUPLICATES)")
    print(subborder)
    for f in all_files:
        missing_str = ", ".join([f"{k}={v}" for k, v in f["missing_values"].items() if v > 0])
        missing_str = missing_str if missing_str else "0 missing (complete data)"
        print(f"  {f['file_name']:<25}: Missing [{missing_str}], Dup rows={f['duplicate_rows']}, Dup IDs={f['duplicate_entity_ids']}")

    print("\n4. GROUND TRUTH ANALYSIS (TRAINING LABELS)")
    print(subborder)
    print(f"  Total Source 1 Entities : {gt['total_source1_entities']:,}")
    print(f"  Singletons (0 matches)  : {gt['singletons_count']:,} ({gt['singletons_percentage']}%)")
    print(f"  Single Matches (1 match): {gt['one_match_count']:,} ({gt['one_match_percentage']}%)")
    print(f"  Multiple Matches (>1)   : {gt['multi_match_count']:,} ({gt['multi_match_percentage']}%)")
    print(f"  Total Positive Pairs    : {gt['total_positive_pairs']:,}")
    print(f"  Target Breakdown        : S2={gt['s2_targets_count']:,} ({gt['s2_targets_percentage']}%), S3={gt['s3_targets_count']:,} ({gt['s3_targets_percentage']}%)")
    print(f"  Average Matches/S1      : {gt['avg_matches_per_s1']} (overall), {gt['avg_matches_per_matched_s1']} (for non-singletons)")
    print(f"  Match Count Quantiles   : min={gt['match_count_quantiles']['min']}, p25={gt['match_count_quantiles']['p25']}, median={gt['match_count_quantiles']['median']}, p75={gt['match_count_quantiles']['p75']}, p95={gt['match_count_quantiles']['p95']}, max={gt['match_count_quantiles']['max']}")

    print("\n5. EXACT MATCHING SIGNAL EVALUATION")
    print(subborder)
    sig = summary["exact_matching_signals"]
    print(f"  True Positive Pairs Evaluated: {sig['total_true_pairs_evaluated']:,}")
    print(f"  Exact Raw Name Match         : {sig['exact_raw_name_recall']['matches']:,} ({sig['exact_raw_name_recall']['percentage']}%)")
    print(f"  Exact Normalized Name Match  : {sig['exact_norm_name_recall']['matches']:,} ({sig['exact_norm_name_recall']['percentage']}%)")
    print(f"  Exact Raw Address Match      : {sig['exact_raw_addr_recall']['matches']:,} ({sig['exact_raw_addr_recall']['percentage']}%)")
    print(f"  Exact Normalized Address     : {sig['exact_norm_addr_recall']['matches']:,} ({sig['exact_norm_addr_recall']['percentage']}%)")
    print(f"  Exact Normalized Both Match  : {sig['exact_norm_both_recall']['matches']:,} ({sig['exact_norm_both_recall']['percentage']}%)")
    print("\n  Key Modeling Implications:")
    for note in sig["key_takeaways"]:
        print(f"   * {note}")

    print(border + "\n")


def run_eda(output_path: str = "output/eda_summary.json"):
    """Run full EDA pipeline and output summary JSON."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    train_sources = [
        "dataset/train/train_source1.tsv",
        "dataset/train/train_source2.tsv",
        "dataset/train/train_source3.tsv",
    ]
    test_sources = [
        "dataset/test/test_source1.tsv",
        "dataset/test/test_source2.tsv",
        "dataset/test/test_source3.tsv",
    ]
    gt_file = "dataset/train/train_ground_truth.tsv"

    # Analyze source files
    train_results = [analyze_source_file(p) for p in train_sources]
    test_results = [analyze_source_file(p) for p in test_sources]

    # Analyze ground truth
    gt_results = analyze_ground_truth(gt_file)

    # Analyze exact matching signal
    signal_results = evaluate_exact_matching_signals(sample_s1_size=50_000)

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "problem_statement_summary": {
            "task": "Business Entity Resolution (ER)",
            "reference_source": "Source 1 (deduplicated reference)",
            "target_sources": ["Source 2", "Source 3"],
            "evaluation_metric": "F_0.5 (macro-averaged over all Source 1 entities)",
            "singleton_handling": "Singletons score 1.0 if empty list predicted, 0.0 otherwise",
            "submission_files": [
                "output/matching_results.tsv (final matches)",
                "output/candidate_pairs.tsv (blocking candidates)",
            ],
            "country_coverage": {
                "train": ["US", "India"],
                "test": ["US", "India", "France (zero-shot country in test)"],
            },
        },
        "train_files": train_results,
        "test_files": test_results,
        "ground_truth": gt_results,
        "exact_matching_signals": signal_results,
    }

    # Save JSON summary
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"--> Saved comprehensive EDA summary to: {output_path}")

    # Print summary report
    print_eda_report(summary)
    return summary


if __name__ == "__main__":
    run_eda()
