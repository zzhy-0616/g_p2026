"""验证 binary_final / ternary_final 复现结果。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def load_submission(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "ID" in df.columns and "id" not in df.columns:
        df = df.rename(columns={"ID": "id"})
    return df.sort_values("id").reset_index(drop=True)


def compare_binary(repro: Path, ref: Path) -> None:
    merged = load_submission(repro).merge(load_submission(ref), on="id", suffixes=("_repro", "_ref"))
    cls_match = (merged["binary_pred_repro"] == merged["binary_pred_ref"]).sum()
    phq_diff = (merged["phq9_pred_repro"] - merged["phq9_pred_ref"]).abs()
    print("=== Binary Final 复现对比 ===")
    print(f"复现文件: {repro}")
    print(f"参考文件: {ref}")
    print(f"binary_pred 一致: {cls_match} / {len(merged)}")
    print(f"phq9_pred 最大偏差: {phq_diff.max():.4f}")
    print(f"phq9_pred 平均偏差: {phq_diff.mean():.4f}")
    if cls_match < len(merged):
        bad = merged[merged["binary_pred_repro"] != merged["binary_pred_ref"]]
        print("binary_pred 不一致样本:")
        print(bad[["id", "binary_pred_repro", "binary_pred_ref"]].to_string(index=False))


def compare_ternary(repro: Path, ref: Path) -> None:
    merged = load_submission(repro).merge(load_submission(ref), on="id", suffixes=("_repro", "_ref"))
    cls_match = (merged["ternary_pred_repro"] == merged["ternary_pred_ref"]).sum()
    phq_diff = (merged["phq9_pred_repro"] - merged["phq9_pred_ref"]).abs()
    print("=== Ternary Final 复现对比 ===")
    print(f"复现文件: {repro}")
    print(f"参考文件: {ref}")
    print(f"ternary_pred 一致: {cls_match} / {len(merged)}")
    print(f"phq9_pred 最大偏差: {phq_diff.max():.4f}")
    print(f"phq9_pred 平均偏差: {phq_diff.mean():.4f}")
    if cls_match < len(merged):
        bad = merged[merged["ternary_pred_repro"] != merged["ternary_pred_ref"]]
        print("ternary_pred 不一致样本:")
        print(bad[["id", "ternary_pred_repro", "ternary_pred_ref"]].to_string(index=False))


def main() -> None:
    root = Path(__file__).resolve().parent
    results = root / "results"
    parser = argparse.ArgumentParser(description="验证 final 复现 CSV")
    parser.add_argument("--task", choices=["binary", "ternary", "all"], default="all")
    args = parser.parse_args()

    if args.task in ("binary", "all"):
        compare_binary(results / "binary_final.repro.csv", results / "binary_final.csv")
        print()
    if args.task in ("ternary", "all"):
        compare_ternary(results / "ternary_final.repro.csv", results / "ternary_final.csv")


if __name__ == "__main__":
    main()
