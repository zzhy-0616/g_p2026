"""binary_final / ternary_final 复现推理脚本（framework2 / framework3）。"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.dataset_log import MPDDFusionDataset, collate_batch
from models.framework2 import AttentionOrdinalDepressionModel
from models.framework3 import TernaryDepressionModel


def detect_model_type(checkpoint):
    state = checkpoint.get("model_state_dict") or {}
    if any(k.startswith("classifier.classifier.") for k in state):
        return "framework3"
    return "framework2"


def infer_task_and_num_classes(checkpoint, fallback_cfg):
    ckpt_cfg = checkpoint.get("cfg") or {}
    task = str(ckpt_cfg.get("task", fallback_cfg.get("task", "binary"))).lower()
    if "num_classes" in ckpt_cfg:
        num_classes = int(ckpt_cfg["num_classes"])
        task = "ternary" if num_classes == 3 else "binary"
    elif task not in ("binary", "ternary"):
        task = "binary"
        num_classes = 2
    else:
        num_classes = 3 if task == "ternary" else 2
    return task, num_classes


def build_model(model_type, ckpt_cfg, fallback_cfg, num_classes, device):
    hidden_dim = int(ckpt_cfg.get("hidden_dim", fallback_cfg.get("hidden_dim", 128)))
    dropout = float(ckpt_cfg.get("dropout", fallback_cfg.get("dropout", 0.5)))
    gait_dim = int(ckpt_cfg.get("gait_dim", fallback_cfg.get("gait_dim", 9)))
    num_attn_heads = int(ckpt_cfg.get("num_attn_heads", fallback_cfg.get("num_attn_heads", 4)))

    if model_type == "framework3":
        model = TernaryDepressionModel(
            gait_dim=gait_dim,
            text_dim=1024,
            hidden_dim=hidden_dim,
            dropout=dropout,
            num_attn_heads=num_attn_heads,
            num_classes=num_classes,
        )
    else:
        model = AttentionOrdinalDepressionModel(
            num_classes=num_classes,
            gait_dim=gait_dim,
            text_dim=1024,
            hidden_dim=hidden_dim,
            dropout=dropout,
            num_attn_heads=num_attn_heads,
        )
    return model.to(device)


def make_test_dataset(cfg, ckpt_cfg, test_pids, norm_stats, imu_test_path, task):
    dummy_label_map = {pid: 0 for pid in test_pids}
    dummy_phq_map = {pid: 0.0 for pid in test_pids}
    return MPDDFusionDataset(
        data_root=cfg["data_root"],
        label_map=dummy_label_map,
        phq_map=dummy_phq_map,
        text_specific_npy=cfg["text_specific_npy"],
        text_independent_npy=cfg["text_independent_npy"],
        target_t=ckpt_cfg.get("target_t", cfg.get("target_t", 512)),
        target_c=ckpt_cfg.get("gait_dim", cfg.get("gait_dim", 9)),
        task=task,
        normalize=bool(ckpt_cfg.get("normalize", cfg.get("normalize", False))),
        norm_stats=norm_stats,
        gait_root=imu_test_path,
    )


def resolve_existing_path(path: str, base_dir: str) -> str:
    path = os.path.expanduser(path.strip())
    if not path:
        return ""
    candidates = []
    if os.path.isabs(path):
        candidates.append(os.path.normpath(path))
    else:
        candidates.append(os.path.normpath(os.path.join(os.getcwd(), path)))
        candidates.append(os.path.normpath(os.path.join(base_dir, path)))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return candidates[-1]


def resolve_checkpoint_from_cfg(cfg: dict, config_path: str) -> str | None:
    base_dir = os.path.dirname(os.path.abspath(config_path))
    for key in ("test_checkpoint", "checkpoint_path", "checkpoint"):
        raw = cfg.get(key)
        if raw:
            p = resolve_existing_path(str(raw), base_dir)
            if os.path.isfile(p):
                return p
            raise FileNotFoundError(f"config 中 {key} 指向的文件不存在: {p}")
    return None


def infer_one_checkpoint(checkpoint_path, cfg, device, imu_test_path, test_pids):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_cfg = checkpoint.get("cfg") or {}
    model_type = detect_model_type(checkpoint)
    task, num_classes = infer_task_and_num_classes(checkpoint, cfg)
    norm_stats = checkpoint.get("norm_stats", None)

    dataset_test = make_test_dataset(cfg, ckpt_cfg, test_pids, norm_stats, imu_test_path, task)
    loader = DataLoader(
        dataset_test,
        batch_size=ckpt_cfg.get("batch_size", cfg.get("batch_size", 8)),
        shuffle=False,
        collate_fn=collate_batch,
    )

    model = build_model(model_type, ckpt_cfg, cfg, num_classes, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    logits_all, scores_all, pids_all = [], [], []
    with torch.no_grad():
        for batch in loader:
            gait = batch["gait"].to(device)
            text_s = batch["text_specific"].to(device)
            logits, score_fused, _, _ = model(gait, text_s)
            logits_all.append(logits.cpu().numpy())
            scores_all.append(score_fused.cpu().numpy())
            pids_all.extend(batch["pid"].numpy().tolist())

    return {
        "pids": np.asarray(pids_all, dtype=np.int64),
        "logits": np.concatenate(logits_all, axis=0),
        "scores_log": np.concatenate(scores_all, axis=0),
        "task": task,
        "model_type": model_type,
        "path": checkpoint_path,
    }


def predict():
    parser = argparse.ArgumentParser(description="binary_final / ternary_final 复现推理")
    parser.add_argument("--config", type=str, default="configs/binary_infer.json")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output", type=str, default=None, help="输出 CSV 路径")
    args = parser.parse_args()

    config_path = os.path.abspath(args.config)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    base_dir = os.path.dirname(config_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    imu_test_path = os.path.normpath(cfg.get("imu_test_path", "../IMU_test"))
    test_pids = sorted(
        int(d) for d in os.listdir(imu_test_path)
        if os.path.isdir(os.path.join(imu_test_path, d))
    )
    print(f"[*] 发现 {len(test_pids)} 个测试样本")

    ckpt_path = resolve_existing_path(args.checkpoint, base_dir) if args.checkpoint else resolve_checkpoint_from_cfg(cfg, config_path)
    if not ckpt_path or not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")

    out = infer_one_checkpoint(ckpt_path, cfg, device, imu_test_path, test_pids)
    preds = out["logits"].argmax(axis=-1)
    scores_orig = np.expm1(out["scores_log"])
    task = out["task"]

    print(f"[*] model: {out['model_type']}")
    print(f"[*] checkpoint: {ckpt_path}")
    print(f"[*] 预测分布: {dict(zip(*np.unique(preds, return_counts=True)))}")

    results = []
    for i, pid in enumerate(out["pids"]):
        row = {"id": int(pid), "phq9_pred": round(float(scores_orig[i]), 2)}
        if task == "ternary":
            row["ternary_pred"] = int(preds[i])
        else:
            row["binary_pred"] = int(preds[i])
        results.append(row)

    df = pd.DataFrame(results).sort_values(by="id", ascending=True)
    default_out = "results/ternary_final.csv" if task == "ternary" else "results/binary_final.csv"
    out_csv = args.output or default_out
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[*] 预测完成，结果已保存至 {out_csv}，共 {len(results)} 条。")


if __name__ == "__main__":
    predict()
