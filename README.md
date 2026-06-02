# binary_final / ternary_final 复现包

本目录打包了 **`binary_final.csv`** 与 **`ternary_final.csv`** 的完整复现链路，包含推理代码、checkpoint、正式结果与验证脚本。

## 目录结构

```
reproduce_final_submissions/
├── README.md
├── requirements.txt
├── test.py                     # 测试集推理入口
├── verify_reproduce.py         # 对比复现结果与参考 CSV
├── configs/
│   ├── binary_infer.json       # 二分类推理配置
│   └── ternary_infer.json      # 三分类推理配置
├── checkpoints/
│   ├── binary_best_combined.pt # binary_final 对应 checkpoint
│   └── ternary_best.pt         # ternary_final 对应 checkpoint
├── results/
│   ├── binary_final.csv        # 正式二分类结果（参考）
│   ├── ternary_final.csv       # 正式三分类结果（参考）
│   ├── binary_final.repro.csv  # 运行脚本后生成的复现输出
│   └── ternary_final.repro.csv
├── run_meta/
│   ├── binary_trial_cv_summary.json
│   ├── ternary_run_meta.json
│   └── ternary_cv_summary.json
├── scripts/
│   ├── run_binary_reproduce.ps1
│   ├── run_ternary_reproduce.ps1
│   └── run_all_reproduce.ps1
├── data/dataset_log.py
└── models/
    ├── framework2.py
    ├── framework3.py
    └── encoders.py
```

## 前置依赖（不在本包内）

本包需放在项目根目录下使用（与 `features/`、`IMU_test/` 同级），路径均相对于本包根目录：

| 路径 | 用途 |
|------|------|
| `../features/descriptions_embeddings_with_ids.npy` | 文本特征 |
| `../features/scale_independent.npy` | 独立量表特征 |
| `../IMU_test/<pid>/<pid>.npy` | 测试集步态数据 |

## 结果来源

| 任务 | 正式结果 | 模型 | 原始训练链路 | Checkpoint | 复现状态 |
|------|----------|------|--------------|------------|----------|
| Binary | `results/binary_final.csv` | framework2 | `grid_search.py` → `train0511.py` | `binary_best_combined.pt` | 23/23 完全一致 |
| Ternary | `results/ternary_final.csv` | framework3 | `train_ternary.py` | `ternary_best.pt` | 23/23 完全一致 |

原始来源（相对项目根目录）：

- Binary trial：`../grid_search_runs_cv/trial_00092_b187a6259efa`，fold 1，`best_combined.pt`
- Ternary run：`../logs/runs/20260519_102214`，fold 2，`best.pt`

## 一键复现

```powershell
# 在项目根目录下进入本包
cd reproduce_final_submissions
pip install -r requirements.txt
.\scripts\run_all_reproduce.ps1
```

成功后会生成：

- `results/binary_final.repro.csv`
- `results/ternary_final.repro.csv`

并与 `results/binary_final.csv`、`results/ternary_final.csv` 自动对比。

## 分别复现

### Binary Final

```powershell
cd reproduce_final_submissions
python test.py --config configs/binary_infer.json --checkpoint checkpoints/binary_best_combined.pt --output results/binary_final.repro.csv
python verify_reproduce.py --task binary
```

### Ternary Final

```powershell
cd reproduce_final_submissions
python test.py --config configs/ternary_infer.json --checkpoint checkpoints/ternary_best.pt --output results/ternary_final.repro.csv
python verify_reproduce.py --task ternary
```

## 程序链路

```
IMU_test + features
        ↓
  dataset_log.py
        ↓
  framework2.py / framework3.py
        ↓
  test.py
        ↓
  binary_final.csv / ternary_final.csv
```

| 任务 | 推理命令中的 config | 模型 | checkpoint |
|------|---------------------|------|------------|
| Binary | `configs/binary_infer.json` | framework2 | `binary_best_combined.pt` |
| Ternary | `configs/ternary_infer.json` | framework3 | `ternary_best.pt` |

`test.py` 会根据 checkpoint 键名自动识别 framework2 / framework3，无需手动切换脚本。

## 输出格式

- Binary：`id`, `phq9_pred`, `binary_pred`
- Ternary：`id`, `phq9_pred`, `ternary_pred`

回归分数处理：`phq9_pred = round(expm1(score_fused), 2)`

## 与历史 best 提交的区别

本包对应的是 **final 版本**，不是 `binary0.3105.csv` / `ternary0.3461.csv` 那套 framework1 历史提交。

- `../reproduce_best_submissions/`：framework1 历史 best
- `./`（本目录）：framework2 / framework3 的 final 结果

## 原始 run 信息

- Binary CV 摘要：`run_meta/binary_trial_cv_summary.json`
- Ternary run 元信息：`run_meta/ternary_run_meta.json`
- Ternary CV 摘要：`run_meta/ternary_cv_summary.json`
