import os

import numpy as np

import torch

from torch.utils.data import Dataset

from pathlib import Path

from typing import Dict, List, Optional, Tuple



# 常量定义

REGRESSION_TASK = "regression"





class MPDDFusionDataset(Dataset):

    """

    MPDD 多级融合架构专用 Dataset

    负责加载：Gait (步态序列), Text_Specific (Fs, 个体相关), Text_Independent (Fi, 个体无关), 标签



    normalize=True 时：对步态、Fs 做训练集上的全局 z-score（逐通道/逐维）。

    验证集须传入 train 的 norm_stats，避免信息泄漏。Fi 为全样本共享单向量，不在此做跨样本标准化。

    """

    def __init__(

        self,

        data_root: str,

        label_map: Dict[int, int],       # train_val_split 传来的 id -> 分类label 的字典

        phq_map: Dict[int, float],       # train_val_split 传来的 id -> PHQ-9分数 的字典

        text_specific_npy: str,          # 你的 descriptions_embeddings_with_ids.npy 路径

        text_independent_npy: str,       # 全局共享的 scale_independent.npy 路径

        target_t: int = 128,             # 步态序列的目标时间步长度

        target_c: int = 9,                # 步态序列的目标通道数

        task: str = "binary",            # "binary", "ternary", 或者 "regression"

        normalize: bool = False,

        norm_stats: Optional[Dict[str, np.ndarray]] = None,

        gait_root: Optional[str] = None,  # 可选：直接指定步态数据根目录

    ):

        super().__init__()

        self.data_root = Path(data_root)

        # 步态: 优先使用传入的 gait_root，否则从环境变量/默认路径读取
        if gait_root is not None:
            self.gait_root = Path(gait_root)
        else:
            train_path = os.environ.get("IMU_TRAIN_PATH", "../train")
            self.gait_root = Path(train_path)

        self.target_t = target_t

        self.target_c = target_c

        self.task = task

        self.label_map = label_map

        self.phq_map = phq_map

        self.normalize = normalize

        self._norm_eps = 1e-6

        self.norm_stats: Optional[Dict[str, np.ndarray]] = norm_stats



        # ==========================================

        # 1. 加载个体无关特征 (Fi) - 全局共享

        # ==========================================

        # 形状预期为 (D,) 或 (1, D)，我们将其 squeeze 成一维 (D,)

        if not os.path.exists(text_independent_npy):

            raise FileNotFoundError(f"找不到个体无关特征文件: {text_independent_npy}")

        self.text_independent_feat = np.load(text_independent_npy).squeeze()



        # ==========================================

        # 2. 加载个体相关特征 (Fs) - 因人而异

        # ==========================================

        # 你的输出格式是: [{'id': '123', 'embedding': array}, ...]

        if not os.path.exists(text_specific_npy):

            raise FileNotFoundError(f"找不到个体相关特征文件: {text_specific_npy}")



        specific_data = np.load(text_specific_npy, allow_pickle=True)

        self.text_specific_dict = {

            int(item['id']): item['embedding'].squeeze()

            for item in specific_data

        }



        # ==========================================

        # 3. 校验并构建有效样本列表

        # ==========================================

        self.samples: List[int] = []

        for pid in self.label_map.keys():

            gait_path = self._gait_path(pid)

            if not gait_path.exists():

                print(f"Warning: 缺少步态文件 PID={pid}, 已跳过")

                continue



            if pid not in self.text_specific_dict:

                print(f"Warning: 缺少文本特征 PID={pid}, 已跳过")

                continue



            self.samples.append(pid)



        if self.normalize:

            if self.norm_stats is None:

                if len(self.samples) == 0:

                    raise ValueError("normalize=True 但样本为空，无法计算 z-score 统计量")

                self.norm_stats = self._compute_norm_stats()

                gm, fm = self.norm_stats["gait_mean"].shape[0], self.norm_stats["fs_mean"].shape[0]

                print(f"[*] 已从当前划分计算 z-score：gait 维数={gm}, Fs 维数={fm}")

            else:

                print("[*] 使用传入的 z-score 统计量（请确保来自训练集）")



        print(f"Dataset 初始化完成！有效样本数: {len(self.samples)} (Task: {self.task})")



    def _compute_norm_stats(self) -> Dict[str, np.ndarray]:

        """在当前 self.samples 上，对对齐长度后的步态与 Fs 估计全局 mean/std（float32）。"""

        gait_list: List[np.ndarray] = []

        fs_list: List[np.ndarray] = []

        for pid in self.samples:

            g = np.load(self._gait_path(pid)).astype(np.float64)

            g = self._sample_gait_sequence(g)

            # 统一通道维度：强制只保留前9维
            g = g[:, :9]

            gait_list.append(g)

            fs_list.append(np.asarray(self.text_specific_dict[pid], dtype=np.float64).reshape(-1))



        G = np.stack(gait_list, axis=0)  # [N, T, C]

        F = np.stack(fs_list, axis=0)   # [N, D]



        gait_mean = G.mean(axis=(0, 1)).astype(np.float32)

        gait_std = G.std(axis=(0, 1)).astype(np.float32)

        fs_mean = F.mean(axis=0).astype(np.float32)

        fs_std = F.std(axis=0).astype(np.float32)



        return {

            "gait_mean": gait_mean,

            "gait_std": gait_std,

            "fs_mean": fs_mean,

            "fs_std": fs_std,

        }



    def _gait_path(self, pid: int) -> Path:

        return self.gait_root / str(pid) / f"{pid}.npy"



    def __len__(self) -> int:

        return len(self.samples)



    def _sample_gait_sequence(self, gait_data: np.ndarray) -> np.ndarray:

        """

        处理步态序列长度，统一对齐到 target_t

        如果过长则均匀下采样，过短则末尾补零

        """

        seq_len = gait_data.shape[0]

        if seq_len == self.target_t:

            return gait_data

        elif seq_len > self.target_t:

            # 均匀采样

            indices = np.linspace(0, seq_len - 1, self.target_t, dtype=int)

            return gait_data[indices]

        else:

            # 末尾补零 (Zero padding)

            pad_len = self.target_t - seq_len

            pad_shape = list(gait_data.shape)

            pad_shape[0] = pad_len

            padding = np.zeros(pad_shape, dtype=gait_data.dtype)

            return np.concatenate([gait_data, padding], axis=0)



    def _zscore_gait_fs(self, gait_np: np.ndarray, fs_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:

        if not self.normalize or self.norm_stats is None:

            return gait_np, fs_np

        m_g = self.norm_stats["gait_mean"]

        s_g = self.norm_stats["gait_std"]

        m_f = self.norm_stats["fs_mean"]

        s_f = self.norm_stats["fs_std"]

        gait_np = (gait_np - m_g) / (s_g + self._norm_eps)

        fs_np = (fs_np - m_f) / (s_f + self._norm_eps)

        return gait_np.astype(np.float32), fs_np.astype(np.float32)



    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:

        pid = self.samples[idx]



        # 1. 读取步态数据并对齐长度

        gait_path = self._gait_path(pid)

        gait_np = np.load(gait_path).astype(np.float32)

        gait_np = self._sample_gait_sequence(gait_np)

        # 统一通道维度：强制只保留前9维
        gait_np = gait_np[:, :9]

        # 2. 读取文本数据

        fs_np = self.text_specific_dict[pid].astype(np.float32)

        fi_np = self.text_independent_feat.astype(np.float32)



        gait_np, fs_np = self._zscore_gait_fs(gait_np, fs_np)



        # 3. 读取标签

        label = self.label_map[pid]

        # PHQ-9 分数：原始值 (0-27)
        phq9_raw = self.phq_map.get(pid, 0.0)
        # 官方转换：log(1+x) 转换，缓解数据分布偏斜
        phq9 = np.log1p(phq9_raw)  # log(1+x)



        # 4. 封装成 Tensor 返回

        return {

            "pid": torch.tensor(pid, dtype=torch.long),

            "gait": torch.tensor(gait_np, dtype=torch.float32),

            "text_specific": torch.tensor(fs_np, dtype=torch.float32),        # Fs

            "text_independent": torch.tensor(fi_np, dtype=torch.float32),     # Fi

            "label": torch.tensor(label, dtype=torch.long),

            "phq9": torch.tensor(phq9, dtype=torch.float32)

        }



def collate_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:

    """

    DataLoader 的拼装函数。因为我们在 __getitem__ 已经把步态截断/补齐到 target_t 了，

    这里可以直接通过 default_collate 堆叠。

    如果以后有变长序列的需求，可以在这里手写 pad_sequence。

    """

    return {

        "pid": torch.stack([item["pid"] for item in batch]),

        "gait": torch.stack([item["gait"] for item in batch]),

        "text_specific": torch.stack([item["text_specific"] for item in batch]),

        "text_independent": torch.stack([item["text_independent"] for item in batch]),

        "label": torch.stack([item["label"] for item in batch]),

        "phq9": torch.stack([item["phq9"] for item in batch]),

    }


