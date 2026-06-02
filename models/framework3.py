import torch
import torch.nn as nn
from .encoders import MyGaitEncoder, TextProjectionLayer


class CrossModalAttentionV2(nn.Module):
    """
    跨模态注意力融合（简化版）
    设计目标：更稳定、梯度更友好
    """

    def __init__(self, hidden_dim, num_heads=4, dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.content_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Sigmoid(),
        )

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, gait_seq, text_feat):
        g_mean = gait_seq.mean(dim=1)
        g_max = gait_seq.max(dim=1)[0]
        gait_stat = (g_mean + g_max) / 2

        gate_input = torch.cat([text_feat, gait_stat], dim=-1)
        content_weights = self.content_gate(gate_input)
        filtered_text = text_feat * content_weights

        text_query = filtered_text.unsqueeze(1)
        attn_out, _ = self.cross_attn(text_query, gait_seq, gait_seq)
        attn_out = self.output_proj(attn_out.squeeze(1))

        return attn_out, content_weights


class TernaryClassifier(nn.Module):
    """
    分类头 - 标准 Softmax（支持二分类/三分类）
    """

    def __init__(self, hidden_dim, num_classes=3, dropout=0.3):
        super().__init__()
        self.num_classes = num_classes
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.classifier(x)


class TernaryRegressionHead(nn.Module):
    """独立回归头"""

    def __init__(self, hidden_dim, dropout=0.3):
        super().__init__()
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        return self.regressor(x).squeeze(-1)


class TernaryDepressionModel(nn.Module):
    """
    三分类抑郁症评估模型（完全分离头）

    关键设计：
    1. 分类头和回归头完全分离（不共享任何层）
    2. 分类使用标准 Softmax（非序数回归）
    3. 分类/回归头可独立优化
    """

    def __init__(
        self,
        gait_dim=9,
        text_dim=1024,
        hidden_dim=128,
        dropout=0.3,
        num_attn_heads=4,
        num_classes=3,
    ):
        super().__init__()
        task_label = "二分类" if num_classes == 2 else "三分类"
        print(f"[*] TernaryDepressionModel initialized ({task_label})")
        print("    - 分类头与回归头完全分离")
        print(f"    - 标准 Softmax {task_label}")

        self.num_classes = num_classes

        self.gait_encoder = MyGaitEncoder(
            input_dim=gait_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.fs_proj = TextProjectionLayer(
            input_dim=text_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.cross_modal_attn = CrossModalAttentionV2(
            hidden_dim=hidden_dim,
            num_heads=num_attn_heads,
            dropout=dropout,
        )

        self.fusion_enhance = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.classifier = TernaryClassifier(
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )

        self.regressor_fused = TernaryRegressionHead(hidden_dim=hidden_dim, dropout=dropout)
        self.regressor_text = TernaryRegressionHead(hidden_dim=hidden_dim, dropout=dropout)

        self.align_proj_gait = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.align_proj_text = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, gait, text_specific, text_independent=None):
        gait_seq = self.gait_encoder(gait)
        fs = self.fs_proj(text_specific)

        g_mean = gait_seq.mean(dim=1)
        g_max = gait_seq.max(dim=1)[0]
        gait_repr = (g_mean + g_max) / 2

        fused_feat, content_weights = self.cross_modal_attn(gait_seq, fs)

        combined_feat = torch.cat([fused_feat, fs], dim=-1)
        enhanced_feat = self.fusion_enhance(combined_feat)

        aligned_gait = self.align_proj_gait(gait_repr)
        aligned_text = self.align_proj_text(fs)
        align_features = {"gait": aligned_gait, "fs": aligned_text}

        logits = self.classifier(enhanced_feat)

        score_fused = torch.nn.functional.softplus(self.regressor_fused(enhanced_feat))
        score_text = torch.nn.functional.softplus(self.regressor_text(fs))

        return logits, score_fused, score_text, align_features
