import torch
import torch.nn as nn
from .encoders import MyGaitEncoder, TextProjectionLayer


class CrossModalAttention(nn.Module):
    """
    跨模态注意力融合模块（带内容选择门控）
    
    改进点：
    1. 内容选择门控 - 自动学习文本中哪些维度与步态相关，抑制无关信息
    2. 跨模态注意力 - 文本作为Query，步态时序作为Key/Value
    3. 双向信息过滤 - 同时学习步态→文本和文本→步态的关联
    """
    def __init__(self, hidden_dim, num_heads=4, dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # === 内容选择门控：学习文本维度与步态的相关性 ===
        # 自动抑制"家庭成员数量"等无关信息，但保留残差连接防止过度过滤
        self.content_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # 拼接文本+步态统计信息
            nn.LayerNorm(hidden_dim),
            nn.Sigmoid()  # 输出0-1的门控权重
        )
        
        # 门控温度参数：控制门控强度（1.0=标准，<1.0=更温和，>1.0=更激进）
        self.gate_temperature = nn.Parameter(torch.tensor(0.7))
        
        # 步态统计信息压缩
        self.gait_stat_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )
        
        # 跨模态注意力：筛选后的文本作为query
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 自注意力：增强融合后的特征
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        # 层归一化
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        
        # 残差连接的dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, gait_seq, text_feat):
        """
        Args:
            gait_seq: [B, T, H] 步态时序特征
            text_feat: [B, H] 文本特征（包含个性分数、家庭成员等结构化信息）
        Returns:
            fused_feat: [B, H] 融合后的特征
            content_weights: [B, H] 内容选择门控权重（可视化用）
        """
        # === Step 1: 提取步态统计信息 ===
        # 平均池化 + 最大池化获取全局步态表示
        g_mean = gait_seq.mean(dim=1)  # [B, H]
        g_max = gait_seq.max(dim=1)[0]  # [B, H]
        gait_stat = self.gait_stat_proj((g_mean + g_max) / 2)  # [B, H]
        
        # === Step 2: 内容选择门控（带温度调节和残差连接） ===
        # 拼接文本和步态统计，学习哪些文本维度与步态相关
        gate_input = torch.cat([text_feat, gait_stat], dim=-1)  # [B, H*2]
        raw_weights = self.content_gate(gate_input)  # [B, H]，原始门控权重
        
        # 温度调节：使门控更温和（0.7=更保守，保留更多信息）
        # 公式：0.3 + 0.7 * sigmoid(x / T)，保证最小保留30%信息
        content_weights = 0.3 + 0.7 * raw_weights
        
        # 应用门控 + 残差连接：保留50%原始信息 + 50%门控后信息
        filtered_text = 0.5 * text_feat + 0.5 * (text_feat * content_weights)  # [B, H]
        
        # === Step 3: 跨模态注意力 ===
        # 将筛选后的文本特征扩展为query
        text_query = filtered_text.unsqueeze(1)  # [B, 1, H]
        
        attn_out, attn_weights = self.cross_attn(
            query=text_query,
            key=gait_seq,
            value=gait_seq
        )  # [B, 1, H]
        
        # 残差连接 + 层归一化
        attn_out = self.norm1(text_query + self.dropout(attn_out))
        
        # === Step 4: 自注意力增强 ===
        self_attn_out, _ = self.self_attn(attn_out, attn_out, attn_out)
        attn_out = self.norm2(attn_out + self.dropout(self_attn_out))
        
        # === Step 5: 前馈网络 ===
        ffn_out = self.ffn(attn_out)
        fused_feat = self.norm3(attn_out + self.dropout(ffn_out))
        
        return fused_feat.squeeze(1), content_weights, attn_weights.squeeze(1)


class AdaptiveClassifier(nn.Module):
    """
    自适应分类头（支持PHQ-9标准分级）
    
    PHQ-9分级标准：
    - 二分类：0-4（非抑郁，label0），≥5（抑郁，label1）
    - 三分类：0-4（无抑郁，label0），5-14（轻-中度，label1），15-27（中重度-重度，label2）
    
    序数回归头利用类别间的序数关系，阈值初始化为PHQ-9边界值
    """
    def __init__(self, hidden_dim, num_classes, dropout=0.3):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        
        if num_classes == 2:
            # 二分类：标准分类头
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 2)
            )
            self.ordinal_mode = False
        else:
            # 三分类+：序数回归头
            # 先投影到特征空间
            self.feature_proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            
            # 可学习的阈值，用于区分相邻类别
            # 对于K个类别，需要K-1个阈值
            # 根据PHQ-9边界初始化（转换到log空间）
            # 三分类边界：4.5（0|1分界）和14.5（1|2分界）
            if num_classes == 3:
                # PHQ-9边界值转换到log(1+PHQ)空间
                # 分界点约4.5和14.5，取log(1+x)后约为1.7和2.7
                init_thresholds = torch.tensor([1.7, 2.7])
                print(f"[*] 三分类序数回归：阈值初始化为PHQ-9边界 {init_thresholds.tolist()}")
            else:
                init_thresholds = torch.zeros(num_classes - 1)
            
            self.thresholds = nn.Parameter(init_thresholds)
            
            # 偏置项（全局抑郁程度偏移）
            self.bias = nn.Parameter(torch.tensor(0.0))
            
            self.ordinal_mode = True
    
    def forward(self, x):
        """
        Args:
            x: [B, hidden_dim] 融合特征
        Returns:
            二分类: [B, 2] logits
            多分类: [B, num_classes] logits（从序数概率转换而来）
        """
        if not self.ordinal_mode:
            # 二分类：直接输出logits
            return self.head(x)
        
        # 序数回归模式
        feat = self.feature_proj(x)  # [B, H]
        
        # 计算连续抑郁分数（取平均作为标量分数）
        score = feat.mean(dim=-1) + self.bias  # [B]
        
        # 计算超过每个阈值的累积概率
        # P(类别 > i) = sigmoid(score - threshold[i])
        expanded_score = score.unsqueeze(-1)  # [B, 1]
        thresholds_expanded = self.thresholds.unsqueeze(0)  # [1, K-1]
        
        cum_probs = torch.sigmoid(expanded_score - thresholds_expanded)  # [B, K-1]
        
        # 转换为类别概率
        # P(类别0) = 1 - P(>0)
        # P(类别i) = P(>i-1) - P(>i) for 0 < i < K-1
        # P(类别K-1) = P(>K-2)
        batch_size = x.size(0)
        device = x.device
        
        class_probs = torch.zeros(batch_size, self.num_classes, device=device)
        
        # 第一个类别
        class_probs[:, 0] = 1.0 - cum_probs[:, 0]
        
        # 中间类别
        for i in range(1, self.num_classes - 1):
            class_probs[:, i] = cum_probs[:, i-1] - cum_probs[:, i]
        
        # 最后一个类别
        class_probs[:, -1] = cum_probs[:, -1]
        
        # 裁剪到有效范围防止数值问题
        class_probs = torch.clamp(class_probs, min=1e-8, max=1.0)
        
        # 归一化
        class_probs = class_probs / class_probs.sum(dim=-1, keepdim=True)
        
        # 转换回logits以兼容CrossEntropyLoss
        logits = torch.log(class_probs)
        
        return logits


class AttentionOrdinalDepressionModel(nn.Module):
    """
    基于跨模态注意力和序数回归的抑郁症评估模型
    
    主要改进：
    1. 跨模态注意力替代门控机制，实现更精细的模态交互
    2. 序数回归头（三分类时），利用抑郁程度的序数关系
    3. 保留对比学习对齐
    """
    def __init__(self, num_classes=2, gait_dim=9, text_dim=1024, 
                 hidden_dim=128, dropout=0.3, num_attn_heads=4):
        super().__init__()
        print(f"[*] AttentionOrdinalDepressionModel initialized:")
        print(f"    - Cross-Modal Attention Fusion (heads={num_attn_heads})")
        print(f"    - {'Ordinal Regression' if num_classes > 2 else 'Standard Classification'} Head")
        print(f"    - Contrastive Alignment")
        
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        
        # 1. 独立特征编码器
        self.gait_encoder = MyGaitEncoder(
            input_dim=gait_dim, 
            hidden_dim=hidden_dim, 
            dropout=dropout
        )
        self.fs_proj = TextProjectionLayer(
            input_dim=text_dim, 
            hidden_dim=hidden_dim, 
            dropout=dropout
        )
        
        # 2. 跨模态注意力融合（替代Late Gating）
        self.cross_modal_attn = CrossModalAttention(
            hidden_dim=hidden_dim,
            num_heads=num_attn_heads,
            dropout=dropout
        )
        
        # 3. 对齐映射层（用于对比学习）
        self.align_proj_gait = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.align_proj_text = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # 4. 特征融合增强层
        self.fusion_enhance = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 5. 自适应分类头（根据类别数自动选择）
        self.classifier = AdaptiveClassifier(
            hidden_dim=hidden_dim * 2,  # 拼接后的特征
            num_classes=num_classes,
            dropout=dropout
        )
        
        # 6. 增强回归头（基于融合特征）- 更深+残差连接
        self.regressor_fused = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
            # 注意：不在此处加Softplus，让训练更稳定
        )
        
        # 7. 文本独立回归头（同样增强）
        self.regressor_text = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # 8. 步态独立回归头（辅助回归）
        self.regressor_gait = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(self, gait, text_specific, text_independent=None):
        """
        Args:
            gait: [B, T, gait_dim] 步态序列
            text_specific: [B, text_dim] 文本特定特征
            text_independent: 占位符，不使用
            
        Returns:
            logits: [B, num_classes] 分类logits
            score_fused: [B] 融合PHQ预测
            score_text: [B] 文本PHQ预测
            align_features: dict 对齐特征
        """
        # --- Step 1: 提取步态时序特征 ---
        gait_seq = self.gait_encoder(gait)  # [B, T, H]
        
        # 获取步态全局表示（用于对齐和备用）
        g_mean = gait_seq.mean(dim=1)  # [B, H]
        g_max = gait_seq.max(dim=1)[0]  # [B, H]
        gait_repr = (g_mean + g_max) / 2  # [B, H]
        
        # --- Step 2: 文本特征投影 ---
        fs = self.fs_proj(text_specific)  # [B, H]
        
        # --- Step 3: 跨模态注意力融合（带内容选择门控） ---
        # content_weights: [B, H] 显示文本中哪些维度与步态相关
        fused_feat, content_weights, attn_weights = self.cross_modal_attn(gait_seq, fs)  # [B, H], [B, H], [B, T]
        
        # 拼接融合特征和原始文本特征
        combined_feat = torch.cat([fused_feat, fs], dim=-1)  # [B, H*2]
        
        # 增强融合特征
        enhanced_feat = self.fusion_enhance(combined_feat)  # [B, H]
        
        # --- Step 4: 提取对比对齐特征 ---
        aligned_gait = self.align_proj_gait(gait_repr)  # [B, H]
        aligned_text = self.align_proj_text(fs)  # [B, H]
        align_features = {"gait": aligned_gait, "fs": aligned_text}
        
        # --- Step 5: 双重任务预测 ---
        # 分类
        logits = self.classifier(combined_feat)  # [B, num_classes]
        
        # 回归（使用3个回归头的ensemble）
        raw_fused = self.regressor_fused(combined_feat).squeeze(-1)  # [B]
        raw_text = self.regressor_text(fs).squeeze(-1)  # [B]
        raw_gait = self.regressor_gait(gait_repr).squeeze(-1)  # [B]
        
        # Ensemble：融合预测 = 0.5*fused + 0.3*text + 0.2*gait
        score_fused = torch.nn.functional.softplus(
            0.5 * raw_fused + 0.3 * raw_text + 0.2 * raw_gait
        )
        score_text = torch.nn.functional.softplus(raw_text)
        
        return logits, score_fused, score_text, align_features
    
    def get_attention_weights(self, gait, text_specific):
        """
        获取注意力权重用于可视化分析
        
        Returns:
            content_weights: [B, H] 文本内容选择权重（哪些维度与步态相关）
            attn_weights: [B, T] 跨模态注意力权重（文本关注了哪些步态时间步）
        """
        self.eval()
        with torch.no_grad():
            gait_seq = self.gait_encoder(gait)
            fs = self.fs_proj(text_specific)
            _, content_weights, attn_weights = self.cross_modal_attn(gait_seq, fs)
        return content_weights, attn_weights
