# models/encoders.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        # 形状转为 [batch_size, seq_len, d_model] 以适应 batch_first=True
        self.register_buffer('pe', pe.transpose(0, 1))

    def forward(self, x):
        # x 形状: [B, T, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class MyGaitEncoder(nn.Module):
    def __init__(self, input_dim=9, hidden_dim=128, num_layers=2, nhead=4, dropout=0.5):
        super().__init__()
        
        # 1. 局部特征提取 + 序列大幅降采样
        # 输入形状: [Batch, 9, 512] (注意 Conv1d 的输入是 Channel 在中间)
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=input_dim, out_channels=64, kernel_size=5, stride=2, padding=2), # 512 -> 256
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2), # 256 -> 128
            nn.Conv1d(in_channels=64, out_channels=hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        
        # 位置编码器 (必须保留)
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout)
        
        # 2. 全局关系捕获
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, 
            dim_feedforward=hidden_dim * 2, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        # x 初始形状: [Batch, 512, 9]
        x = x.transpose(1, 2)            # 转换形状适配 Conv1d: [Batch, 9, 512]
        x = self.conv(x)                 # 过 CNN，提取局部特征并降采样
        x = x.transpose(1, 2)            # 转回 Transformer 形状: [Batch, 128, hidden_dim]
        
        x = self.pos_encoder(x)          # 注入位置信息
        x = self.transformer(x)
        return self.norm(x)              # 此时输出已经是高浓度的 128 长度了

class TextProjectionLayer(nn.Module):
    """
    文本特征降维层
    将高维的 LLM 文本特征 (如 1024 维) 映射到与步态特征相同的隐层维度。
    """
    def __init__(self, input_dim=1024, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)