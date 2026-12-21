import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttention(nn.Module):
    """
    Wav2vec2 query, Whisper key/value
    """
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.att = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x_query, x_kv):
        # x_query, x_kv: [B, T, D]
        out, _ = self.att(x_query, x_kv, x_kv)
        return self.norm(out + x_query)


class ConformerBlock(nn.Module):
    """
    轻量Conformer Encoder Block: FeedForward -> Multi-Head Attention -> Conv -> FeedForward
    """
    def __init__(self, dim, num_heads=4, conv_kernel=31):
        super().__init__()
        self.ff1 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim*4),
            nn.ReLU(),
            nn.Linear(dim*4, dim)
        )
        self.mha = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.conv = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=conv_kernel, padding=conv_kernel//2, groups=1),
            nn.BatchNorm1d(dim),
            nn.ReLU()
        )
        self.ff2 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim*4),
            nn.ReLU(),
            nn.Linear(dim*4, dim)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # FeedForward 1
        x = x + self.ff1(x)
        # MultiHead Attention
        att_out, _ = self.mha(x, x, x)
        x = x + att_out
        # Conv
        x_conv = self.conv(x.transpose(1,2)).transpose(1,2)
        x = x + x_conv
        # FeedForward 2
        x = x + self.ff2(x)
        return self.norm(x)


class AttentionPooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.att = nn.Linear(dim,1)

    def forward(self, x):
        w = F.softmax(self.att(x).squeeze(-1), dim=-1)  # [B, T]
        return torch.sum(x * w.unsqueeze(-1), dim=1)    # [B, D]


class CrossModalConformerDownstream(nn.Module):
    """
    双模态融合 + Conformer + Attention Pooling 下游
    """
    def __init__(self, dim, out_dim=2, num_conformer_blocks=2):
        super().__init__()
        # 线性投影统一维度
        self.proj_w2v = nn.Linear(1024, dim)
        self.proj_whisper = nn.Linear(1280, dim)

        # Cross-modal attention
        self.cross_att = CrossModalAttention(dim, num_heads=4)

        # Conformer encoder
        self.conformers = nn.ModuleList([ConformerBlock(dim) for _ in range(num_conformer_blocks)])

        # Attention pooling
        self.pool = AttentionPooling(dim)

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(dim, dim//2),
            nn.ReLU(),
            nn.Linear(dim//2, out_dim)
        )

    def forward(self, x_w2v, x_whisper):
        # Linear projection
        x_w2v = self.proj_w2v(x_w2v)
        x_whisper = self.proj_whisper(x_whisper)

        # Cross-modal attention
        x = self.cross_att(x_w2v, x_whisper)

        # Conformer encoder
        for block in self.conformers:
            x = block(x)

        # Attention pooling
        emb = self.pool(x)

        # 分类
        out = self.classifier(emb)

        return out, emb
