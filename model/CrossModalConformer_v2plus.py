import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleConv(nn.Module):
    """ 多尺度卷积增强 """
    def __init__(self, dim, kernel_sizes=[3,5,7]):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(dim, dim, k, padding=k//2) for k in kernel_sizes
        ])
        self.bn = nn.BatchNorm1d(dim)
        self.act = nn.GELU()
    def forward(self, x):
        x = x.transpose(1,2)
        out = sum(conv(x) for conv in self.convs) / len(self.convs)
        out = self.bn(out)
        out = self.act(out)
        return out.transpose(1,2)


class CrossModalAttention(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.att = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(dim)
    def forward(self, x_query, x_kv):
        out, _ = self.att(x_query, x_kv, x_kv)
        return self.norm(out + x_query)

class ConformerBlock(nn.Module):
    """ 扩容版 Conformer Block """
    def __init__(self, dim, num_heads=8, conv_kernel_sizes=[3,5,7], dropout=0.1, ffn_multiplier=6):  # <<< MODIFIED: num_heads & ffn_multiplier
        super().__init__()
        self.ff1 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim*ffn_multiplier),  # <<< MODIFIED: FFN 宽度
            nn.GELU(),
            nn.Linear(dim*ffn_multiplier, dim),  # <<< MODIFIED: FFN 宽度
            nn.Dropout(dropout)
        )
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=dropout)  # <<< MODIFIED: num_heads
        self.conv = MultiScaleConv(dim, conv_kernel_sizes)
        self.ff2 = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim*ffn_multiplier),  # <<< MODIFIED: FFN 宽度
            nn.GELU(),
            nn.Linear(dim*ffn_multiplier, dim),  # <<< MODIFIED: FFN 宽度
            nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(dim)
    def forward(self, x):
        x = x + self.ff1(x)
        att_out, _ = self.mha(x, x, x)
        x = x + att_out
        x = x + self.conv(x)
        x = x + self.ff2(x)
        return self.norm(x)

class AttentionPooling(nn.Module):
    """ 多头 + 统计 pooling """
    def __init__(self, dim, num_heads=8):  # <<< MODIFIED: num_heads
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(dim,1) for _ in range(num_heads)])
    def forward(self, x):
        pooled = []
        for att in self.heads:
            w = F.softmax(att(x).squeeze(-1), dim=-1)
            mean = torch.sum(x * w.unsqueeze(-1), dim=1)
            std = torch.sqrt(torch.sum(w.unsqueeze(-1)*(x-mean.unsqueeze(1))**2, dim=1)+1e-9)
            pooled.append(torch.cat([mean,std], dim=-1))
        return torch.cat(pooled, dim=-1)

class LargeCrossModalConformerDownstream(nn.Module):
    """ 扩容下游网络，支持双向 cross-attention 融合 """
    def __init__(self, upstream_dim=1024, whisper_dim=1280, dim=512, 
                 num_conformer_blocks=6, num_heads=8, out_dim=2, dropout=0.1, ffn_multiplier=6):
        super().__init__()
        # 投影层
        self.proj_w2v = nn.Sequential(
            nn.Linear(upstream_dim, dim),
            nn.LayerNorm(dim),
            nn.Dropout(dropout)
        )
        self.proj_whisper = nn.Sequential(
            nn.Linear(whisper_dim, dim),
            nn.LayerNorm(dim),
            nn.Dropout(dropout)
        )

        # 双向 cross-attention
        self.cross_att_w2v2whisper = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.cross_att_whisper2w2v = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=dropout)

        # Conformer Stack
        self.conformers = nn.ModuleList([
            ConformerBlock(dim, num_heads=num_heads, ffn_multiplier=ffn_multiplier, dropout=dropout) 
            for _ in range(num_conformer_blocks)
        ])

        # Attention Pooling
        self.pool = AttentionPooling(dim, num_heads=num_heads)

        # 分类器
        pooled_dim = dim * 2 * num_heads
        self.classifier = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, pooled_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, out_dim)
        )

    def forward(self, hs_wav2vec2, hs_whisper):
        # 投影
        x_w2v = self.proj_w2v(hs_wav2vec2)
        x_whisper = self.proj_whisper(hs_whisper)

        # 双向 cross-attention 融合
        x1, _ = self.cross_att_w2v2whisper(x_w2v, x_whisper, x_whisper)
        x2, _ = self.cross_att_whisper2w2v(x_whisper, x_w2v, x_w2v)
        x = (x1 + x2)/2

        # Conformer Stack
        for block in self.conformers:
            x = block(x)

        # Attention Pooling
        emb = self.pool(x)

        # 分类器
        out = self.classifier(emb)
        return out, emb