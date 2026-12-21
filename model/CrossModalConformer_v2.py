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
        # x: [B, T, D]
        x = x.transpose(1,2)  # [B, D, T]
        out = sum(conv(x) for conv in self.convs) / len(self.convs)
        out = self.bn(out)
        out = self.act(out)
        return out.transpose(1,2)

class CrossModalAttention(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.att = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(dim)
    def forward(self, x_query, x_kv):
        out, _ = self.att(x_query, x_kv, x_kv)
        return self.norm(out + x_query)

class ConformerBlock(nn.Module):
    """ 增强版轻量 Conformer Block """
    def __init__(self, dim, num_heads=4, conv_kernel_sizes=[3,5,7], dropout=0.1):
        super().__init__()
        self.ff1 = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim*4), nn.GELU(), nn.Linear(dim*4, dim), nn.Dropout(dropout))
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=dropout)
        self.conv = MultiScaleConv(dim, conv_kernel_sizes)
        self.ff2 = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim*4), nn.GELU(), nn.Linear(dim*4, dim), nn.Dropout(dropout))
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
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(dim,1) for _ in range(num_heads)])
    def forward(self, x):
        # x: [B,T,D]
        pooled = []
        for att in self.heads:
            w = F.softmax(att(x).squeeze(-1), dim=-1)  # [B,T]
            mean = torch.sum(x * w.unsqueeze(-1), dim=1)
            std = torch.sqrt(torch.sum(w.unsqueeze(-1)*(x-mean.unsqueeze(1))**2, dim=1)+1e-9)
            pooled.append(torch.cat([mean,std], dim=-1))
        return torch.cat(pooled, dim=-1)  # [B, D*num_heads*2]

class EnhancedCrossModalConformerDownstream(nn.Module):
    """ 增强版 Cross-Modal Conformer Downstream """
    def __init__(self, dim=256, out_dim=2, num_conformer_blocks=2, dropout=0.1):
        super().__init__()
        # 投影
        self.proj_w2v = nn.Sequential(nn.Linear(1024, dim), nn.LayerNorm(dim), nn.Dropout(dropout))
        self.proj_whisper = nn.Sequential(nn.Linear(1280, dim), nn.LayerNorm(dim), nn.Dropout(dropout))

        # 双向 cross attention
        self.cross_att_w2v2whisper = CrossModalAttention(dim, num_heads=4, dropout=dropout)
        self.cross_att_whisper2w2v = CrossModalAttention(dim, num_heads=4, dropout=dropout)

        # Conformer stack
        self.conformers = nn.ModuleList([ConformerBlock(dim, dropout=dropout) for _ in range(num_conformer_blocks)])

        # Attention pooling
        self.pool = AttentionPooling(dim, num_heads=4)

        # 分类器
        pooled_dim = dim*2*4  # 4 heads, mean+std
        self.classifier = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, pooled_dim//2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim//2, out_dim)
        )

    def forward(self, x_w2v, x_whisper):
        # 投影
        x_w2v = self.proj_w2v(x_w2v)
        x_whisper = self.proj_whisper(x_whisper)

        # 双向 cross attention
        x1 = self.cross_att_w2v2whisper(x_w2v, x_whisper)
        x2 = self.cross_att_whisper2w2v(x_whisper, x_w2v)
        x = (x1 + x2)/2  # 融合

        # Conformer stack
        for block in self.conformers:
            x = block(x)

        # Attention Pooling
        emb = self.pool(x)

        # 分类
        out = self.classifier(emb)
        return out, emb
