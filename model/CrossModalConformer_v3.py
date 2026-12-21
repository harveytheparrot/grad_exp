import torch
import torch.nn as nn
import torch.nn.functional as F
from s3prl.nn import S3PRLUpstream, Featurizer
import whisper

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
        # [修改说明]: 这里保持不变，但调用逻辑变了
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

# ==========================================
# 核心下游模型 (重点修改区域)
# ==========================================

class EnhancedCrossModalConformerDownstream(nn.Module):
    """ 增强版 Cross-Modal Conformer Downstream (Consistency Aware) """
    def __init__(self, dim=512, out_dim=2, num_conformer_blocks=2, dropout=0.1): 
        super().__init__()
        self.dim = dim

        # 投影层
        self.proj_w2v = nn.Sequential(nn.Linear(1024, dim), nn.LayerNorm(dim), nn.Dropout(dropout))
        self.proj_whisper = nn.Sequential(nn.Linear(1280, dim), nn.LayerNorm(dim), nn.Dropout(dropout))

        # [Modified]: 改为单向引导注意力，由声学查询内容
        self.cross_att = CrossModalAttention(dim, num_heads=4, dropout=dropout)

        # [Modified]: 采用两层分步压缩，缓解信息漏斗过窄问题
        self.fusion_proj = nn.Sequential(
            nn.Linear(dim * 4, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim)
        )

        # Conformer 堆栈与池化保持原有逻辑
        self.conformers = nn.ModuleList([ConformerBlock(dim, dropout=dropout) for _ in range(num_conformer_blocks)])
        self.pool = AttentionPooling(dim, num_heads=4)

        # 分类器
        pooled_dim = dim * 2 * 4 
        self.classifier = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, pooled_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim // 2, out_dim)
        )

    def forward(self, x_w2v, x_whisper):
        # [Modified]: 新增强制时间轴对齐逻辑
        # 解决 Whisper 和 Wav2vec2 帧数微弱差异导致的特征错位
        if x_w2v.shape[1] != x_whisper.shape[1]:
            x_whisper = x_whisper.transpose(1, 2)
            x_whisper = F.interpolate(x_whisper, size=x_w2v.shape[1], mode='linear', align_corners=False)
            x_whisper = x_whisper.transpose(1, 2)

        # 1. 投影到统一维度
        x_w2v = self.proj_w2v(x_w2v)
        x_whisper = self.proj_whisper(x_whisper)

        # [Original]: 简单的对称融合
        # x1 = self.cross_att_w2v2whisper(x_w2v, x_whisper)
        # x2 = self.cross_att_whisper2w2v(x_whisper, x_w2v)
        # x = (x1 + x2)/2  

        # [Modified]: 捕获“声学-语义”不一致性的融合逻辑
        # 以声学为基准，寻找对应的语义上下文
        x_context = self.cross_att(x_query=x_w2v, x_kv=x_whisper)
        
        # 显式构造异常检测特征
        diff = torch.abs(x_w2v - x_context) # 不一致性（异常痕迹）
        prod = x_w2v * x_context            # 一致性强度
        
        # 四路特征拼接：原始声学 + 语义锚点 + 差异 + 乘积相关性
        x_combined = torch.cat([x_w2v, x_context, diff, prod], dim=-1)

        # 通过分步投影层压缩维度
        x = self.fusion_proj(x_combined)

        # Conformer stack
        for block in self.conformers:
            x = block(x)

        # Pooling & Classification
        emb = self.pool(x)
        out = self.classifier(emb)
        return out, emb