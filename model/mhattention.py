import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttentionFeaturizer(nn.Module):
    def __init__(
        self,
        upstream,
        layer_selections: list = None,
        normalize: bool = False,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        assert len(set(upstream.hidden_sizes)) == 1
        self._output_size = upstream.hidden_sizes[0]


        self._downsample_rate = upstream.downsample_rates[0]
        self.normalize = normalize
        
        # 选层逻辑
        self.layer_selections = layer_selections or list(range(upstream.num_layers))
        num_selected_layers = len(self.layer_selections)

        # Self-Attention 层
        # 我们把 num_layers 当作 sequence length
        self.self_attn = nn.MultiheadAttention(
            embed_dim=self._output_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True 
        )
        
        # 最后的融合池化：将多层输出压缩回一层
        # 方案 A: 学习一个感知的 Query (类似 CLS token 或 Attention Pooling)
        self.attention_pooling = nn.Linear(self._output_size, 1)

    def _weighted_sum(self, all_hs, all_lens):
        # stacked_hs shape: (num_layers, batch, seq_len, hidden_size)
        stacked_hs = torch.stack(all_hs, dim=0)
        
        if self.normalize:
            stacked_hs = F.layer_norm(stacked_hs, (stacked_hs.shape[-1],))

        # 维度重塑以适应 MultiheadAttention (batch_first=True)
        # 目标: (batch * seq_len, num_layers, hidden_size)
        num_l, bsz, max_len, h_size = stacked_hs.shape
        # 将 batch 和 seq_len 合并，把“层”作为序列长度
        reshaped_hs = stacked_hs.permute(1, 2, 0, 3).reshape(-1, num_l, h_size)

        # --- Self-Attention 核心 ---
        # attn_output: (batch * seq_len, num_layers, hidden_size)
        attn_output, _ = self.self_attn(reshaped_hs, reshaped_hs, reshaped_hs)
        
        # --- 融合池化 (Pooling) ---
        # 我们需要从 num_layers 个向量中提取出 1 个
        # 采用 Cross-layer Pooling: 计算每一层经过 Self-Attn 后的权重
        pooling_logits = self.attention_pooling(attn_output) # (B*S, num_l, 1)
        pooling_weights = F.softmax(pooling_logits, dim=1)
        
        # 加权融合: (B*S, 1, num_l) @ (B*S, num_l, h_size) -> (B*S, 1, h_size)
        fused_hs = torch.bmm(pooling_weights.transpose(1, 2), attn_output)
        
        # 还原维度: (batch, seq_len, hidden_size)
        fused_hs = fused_hs.view(bsz, max_len, h_size)

        return fused_hs, all_lens[0]

    def forward(self, all_hs, all_lens):
        if len(all_hs) == 1:
            return all_hs[0], all_lens[0]

        all_hs = [h for idx, h in enumerate(all_hs) if idx in self.layer_selections]
        all_lens = [l for idx, l in enumerate(all_lens) if idx in self.layer_selections]
        
        return self._weighted_sum(all_hs, all_lens)