import torch
import torch.nn as nn
from s3prl.nn import S3PRLUpstream, Featurizer
import whisper
from .LCNN import LCNN
import torch.nn.functional as F
import math


class CrossAttentionFusion(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim
        # Q, K, V 投影
        self.W_q = nn.Linear(feature_dim, feature_dim)
        self.W_k = nn.Linear(feature_dim, feature_dim)
        self.W_v = nn.Linear(feature_dim, feature_dim)
        # 融合后投影
        self.out_proj = nn.Linear(feature_dim, feature_dim)

    def forward(self, x_w2v, x_whisper):
        """
        x_w2v: [B, T1, C]
        x_whisper: [B, T2, C]
        """
        Q = self.W_q(x_w2v)         # [B, T1, C]
        K = self.W_k(x_whisper)     # [B, T2, C]
        V = self.W_v(x_whisper)     # [B, T2, C]

        # 注意力分数
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.feature_dim)  # [B, T1, T2]
        attn_probs = F.softmax(attn_scores, dim=-1)                                         # [B, T1, T2]

        # 融合
        x_fusion = torch.matmul(attn_probs, V)  # [B, T1, C]
        x_fusion = self.out_proj(x_fusion)      # 可选线性投影
        return x_fusion


class Model(nn.Module):
    def __init__(self, device,
                 whisper_model_name="turbo",
                 wav2vec2_model_name="xls_r_300m",
                 ):
        super().__init__()
        self.device = device
        input_size = 256

        layers_id_wav2vec2 = list(range(25))
        self.whisper_model_encoder = whisper.load_model(whisper_model_name).encoder.to(self.device)
        self.wav2vec2_model = S3PRLUpstream(name=wav2vec2_model_name).to(self.device)
        self.featurizer = Featurizer(self.wav2vec2_model, layers_id_wav2vec2).to(self.device)

        self.proj = nn.Linear(1024, input_size)
        self.proj_whisper = nn.Linear(1280, input_size)

        # LCNN
        self.lcnn = LCNN(input_channels=1, num_coefficients=240)

        # 跨注意力融合模块
        self.cross_attn = CrossAttentionFusion(feature_dim=input_size)

    def forward(self, x, x_len):
        # Wav2Vec2 特征
        all_hs, all_hs_len = self.wav2vec2_model(x, x_len)
        hs_wav2vec2, hs_len = self.featurizer(all_hs, all_hs_len)
        x_w2v = self.proj(hs_wav2vec2)  # [B, T1, C]

        # Whisper 特征
        mel = whisper.log_mel_spectrogram(x, n_mels=128)
        hs_whisper = self.whisper_model_encoder(mel)
        x_whisper = self.proj_whisper(hs_whisper)  # [B, T2, C]

        # 如果时间长度不一致，可以插值对齐
        if x_whisper.shape[1] != x_w2v.shape[1]:
            x_whisper = F.interpolate(
                x_whisper.transpose(1, 2), size=x_w2v.shape[1], mode='linear', align_corners=False
            ).transpose(1, 2)

        # 跨注意力融合
        x_fusion = self.cross_attn(x_w2v, x_whisper)  # [B, T, C]

        # LCNN 输入需要 [B, 1, T, C]
        x_fusion = x_fusion.unsqueeze(1)
        output = self.lcnn(x_fusion)

        return output
