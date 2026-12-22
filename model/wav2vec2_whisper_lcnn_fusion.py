import torch
import torch.nn as nn
import torch.nn.functional as F
import whisper

from s3prl.nn import S3PRLUpstream, Featurizer
from .LCNN import LCNN


class Model(nn.Module):
    """wav2vec2/Whisper fusion with the MultiSiFer LCNN downstream.

    fusion_mode:
        B - Whisper only
        C - feature concatenation followed by projection
        D - learnable global weighted sum
        E - frame-wise gated fusion
    """
    def __init__(self, device, input_size=480, whisper_model_name="turbo",
                 wav2vec2_model_name="xls_r_300m", fusion_mode="C",
                 wav_layers=None, **kwargs):
        super().__init__()
        self.device = device
        self.fusion_mode = fusion_mode.upper()
        self.input_size = input_size
        if wav_layers is None:
            wav_layers = list(range(25))

        self.wav2vec2_model = S3PRLUpstream(name=wav2vec2_model_name)
        self.featurizer = Featurizer(self.wav2vec2_model, wav_layers)
        self.whisper_model_encoder = whisper.load_model(whisper_model_name).encoder

        self.proj_wav = nn.Sequential(
            nn.Linear(1024, input_size), nn.LayerNorm(input_size)
        )
        self.proj_whisper = nn.Sequential(
            nn.Linear(1280, input_size), nn.LayerNorm(input_size)
        )

        if self.fusion_mode == "C":
            self.fusion_proj = nn.Sequential(
                nn.Linear(input_size * 2, input_size),
                nn.LayerNorm(input_size), nn.GELU()
            )
        elif self.fusion_mode == "D":
            self.fusion_logits = nn.Parameter(torch.zeros(2))
        elif self.fusion_mode == "E":
            self.gate = nn.Sequential(
                nn.Linear(input_size * 2, input_size),
                nn.GELU(), nn.Linear(input_size, input_size), nn.Sigmoid()
            )
        elif self.fusion_mode != "B":
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")

        self.lcnn = LCNN(input_channels=1, num_coefficients=input_size // 2)

    @staticmethod
    def _align_time(x, target_len):
        if x.size(1) == target_len:
            return x
        x = F.interpolate(x.transpose(1, 2), size=target_len,
                          mode="linear", align_corners=False)
        return x.transpose(1, 2)

    def forward(self, x, x_len):
        all_hs, all_hs_len = self.wav2vec2_model(x, x_len)
        hs_wav, _ = self.featurizer(all_hs, all_hs_len)

        # This is the Whisper extraction path already used in grad_exp.
        mel = whisper.log_mel_spectrogram(x, n_mels=128)
        hs_whisper = self.whisper_model_encoder(mel)

        hs_wav = self.proj_wav(hs_wav)
        hs_whisper = self.proj_whisper(hs_whisper)
        hs_whisper = self._align_time(hs_whisper, hs_wav.size(1))

        if self.fusion_mode == "B":
            fused = hs_whisper
        elif self.fusion_mode == "C":
            fused = self.fusion_proj(torch.cat([hs_wav, hs_whisper], dim=-1))
        elif self.fusion_mode == "D":
            weights = torch.softmax(self.fusion_logits, dim=0)
            fused = weights[0] * hs_wav + weights[1] * hs_whisper
        else:
            gate = self.gate(torch.cat([hs_wav, hs_whisper], dim=-1))
            fused = (1.0 - gate) * hs_wav + gate * hs_whisper

        return self.lcnn(fused)
