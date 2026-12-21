import torch
import torch.nn as nn
from .LCNN import BLSTMLayer
from s3prl.nn import S3PRLUpstream, Featurizer
import whisper
from .LCNN import BLSTMLayer, LCNN
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, device,
                 whisper_model_name="turbo",
                 wav2vec2_model_name="xls_r_300m",
                 ):
        super().__init__()
        self.device = device

        self.whisper_model_encoder = whisper.load_model(whisper_model_name).encoder.to(self.device)

        # for param in self.whisper_model_encoder.parameters():
        #     param.requires_grad = False
        
        self.lcnn = LCNN(input_channels=1, num_coefficients=240)
        self.lcnn = LCNN(input_channels=1, num_coefficients=240)

    def forward(self, x, x_len):
        mel = whisper.log_mel_spectrogram(x, n_mels=128)
        hs_whisper = self.whisper_model_encoder(mel)

        output = self.lcnn(hs_whisper)
        
        return output