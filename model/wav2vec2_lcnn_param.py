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

        layers_id_wav2vec2 = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
        

        self.wav2vec2_model = S3PRLUpstream(name=wav2vec2_model_name).to(self.device)
        self.featurizer = Featurizer(self.wav2vec2_model, layers_id_wav2vec2).to(self.device)

        # for param in self.wav2vec2_model.parameters():
        #     param.requires_grad = False


        self.lcnn = LCNN(input_channels=1, num_coefficients=192)
        # self.lcnn = LCNN(input_channels=1, num_coefficients=240)

    def forward(self, x, x_len):
        # print(f"x device: {x.device}")  
        # print(f"wav2vec2 device: {next(self.wav2vec2_model.parameters()).device}")  
        all_hs, all_hs_len = self.wav2vec2_model(x, x_len)
        hs_wav2vec2, hs_len = self.featurizer(all_hs, all_hs_len) 

        
        output = self.lcnn(hs_wav2vec2)
        return output