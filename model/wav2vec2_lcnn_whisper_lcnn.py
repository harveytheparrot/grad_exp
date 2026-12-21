import torch
import torch.nn as nn
from s3prl.nn import S3PRLUpstream, Featurizer
import whisper
from .LCNN import LCNN
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, device,
                 whisper_model_name="turbo",
                 wav2vec2_model_name="xls_r_300m",
                 ):
        super().__init__()
        self.device = device
        #LSTM parameters 
        input_size = 256
        hidden_size = 480

        layers_id_wav2vec2 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
        # 加载预训练模型
        # self.whisper_model = whisper.load_model(whisper_model_name).to(self.device)
        self.whisper_model_encoder = whisper.load_model(whisper_model_name).encoder.to(self.device)

        # for param in self.whisper_model_encoder.parameters():
        #     param.requires_grad = False

        

        self.wav2vec2_model = S3PRLUpstream(name=wav2vec2_model_name).to(self.device)
        self.featurizer = Featurizer(self.wav2vec2_model, layers_id_wav2vec2).to(self.device)
        
        # for param in self.wav2vec2_model.parameters():
        #     param.requires_grad = False

        self.proj = nn.Linear(1024, input_size)
        self.proj_whisper = nn.Linear(1280, input_size)
        # self.lcnn = LCNN(input_channels=1, num_coefficients=192)
        self.lcnn = LCNN(input_channels=1, num_coefficients=240)

        self.fusion_weights = nn.Parameter(torch.ones(2, requires_grad=True))
        self.out_layer = nn.Linear(hidden_size, 2)
        # self.sigmoid = nn.Sigmoid()

    def forward(self, x, x_len):

        all_hs, all_hs_len = self.wav2vec2_model(x, x_len)
        hs_wav2vec2, hs_len = self.featurizer(all_hs, all_hs_len) 
        
        mel = whisper.log_mel_spectrogram(x, n_mels=128)
        hs_whisper = self.whisper_model_encoder(mel)

        x = self.proj(hs_wav2vec2)
        x_whisper = self.proj_whisper(hs_whisper)

        emb_w2v = self.lcnn.get_hidden_state(x)      # [B, E]
        emb_whisper = self.lcnn.get_hidden_state(x_whisper)
        norm_weights = F.softmax(self.fusion_weights, dim=-1)
        fused_emb = (
        norm_weights[0] * emb_w2v +
        norm_weights[1] * emb_whisper
        )    
        # print(fused_emb.shape)
        output = self.out_layer(fused_emb)
        return output