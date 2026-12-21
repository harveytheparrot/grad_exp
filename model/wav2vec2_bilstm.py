import torch
import torch.nn as nn
from .LCNN import BLSTMLayer
from s3prl.nn import S3PRLUpstream, Featurizer
import whisper
from .LCNN import BLSTMLayer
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
        hidden_size = 384

        layers_id_wav2vec2 = [0,24]
        # 加载预训练模型
        # self.whisper_model = whisper.load_model(whisper_model_name).to(self.device)
        # self.whisper_model_encoder = whisper.load_model(whisper_model_name).encoder.to(self.device)

        # for param in self.whisper_model_encoder.parameters():
        #     param.requires_grad = False
        

        self.wav2vec2_model = S3PRLUpstream(name=wav2vec2_model_name).to(self.device)
        self.featurizer = Featurizer(self.wav2vec2_model, layers_id_wav2vec2).to(self.device)

        for param in self.wav2vec2_model.parameters():
            param.requires_grad = False

        # 在每个预训练模型后接入 BiLSTM 层

        self.proj = nn.Linear(1024, input_size)
        self.proj_whisper = nn.Linear(1280, input_size)

        self.batchnorm = nn.BatchNorm1d(num_features=250)
        # self.batchnorm_wav2vec2 = nn.BatchNorm1d(num_features=250)
        # self.batchnorm_whisper = nn.BatchNorm1d(num_features=1500)

        self.selu = nn.SELU()

        self.lstm = nn.Sequential(
                BLSTMLayer(input_size, hidden_size),
                BLSTMLayer(hidden_size, hidden_size)
        )    

        # self.fusion_weights = nn.Parameter(torch.ones(2, requires_grad=True))
        self.out_layer = nn.Linear(hidden_size, 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, x_len):
        # print(f"x device: {x.device}")  
        # print(f"wav2vec2 device: {next(self.wav2vec2_model.parameters()).device}")  
        all_hs, all_hs_len = self.wav2vec2_model(x, x_len)
        hs_wav2vec2, hs_len = self.featurizer(all_hs, all_hs_len) 
        
        # x_pad = whisper.pad_or_trim(x)
        # mel = whisper.log_mel_spectrogram(x_pad, n_mels=128)

        # mel = whisper.log_mel_spectrogram(x, n_mels=128)
        # hs_whisper = self.whisper_model_encoder(mel)

        # hs_whisper = hs_whisper[:,0:250,:]

        x = self.proj(hs_wav2vec2)
        # x_whisper = self.proj_whisper(hs_whisper)

        x = self.batchnorm(x)
        # x_whisper = self.batchnorm(x_whisper)

        x = self.selu(x)
        # x_whisper = self.selu(x_whisper)

        lstm_out = self.lstm(x)
        lstm_out = lstm_out[:,-1,:]
        # lstm_out_tmp = lstm_out.view(-1)

        # lstm_out_whisper = self.lstm(x_whisper)
        # lstm_out_whisper = lstm_out_whisper[:, -1, :]
        # lstm_out_whisper_tmp = lstm_out_whisper.view(-1)

        # norm_weights = F.softmax(self.fusion_weights, dim=-1)

        # x_fusion = torch.matmul(norm_weights, torch.vstack([lstm_out_tmp, lstm_out_whisper_tmp]))
        # x_fusion = x_fusion.view(lstm_out.shape)

        # output = self.out_layer(x_fusion)
        output = self.out_layer(lstm_out)
        # output = self.sigmoid(output)
        
        return output