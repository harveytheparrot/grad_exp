import torch
import torch.nn as nn
from s3prl.nn import S3PRLUpstream, Featurizer
import whisper
from .CrossModalConformer_v3 import EnhancedCrossModalConformerDownstream
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, device,
                 whisper_model_name="turbo",
                 wav2vec2_model_name="xls_r_300m"):
        super().__init__()
        self.device = device
        
        # [Original]: input_size = 256
        # [Modified]: 提升隐藏层维度以容纳更丰富的内容语义
        input_size = 512 

        layers_id_wav2vec2 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
        
        self.whisper_model_encoder = whisper.load_model(whisper_model_name).encoder.to(self.device)
        self.wav2vec2_model = S3PRLUpstream(name=wav2vec2_model_name).to(self.device)
        self.featurizer = Featurizer(self.wav2vec2_model, layers_id_wav2vec2).to(self.device)
        
        # 适配新的下游类
        self.downstream = EnhancedCrossModalConformerDownstream(dim=input_size, out_dim=2)

    def forward(self, x, x_len):
        # Wav2vec2 路径
        all_hs, all_hs_len = self.wav2vec2_model(x, x_len)
        hs_wav2vec2, hs_len = self.featurizer(all_hs, all_hs_len) 
        
        # Whisper 路径
        mel = whisper.log_mel_spectrogram(x, n_mels=128)
        hs_whisper = self.whisper_model_encoder(mel)
        
        # 运行增强版下游逻辑
        output, emb = self.downstream(hs_wav2vec2, hs_whisper)
        
        return output