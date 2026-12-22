from .wav2vec2_whisper_lcnn_fusion import Model as _Base


class Model(_Base):
    def __init__(self, device):
        super().__init__(device=device, fusion_mode="D")
