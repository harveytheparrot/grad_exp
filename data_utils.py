import numpy as np
import soundfile as sf
import torch
from torch import Tensor
from torch.utils.data import Dataset
import os 
import librosa
import whisper

___author__ = "Hemlata Tak, Jee-weon Jung"
__email__ = "tak@eurecom.fr, jeeweon.jung@navercorp.com"


def genSpoof_list(dir_meta, is_train=False, is_eval=False):

    d_meta = {}
    file_list = []
    with open(dir_meta, "r") as f:
        l_meta = f.readlines()

    if is_train:
        for line in l_meta:
            _, key, _, _, label = line.strip().split(" ")
            file_list.append(key)
            d_meta[key] = 1 if label == "bonafide" else 0
        return d_meta, file_list

    elif is_eval:
        for line in l_meta:
            _, key, _, _, _ = line.strip().split(" ")
            #key = line.strip()
            file_list.append(key)
        return file_list
    else:
        for line in l_meta:
            _, key, _, _, label = line.strip().split(" ")
            file_list.append(key)
            d_meta[key] = 1 if label == "bonafide" else 0
        return d_meta, file_list

def genSpoof_list_2021(dir_meta, track):
    file_list = []
    with open(dir_meta, "r") as f:
        l_meta = f.readlines()

    for line in l_meta:
        if track == "DF":
            _, key, _, _, _, _, _, _, _, _, _, _, _ = line.strip().split(" ")
        elif track == "LA":
            _, key, _, _, _, _, _, _ = line.strip().split(" ")
        #key = line.strip()
        file_list.append(key)
    return file_list

def genSpoof_list_HAD(dir_meta):
    d_meta = {}
    file_list = []
    with open(dir_meta, "r") as f:
        l_meta = f.readlines()

    for line in l_meta:
        key, _, label = line.strip().split(" ")
        #key = line.strip()
        file_list.append(key)
        d_meta[key] = 1 if label == '1' else 0
    return d_meta, file_list

def genSpoof_list_HAD_devtest(dir_meta):
    d_meta = {}
    file_list = []
    with open(dir_meta, "r") as f:
        l_meta = f.readlines()

    for line in l_meta:
        key, _, _ = line.strip().split(" ")
        #key = line.strip()
        file_list.append(key)
    return file_list

def pad(x, max_len=64600):
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    # need to pad
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (1, num_repeats))[:, :max_len][0]
    return padded_x


def pad_random(x: np.ndarray, max_len: int = 64600):
    x_len = x.shape[0]
    # if duration is already long enough
    if x_len > max_len:
        stt = np.random.randint(x_len - max_len)
        return x[stt:stt + max_len]

    # if too short
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (num_repeats))[:max_len]
    return padded_x


class Dataset_ASVspoof2019_train(Dataset):
    def __init__(self, list_IDs, labels, base_dir):
        """self.list_IDs	: list of strings (each string: utt key),
           self.labels      : dictionary (key: utt key, value: label integer)"""
        self.list_IDs = list_IDs
        self.labels = labels
        self.base_dir = base_dir
        self.cut = 64600  # take ~4 sec audio (64600 samples)

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        # X, _ = sf.read(str(self.base_dir / f"flac/{key}.flac"))
        X, _ = librosa.load(str(self.base_dir / f"flac/{key}.flac"), sr=16000)
        X_pad = pad_random(X, self.cut)
        x_inp = Tensor(X_pad)
        y = self.labels[key]
        return x_inp, y
    


class Dataset_ASVspoof2019_train_5s(Dataset):
    def __init__(self, list_IDs, labels, base_dir):
        """self.list_IDs	: list of strings (each string: utt key),
           self.labels      : dictionary (key: utt key, value: label integer)"""
        self.list_IDs = list_IDs
        self.labels = labels
        self.base_dir = base_dir
        self.cut = 80000

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        # X, _ = sf.read(str(self.base_dir / f"flac/{key}.flac"))
        X, _ = librosa.load(str(self.base_dir / f"flac/{key}.flac"), sr=16000)
        X_pad = pad_random(X, self.cut)
        x_inp = Tensor(X_pad)
        y = self.labels[key]
        return x_inp, y
    

class Dataset_HAD(Dataset):
    def __init__(self, list_IDs, labels, base_dir):
        """self.list_IDs	: list of strings (each string: utt key),
           self.labels      : dictionary (key: utt key, value: label integer)"""
        self.list_IDs = list_IDs
        self.labels = labels
        self.base_dir = base_dir
        self.cut = 64600  # take ~4 sec audio (64600 samples)

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        # X, _ = sf.read(str(self.base_dir / f"flac/{key}.flac"))
        X, _ = librosa.load(str(self.base_dir / f"{key}.flac"), sr=16000)
        X_pad = pad_random(X, self.cut)
        x_inp = Tensor(X_pad)
        y = self.labels[key]
        return x_inp, y
    
# class Dataset_HAD_whisper(Dataset):
#     def __init__(self, list_IDs, labels, base_dir, model_name="turbo"):
#         """
#         list_IDs : list of strings (每个字符串代表一个 utterance 的 key)
#         labels   : 字典，key 为 utterance key，value 为标签（例如整数）
#         base_dir : 音频文件所在的基础路径
#         model_name: Whisper 模型名称，默认使用 "turbo"
#         """
#         self.list_IDs = list_IDs
#         self.labels = labels
#         self.base_dir = base_dir
#         # 加载 Whisper 模型，主要用于获取模型参数（例如 n_mels）和使用预处理函数
#         self.model = whisper.load_model(model_name)

#     def __len__(self):
#         return len(self.list_IDs)

#     def __getitem__(self, index):
#         key = self.list_IDs[index]
#         file_path = os.path.join(self.base_dir, f"{key}.flac")      
#         audio = whisper.load_audio(file_path)      
#         audio = whisper.pad_or_trim(audio)
        
#         mel = whisper.log_mel_spectrogram(audio, n_mels=self.model.dims.n_mels)
#         y = self.labels[key]
#         return mel, y


class Dataset_HAD_whisper(Dataset):
    def __init__(self, list_IDs, labels, base_dir):
        """
        list_IDs : list of strings (每个字符串代表一个 utterance 的 key)
        labels   : 字典，key 为 utterance key，value 为标签（例如整数）
        base_dir : 音频文件所在的基础路径
        model_name: Whisper 模型名称，默认使用 "turbo"
        """
        self.list_IDs = list_IDs
        self.labels = labels
        self.base_dir = base_dir
        # 加载 Whisper 模型，主要用于获取模型参数（例如 n_mels）和使用预处理函数

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        file_path = os.path.join(self.base_dir, f"{key}.flac")      
        audio = whisper.load_audio(file_path)      
        audio = whisper.pad_or_trim(audio)
        
        mel = whisper.log_mel_spectrogram(audio, n_mels=128)
        y = self.labels[key]
        return mel, y


class Dataset_HAD_whisper_4s(Dataset):
    def __init__(self, list_IDs, labels, base_dir):
        """self.list_IDs	: list of strings (each string: utt key),
           self.labels      : dictionary (key: utt key, value: label integer)"""
        self.list_IDs = list_IDs
        self.labels = labels
        self.base_dir = base_dir
        # self.cut = 64600  # take ~4 sec audio (64600 samples)

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        # X, _ = sf.read(str(self.base_dir / f"flac/{key}.flac"))
        X, _ = librosa.load(str(self.base_dir / f"{key}.flac"), sr=16000)
        X_pad = whisper.pad_or_trim(X)
        # x_inp = Tensor(X_pad)
        mel = whisper.log_mel_spectrogram(X_pad, n_mels=128)
        # mel = whisper.log_mel_spectrogram(X_pad)
        y = self.labels[key]
        return mel, y

    

class Dataset_HAD_devtest(Dataset):
    def __init__(self, list_IDs, base_dir):
        """self.list_IDs	: list of strings (each string: utt key),
           self.labels      : dictionary (key: utt key, value: label integer)"""
        self.list_IDs = list_IDs
        self.base_dir = base_dir
        self.cut = 64600  # take ~4 sec audio (64600 samples)

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        X, _ = librosa.load(str(self.base_dir / f"{key}.flac"), sr=16000)
        X_pad = pad_random(X, self.cut)
        x_inp = Tensor(X_pad)
        return x_inp, key
    

# class Dataset_HAD_devtest_whisper(Dataset):
#     def __init__(self, list_IDs, base_dir, model_name="turbo"):
#         """
#         Args:
#             list_IDs (list): 每个元素是一个 utterance 的 key (字符串)。
#             base_dir (str): 音频文件所在的目录。
#             model_name (str): 使用的 Whisper 模型名称，默认 "turbo"。
#         """
#         self.list_IDs = list_IDs
#         self.base_dir = base_dir
#         self.model = whisper.load_model(model_name)

#     def __len__(self):
#         return len(self.list_IDs)

#     def __getitem__(self, index):
#         key = self.list_IDs[index]
#         file_path = os.path.join(self.base_dir, f"{key}.flac")
#         audio = whisper.load_audio(file_path)
#         audio = whisper.pad_or_trim(audio)
#         mel = whisper.log_mel_spectrogram(audio, n_mels=self.model.dims.n_mels)
#         return mel, key


class Dataset_HAD_devtest_whisper(Dataset):
    def __init__(self, list_IDs, base_dir):
        """
        Args:
            list_IDs (list): 每个元素是一个 utterance 的 key (字符串)。
            base_dir (str): 音频文件所在的目录。
            model_name (str): 使用的 Whisper 模型名称，默认 "turbo"。
        """
        self.list_IDs = list_IDs
        self.base_dir = base_dir

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        file_path = os.path.join(self.base_dir, f"{key}.flac")
        audio = whisper.load_audio(file_path)
        audio = whisper.pad_or_trim(audio)
        mel = whisper.log_mel_spectrogram(audio, n_mels=128)
        return mel, key


# class Dataset_HAD_devtest_whisper_4s(Dataset):
#     def __init__(self, list_IDs, base_dir):
#         """self.list_IDs	: list of strings (each string: utt key),
#            self.labels      : dictionary (key: utt key, value: label integer)"""
#         self.list_IDs = list_IDs
#         self.base_dir = base_dir
#         # self.cut = 64600  # take ~4 sec audio (64600 samples)

#     def __len__(self):
#         return len(self.list_IDs)

#     def __getitem__(self, index):
#         key = self.list_IDs[index]
#         X, _ = librosa.load(str(self.base_dir / f"{key}.flac"), sr=16000)
#         X_pad = whisper.pad_or_trim(X)
#         # print(X_pad[0:80000].shape)
#         # x_inp = Tensor(X_pad)
#         # X_pad = X_pad[0:80000]
#         # print(X_pad.shape)
#         mel = whisper.log_mel_spectrogram(X_pad, n_mels=128)
#         # mel = whisper.log_mel_spectrogram(X_pad)
#         return mel, key


class Dataset_HAD_devtest_w2(Dataset):
    def __init__(self, list_IDs, base_dir):
        """self.list_IDs	: list of strings (each string: utt key),
           self.labels      : dictionary (key: utt key, value: label integer)"""
        self.list_IDs = list_IDs
        self.base_dir = base_dir
        self.cut = 80000

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        X, _ = librosa.load(str(self.base_dir / f"{key}.flac"), sr=16000)
        X_pad = whisper.pad_or_trim(X)
        X_pad = pad_random(X, self.cut)
        x_inp = Tensor(X_pad)
        # mel = whisper.log_mel_spectrogram(X_pad)
        return x_inp, key


class Dataset_ASVspoof2019_devNeval(Dataset):
    def __init__(self, list_IDs, base_dir):
        """self.list_IDs	: list of strings (each string: utt key),
        """
        self.list_IDs = list_IDs
        self.base_dir = base_dir
        self.cut = 64600  # take ~4 sec audio (64600 samples)

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        # X, _ = sf.read(str(self.base_dir / f"flac/{key}.flac"))
        X, _ = librosa.load(str(self.base_dir / f"flac/{key}.flac"), sr=16000)
        X_pad = pad(X, self.cut)
        x_inp = Tensor(X_pad)
        return x_inp, key
    

class Dataset_ASVspoof2019_devNeval_5s(Dataset):
    def __init__(self, list_IDs, base_dir):
        """self.list_IDs	: list of strings (each string: utt key),
        """
        self.list_IDs = list_IDs
        self.base_dir = base_dir
        self.cut = 80000

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        # X, _ = sf.read(str(self.base_dir / f"flac/{key}.flac"))
        X, _ = librosa.load(str(self.base_dir / f"flac/{key}.flac"), sr=16000)
        X_pad = pad(X, self.cut)
        x_inp = Tensor(X_pad)
        return x_inp, key
    
class Dataset_ASVspoof2019_eval(Dataset):
    def __init__(self, list_IDs, base_dir):
        """self.list_IDs	: list of strings (each string: utt key),
        """
        self.list_IDs = list_IDs
        self.base_dir = base_dir
        self.cut = 64600  # take ~4 sec audio (64600 samples)

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        # X, _ = sf.read(str(self.base_dir / f"flac/{key}.flac"))
        X, _ = librosa.load(str(self.base_dir + f"flac/{key}.flac"), sr=16000)
        X_pad = pad(X, self.cut)
        x_inp = Tensor(X_pad)
        return x_inp, key

class Dataset_ASVspoof2021_DF(Dataset):
    def __init__(self, list_IDs, base_dir):
        """self.list_IDs	: list of strings (each string: utt key),
        """
        self.list_IDs = list_IDs
        self.base_dir = base_dir
        self.cut = 64600  # take ~4 sec audio (64600 samples)

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        # X, _ = sf.read(str(self.base_dir / f"flac/{key}.flac"))
        X, sr = librosa.load(str(self.base_dir / f"flac/{key}.flac"), sr=16000)
        # print(sr)
        X_pad = pad(X, self.cut)
        x_inp = Tensor(X_pad)
        return x_inp, key

def FoR_protocol_parser(path):
    file_list = []
    label_list = []

    protocol_f = open(path, 'r')
    lines = protocol_f.readlines()
    for line in lines:
        line = line.strip().split(' ')
        file_list.append(line[1])
        label_list.append(0 if line[4]=='spoof' else 1)

    return file_list, label_list

class Dataset_FoR(Dataset):
    def __init__(self, base_dir, protocol_path, is_train=False):
        """self.list_IDs	: list of strings (each string: utt key),
           self.labels      : dictionary (key: utt key, value: label integer)"""
        self.base_dir = base_dir
        self.is_train = is_train
        self.protocol_path = protocol_path
        self.cut = 64600  # take ~4 sec audio (64600 samples)
        self.files, self.labels = FoR_protocol_parser(self.protocol_path)
        
    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        key = self.files[index]
        X, _ = sf.read(os.path.join(self.base_dir, f"{key}.flac"))
        X_pad = pad(X, self.cut)
        x_inp = Tensor(X_pad)
        y = self.labels[index]
        if self.is_train:
            return x_inp, y
        else:
            return x_inp, key

def ITW_protocol_parser(path):
    file_list = []
    label_list = []

    protocol_f = open(path, 'r')
    lines = protocol_f.readlines()
    lines = lines[1:-1]
    for line in lines:
        line = line.strip().split(',')
        file_list.append(line[0])
        label_list.append(0 if line[2]=='spoof' else 1)

    return file_list, label_list

class Dataset_ITW(Dataset):
    def __init__(self, base_dir, is_train=False):
        """self.list_IDs	: list of strings (each string: utt key),
           self.labels      : dictionary (key: utt key, value: label integer)"""
        self.base_dir = base_dir
        self.is_train = is_train
        self.cut = 64600  # take ~4 sec audio (64600 samples)
        self.protocol_path = os.path.join(base_dir, 'meta.csv')
        self.files, self.labels = ITW_protocol_parser(self.protocol_path)
        
    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        key = self.files[index]
        X, _ = sf.read(os.path.join(self.base_dir, 'data', f"{key}"))
        X_pad = pad(X, self.cut)
        x_inp = Tensor(X_pad)
        y = self.labels[index]
        if self.is_train:
            return x_inp, y
        else:
            return x_inp, key, y