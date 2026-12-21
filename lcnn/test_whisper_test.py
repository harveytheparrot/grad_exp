import torch
import torch.nn as nn
import torch
import torch.nn as nn
import torch.utils.data
from pathlib import Path
import argparse
from torch.utils.data import DataLoader
from data_utils import (Dataset_HAD, Dataset_HAD_devtest,
                        genSpoof_list_HAD_devtest, genSpoof_list_HAD)
from utils import seed_worker
from typing import Dict, List, Union
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

def main(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "openai/whisper-large-v3-turbo"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True)
    model.to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    print(model)




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ASVspoof detection system")
    parser.add_argument("--seed",
                        type=int,
                        default=1234,
                        help="random seed (default: 1234)")
    # parser.add_argument("--config",
    #                     dest="config",
    #                     type=str,
    #                     help="configuration file",
    #                     required=True)
    # parser.add_argument("--sr_model",
    #                     type=str,
    #                     help="upstream model",
    #                     required=True)
    parser.add_argument("--comment",
                        type=str,
                        default=None,
                        help="comment to describe the saved model")
    parser.add_argument(
        "--output_dir",
        dest="output_dir",
        type=str,
        help="output directory for results",
        default="./exp_result",
    )
    # parser.add_argument('--eval_score_name', type=str, help="eval score file name, end with .txt", default=None)
    
    parser.add_argument(
        "--eval",
        action="store_true",
        help="when this flag is given, evaluates given model with our dataset and exit")
    parser.add_argument(
        "--basic19_eval",
        action="store_true",
        help="when this flag is given, evaluates given model with LA19 dataset and exit")
    parser.add_argument(
        "--fine_tuning",
        action="store_true",
        help="when this flag is given, fine tuning given model")
    
    
    main(parser.parse_args())