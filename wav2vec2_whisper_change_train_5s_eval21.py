import torch
import torch.nn as nn
import torch
import torch.nn as nn
import torch.utils.data
from pathlib import Path
import argparse
from torch.utils.data import DataLoader
from data_utils import (Dataset_ASVspoof2019_train_5s,Dataset_ASVspoof2019_devNeval_5s, genSpoof_list_train21DF)
from utils import seed_worker
from typing import Dict, List, Union
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import whisper
from s3prl.nn import S3PRLUpstream
import sys
from evaluation import compute_eer
from utils import seed_worker
import os
import json
import time
from importlib import import_module
import numpy as np


def caculate_eer_21(cm_scores_file, output_file, printout=False):
    # Load CM scores
    cm_data = np.genfromtxt(cm_scores_file, dtype=str)
    # cm_utt_id = cm_data[:, 0]
    cm_keys = cm_data[:, 1]
    cm_scores = cm_data[:, 2].astype(float)

    bona_cm = cm_scores[cm_keys == 'bonafide']
    spoof_cm = cm_scores[cm_keys == 'spoof']
    eer_cm = compute_eer(bona_cm, spoof_cm)[0]
    threshold = compute_eer(bona_cm, spoof_cm)[1]
    if printout:
        with open(output_file, "w") as f_res:
            f_res.write('\nCM SYSTEM\n')
            f_res.write('\tEER\t\t= {:8.9f} % '
                        '\tthreshold\t\t= {:8.9f} % '
                        '(Equal error rate for countermeasure)\n'.format(
                            eer_cm * 100, threshold))
    return eer_cm* 100, threshold


def main(args: argparse.Namespace) -> None:
    start_time = time.time()

    with open(args.config, "r") as f_json:
        config = json.loads(f_json.read())
    eval_all_best = True
    lr= config["lr"]
    num_epochs = config["num_epochs"]
    batch_size = config["batch_size"]
    model_name = config["model"]
    sample_length = args.time
    track = config["track"]

    output_dir = Path(args.output_dir)
    model_tag = "{}_{}_ep{}_bs{}_{}_eval21{}".format(
         model_name, lr, num_epochs, batch_size, sample_length, track)
    model_tag = output_dir / model_tag
    model_save_path = model_tag / "weights"
    eval_score_path = model_tag / "{}_scores.txt".format(args.comment)
    metric_path = model_tag / "metrics"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_tag, exist_ok=True)
    os.makedirs(metric_path, exist_ok=True)
    os.makedirs(model_save_path, exist_ok=True) 

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device: {}".format(device))
    if device == "cpu":
        raise ValueError("GPU not detected!")

    database_path = Path('/home/yzy/data/dataset/ASVspoof2021/ASVspoof2021_{}_eval_silence'.format(track))
    eval_trial_path = (database_path / "trial_metadata.txt")   
    eval_loader = get_loader(parser.parse_args(), database_path, args.seed, batch_size, track)
    module = import_module("model.{}".format(config["model"]))
    Model = getattr(module, "Model")
    model = Model(device).to(device)
    # print(model)

    if args.eval:
        model.load_state_dict(
            torch.load(config["model_path"], map_location=device))
        produce_evaluation_file(eval_loader, model, device, eval_score_path, eval_trial_path)
        eval_eer, threshold = caculate_eer_21(
            cm_scores_file = eval_score_path,
            output_file = output_dir/"loaded_model_t-DCF_EER.txt")
        print('eval_eer:',eval_eer,'threshold:', threshold)
        sys.exit(0)


def get_loader(
        args: argparse.Namespace,
        database_path: str,
        seed: int,
        batch_size,
        track: str) -> List[torch.utils.data.DataLoader]:
    """Make PyTorch DataLoaders for train / developement / evaluation"""

    # batch_size=64

    eval_database_path = database_path   

    eval_trial_path = (database_path / "trial_metadata.txt")  

    _, file_eval = genSpoof_list_train21DF(dir_meta=eval_trial_path, track=track)

    # eval_set = Dataset_HAD_devtest_whisper_4s(list_IDs=file_eval,
    #                                          base_dir=eval_database_path)

    eval_set = Dataset_ASVspoof2019_devNeval_5s(list_IDs=file_eval,
                                             base_dir=eval_database_path)


    eval_loader = DataLoader(eval_set,
                             batch_size=batch_size,
                             shuffle=False,
                             drop_last=False,
                             pin_memory=True)

    return eval_loader



def produce_evaluation_file(
    data_loader: DataLoader,
    model,
    device: torch.device,
    save_path: str,
    trial_path: str) -> None:
    """Perform evaluation and save the score to a file"""
    model.eval()
    with open(trial_path, "r") as f_trl:
        trial_lines = f_trl.readlines()
    fname_list = []
    score_list = []
    for batch_x, utt_id in data_loader:
        batch_size = batch_x.size(0)
        batch_x = batch_x.to(device)
        with torch.no_grad():
            batch_out = model(batch_x, torch.LongTensor([16000*5]*batch_size))
            batch_score = (batch_out[:, 1]).data.cpu().numpy().ravel()
        # add outputs
        fname_list.extend(utt_id)
        score_list.extend(batch_score.tolist())
    print("trial len:{} fname len:{} score len:{}".format(len(trial_lines),len(fname_list),len(score_list)), flush=True)
    assert len(trial_lines) == len(fname_list) == len(score_list)
    with open(save_path, "w") as fh:
        for fn, sco, trl in zip(fname_list, score_list, trial_lines):
            trl_list = trl.strip().split(' ')
            utt_id = trl_list[1]
            src = trl_list[4]
            key = trl_list[5]
            assert fn == utt_id
            fh.write("{} {} {}\n".format(fn, key, sco))
    print("Scores saved to {}".format(save_path), flush=True)

def train_epoch(
    trn_loader: DataLoader,
    model,
    optim: Union[torch.optim.SGD, torch.optim.Adam],
    device: torch.device):
    """Train the model for one epoch"""
    running_loss = 0
    num_total = 0.0
    model.train()

    criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor([0.1, 0.9]).to(device))
    
    for batch_x, batch_y in trn_loader:
        # start_time = time.time()
        batch_x, batch_y = batch_x.to(device), batch_y.view(-1).long().to(device)
        batch_size = batch_x.size(0)
        num_total += batch_size
        
        batch_out = model(batch_x, torch.LongTensor([16000*5]*batch_size))
        batch_loss = criterion(batch_out, batch_y)
        
        running_loss += batch_loss.item() * batch_size
        optim.zero_grad()
        batch_loss.backward()
        optim.step()
        # print("time cost:{:.2f}s".format(time.time()-start_time))
    running_loss /= num_total
    return running_loss





if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ASVspoof detection system")
    parser.add_argument("--seed",
                        type=int,
                        default=1234,
                        help="random seed (default: 1234)")
    parser.add_argument("--config",
                        dest="config",
                        type=str,
                        help="configuration file",
                        required=True)
    parser.add_argument("--comment",
                        type=str,
                        default=None,
                        help="comment to describe the saved model,such as train_19")
    parser.add_argument(
        "--output_dir",
        dest="output_dir",
        type=str,
        help="output directory for results",
        default="./exp_result_test",
    )
    parser.add_argument("--time",
                        type=str,
                        default='5s',
                        help="comment to describe the length of audio samples")
    parser.add_argument(
        "--eval",
        action="store_true",
        help="when this flag is given, evaluates given model with our dataset and exit")
    # parser.add_argument(
    #     "--basic19_eval",
    #     action="store_true",
    #     help="when this flag is given, evaluates given model with LA19 dataset and exit")
    # parser.add_argument(
    #     "--fine_tuning",
    #     action="store_true",
    #     help="when this flag is given, fine tuning given model")

    main(parser.parse_args())