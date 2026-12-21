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
    track = "DF"

    output_dir = Path(args.output_dir)
    model_tag = "{}_{}_ep{}_bs{}_{}".format(
         model_name, lr, num_epochs, batch_size, sample_length)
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

    database_path = Path('/home/yzy/data/dataset/ASVspoof2021/ASVspoof2021_DF_eval_silence')
    dev_trial_path = (database_path / "protocols/ASVspoof2021_DF_dev.txt")  
    eval_trial_path = (database_path / "protocols/ASVspoof2021_DF_eval.txt")   
    trn_loader, dev_loader, eval_loader = get_loader(parser.parse_args(), database_path, args.seed, batch_size, track)
    module = import_module("model.{}".format(config["model"]))
    Model = getattr(module, "Model")
    model = Model(device).to(device)
    # print(model)

    # cmc donwstream parameters
    downstream_params = sum(
    p.numel() for p in model.downstream.parameters()
    )
    print(f"Downstream params: {downstream_params}")
    print(f"Downstream params: {downstream_params/1e6:.2f} M")  # 可选：换成 M 方便论文写

    # # lcnn downstream parameters
    # downstream_params = (
    #     sum(p.numel() for p in model.proj.parameters()) +
    #     sum(p.numel() for p in model.proj_whisper.parameters()) +
    #     sum(p.numel() for p in model.lcnn.parameters()) +
    #     model.fusion_weights.numel()
    # )

    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters:", total_params)
    print(f"Total parameters: {total_params / 1e6:.2f} M")
    # sys.exit(0)
    
    if args.eval:
        model.load_state_dict(
            torch.load(config["model_path"], map_location=device))
        produce_evaluation_file(eval_loader, model, device, eval_score_path, eval_trial_path)
        eval_eer, threshold = caculate_eer_21(
            cm_scores_file = eval_score_path,
            output_file = output_dir/"loaded_model_t-DCF_EER.txt")
        print('eval_eer:',eval_eer,'threshold:', threshold)
        sys.exit(0)

    # lr= 0.000005
    optimizer = torch.optim.Adam(model.parameters(), 
                                 lr= lr,
                                 weight_decay=0.0001)
    
    best_dev_eer = 1.
    best_eval_eer = 100.
    best_dev_tdcf = 0.05
    best_eval_tdcf = 1.

    # num_epochs = 50

    # num_epochs = 30
    # batch_size = 64
    best_model = None
    final_model = None
    for epoch in range(num_epochs):
        print(f"Epoch {epoch:03d} start...",flush=True)
        
        # 训练
        loss = train_epoch(trn_loader, model, optimizer, device)
        
        # 评估
        produce_evaluation_file(dev_loader, model, device, metric_path/"dev_score.txt", dev_trial_path)
        
        dev_eer, threshold = caculate_eer_21(
            cm_scores_file=metric_path/"dev_score.txt",
            output_file=metric_path/"dev_t-DCF_EER_{}epo.txt".format(epoch)
        )
        torch.save(model.state_dict(), model_save_path / "epoch_{}_{:03.3f}.pth".format(epoch, dev_eer))
        print("DONE.\nLoss:{:.5f}, dev_eer: {:.3f}, dev_threshold:{:.5f}".format(
            loss, dev_eer, threshold),flush=True)
        
        if epoch == num_epochs-1:
            torch.save(model.state_dict(), model_save_path / "epoch_{}_{:03.3f}.pth".format(epoch, dev_eer))
            final_model = model_save_path / "final_epoch_{}_{:03.3f}.pth".format(epoch, dev_eer)
            print('final model saved.')

        # 保存最佳模型

        if dev_eer < best_dev_eer:
            best_dev_eer = dev_eer
            torch.save(model.state_dict(), model_save_path / "best_epoch_{}_{:03.3f}.pth".format(epoch, dev_eer))
            best_model = model_save_path / "best_epoch_{}_{:03.3f}.pth".format(epoch, dev_eer)
            print(best_model)            
            print('best model saved.',flush=True)
        

    print("Best model's evaluation:",flush=True)
    if best_model and best_model.exists():
        print("Model loaded : {}".format(best_model),flush=True)
        model.load_state_dict(
                torch.load(best_model, map_location=device))
        print("Start evaluation...",flush=True)
        produce_evaluation_file(eval_loader, model, device,
                                    model_tag / "best_model_scores.txt", eval_trial_path)
        best_eval_eer, best_eval_threshold = caculate_eer_21(
                cm_scores_file = model_tag / "best_model_scores.txt",
                output_file = model_tag / "best_model_threshold_EER.txt")

        print("Exp FIN. EER: {:.3f}, threshold: {:.5f}".format(
            best_eval_eer, best_eval_threshold),flush=True)
    else:
        print("Best model doesn't exist.",flush=True)


    print("Final model's evaluation:",flush=True)
    if final_model and final_model.exists():
        print("Model loaded : {}".format(final_model))
        model.load_state_dict(
                torch.load(final_model, map_location=device))
        print("Model loaded : {}".format(final_model),flush=True)
        print("Start evaluation...",flush=True)
        produce_evaluation_file(eval_loader, model, device,
                                    eval_score_path, eval_trial_path)
        final_eval_eer, final_eval_threshold = caculate_eer_21(
                cm_scores_file = eval_score_path,
                output_file = model_tag / "final_model_threshold_EER.txt")

        print("Exp FIN. EER: {:.3f}, threshold: {:.5f}".format(
            final_eval_eer, final_eval_threshold),flush=True)
    else:
        print("Final model doesn't exist.",flush=True)

    end_time = time.time()
    total_time = end_time - start_time
    print(f"Total execution time: {total_time:.2f} seconds") 

def get_loader(
        args: argparse.Namespace,
        database_path: str,
        seed: int,
        batch_size,
        track: str) -> List[torch.utils.data.DataLoader]:
    """Make PyTorch DataLoaders for train / developement / evaluation"""

    # batch_size=64

    trn_database_path = database_path 
    dev_database_path = database_path 
    eval_database_path = database_path 

    trn_list_path = (database_path / "protocols/ASVspoof2021_DF_train.txt")
    dev_trial_path = (database_path / "protocols/ASVspoof2021_DF_dev.txt")
    eval_trial_path = (database_path / "protocols/ASVspoof2021_DF_eval.txt")       

    d_label_trn, file_train = genSpoof_list_train21DF(dir_meta=trn_list_path, track=track)
    print("no. training files:", len(file_train))

    
    train_set = Dataset_ASVspoof2019_train_5s(list_IDs=file_train,
                                           labels=d_label_trn,
                                           base_dir=trn_database_path)
    gen = torch.Generator()
    gen.manual_seed(seed)

    trn_loader = DataLoader(train_set,
                        batch_size=batch_size,
                        shuffle=True,
                        drop_last=True,
                        pin_memory=True,
                        worker_init_fn=seed_worker,
                        generator=gen)

    _, file_dev = genSpoof_list_train21DF(dir_meta=dev_trial_path, track=track)
    print("no. validation files:", len(file_dev))

    # dev_set = Dataset_HAD_devtest_whisper_4s(list_IDs=file_dev,
    #                                         base_dir=dev_database_path)
    

    dev_set = Dataset_ASVspoof2019_devNeval_5s(list_IDs=file_dev,
                                            base_dir=dev_database_path)


    dev_loader = DataLoader(dev_set,
                            batch_size=batch_size,
                            shuffle=False,
                            drop_last=False,
                            pin_memory=True)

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

    return trn_loader, dev_loader, eval_loader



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