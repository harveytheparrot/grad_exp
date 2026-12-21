
import argparse
import json
import os
import sys
import warnings
from importlib import import_module
from pathlib import Path
from shutil import copy
from typing import Dict, List, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchcontrib.optim import SWA

from data_utils import (Dataset_HAD, Dataset_HAD_devtest,
                        genSpoof_list_HAD_devtest, genSpoof_list_HAD)
from evaluation import calculate_eer_for, calculate_eer_for_HAD,calculate_tDCF_EER
from utils import seed_worker, set_seed, str_to_bool

warnings.filterwarnings("ignore", category=FutureWarning)


def main(args: argparse.Namespace) -> None:
    """
    Main function.
    Trains, validates, and evaluates the ASVspoof detection model.
    """
    # load experiment configurations
    with open(args.config, "r") as f_json:
        config = json.loads(f_json.read())
    model_config = config["model_config"]
    optim_config = config["optim_config"]
    optim_config["epochs"] = config["num_epochs"]
    track = config["track"]
    print('track:',track)
    # assert track in ["LA", "PA", "DF"], "Invalid track given"
    if "eval_all_best" not in config:
        config["eval_all_best"] = "True"

    # make experiment reproducible
    set_seed(args.seed, config)

    # define database related paths
    output_dir = Path(args.output_dir)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    database_path = Path(config["database_path"])
    if args.fine_tuning or args.eval:
        dev_trial_path = (database_path / "labels/HAD_dev_label.txt")
        # eval_trial_path = (database_path / "labels/HAD_test_label.txt")
        eval_trial_path = Path('/home/yzy/data/dataset/HAD_processed/HAD_test_short4_protocol/HAD_test_label.txt')

    # else:
    #     dev_trial_path = (database_path / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt")
    #     eval_trial_path = (database_path / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt")

    # define model related paths
    # model_tag = "{}_{}_ep{}_bs{}_{}".format(
    #     track,
    #     os.path.splitext(os.path.basename(args.config))[0],
    #     config["num_epochs"], config["batch_size"],  args.sr_model)

    model_tag = "{}_{}".format(
        track,args.sr_model)    
    if args.comment:
        model_tag = model_tag + "_{}".format(args.comment)
    model_tag = output_dir / model_tag
    model_save_path = model_tag / "weights"
    eval_score_path = model_tag / "{}_scores.txt".format(args.comment)
    writer = SummaryWriter(model_tag)
    os.makedirs(model_save_path, exist_ok=True)
    copy(args.config, model_tag / "config.conf")

    # set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device: {}".format(device))
    if device == "cpu":
        raise ValueError("GPU not detected!")

    # define model architecture
    sr_model = args.sr_model
    model = get_model(model_config, sr_model, device)

    # define dataloaders
    trn_loader, dev_loader, eval_loader = get_loader(
        parser.parse_args(),database_path, args.seed, config)

    # evaluates pretrained model and exit script
    if args.eval or args.basic19_eval:
        # if os.path.exists(eval_score_path):
        #     print("Calculating on existing score file...\n")
        #     pass_count=0

        #     tmps=[] 
        #     tmp=0
        #     with open(eval_score_path, "r") as f:
        #         l_meta = f.readlines()
        #         # print(l_meta)
        #         # print(len(l_meta))
        #     for line in l_meta:
        #         _, _, _, sco = line.strip().split(" ") 
        #         # print(type(score))
        #         if float(sco)>0:
        #             tmp=1
        #         else:
        #             tmp=0
        #         tmps.append(tmp)

                    
        #     data_sum=len(tmps)
        #     print(data_sum)
        #     pass_count=data_sum-sum(tmps)
        #     pass_rate = pass_count/data_sum
        #     print('pass rate:',pass_rate)
        #     sys.exit(0)

        # else:
        model.load_state_dict(
            torch.load(config["model_path"], map_location=device))
        print("Model loaded : {}".format(config["model_path"]))
        print("Start evaluation...")
        produce_evaluation_file(eval_loader, model, device,
                                eval_score_path, eval_trial_path)
        print("DONE.")
        # eval_eer = calculate_eer_for_HAD(cm_scores_file=eval_score_path,
        #                                      output_file=model_tag / "t-DCF_EER.txt")
        # print('eval_eer:',eval_eer)
        sys.exit(0)

    # get optimizer and scheduler
    optim_config["steps_per_epoch"] = len(trn_loader)
    optimizer = torch.optim.Adam(model.parameters(), 
                                 lr=optim_config["lr"],
                                 weight_decay=optim_config["weight_decay"])

    best_dev_eer = 1.
    best_eval_eer = 100.
    best_dev_tdcf = 0.05
    best_eval_tdcf = 1.
    n_swa_update = 0  # number of snapshots of model to use in SWA
    f_log = open(model_tag / "metric_log.txt", "a")
    f_log.write("=" * 5 + "\n")

    # make directory for metric logging
    metric_path = model_tag / "metrics"
    os.makedirs(metric_path, exist_ok=True)

    # Fine-Tuning
    if args.fine_tuning:
        model.load_state_dict(
                torch.load(config["model_path"], map_location=device))
    for epoch in range(config["num_epochs"]):
        print("Start training epoch{:03d}".format(epoch))
        running_loss = train_epoch(trn_loader, model, optimizer, device, config)
        produce_evaluation_file(dev_loader, model, device,
                                metric_path/"dev_score.txt", dev_trial_path)
        dev_eer = calculate_eer_for(
            cm_scores_file=metric_path/"dev_score.txt",
            output_file=metric_path/"dev_EER_{}epo.txt".format(epoch),
            printout=False)
        print("DONE.\nLoss:{:.5f}, dev_eer: {:.3f}".format(
            running_loss, dev_eer))
        writer.add_scalar("loss", running_loss, epoch)
        writer.add_scalar("dev_eer", dev_eer, epoch)

        if best_dev_eer >= dev_eer:
            print("best model find at epoch", epoch)
            best_dev_eer = dev_eer
            torch.save(model.state_dict(),
                       model_save_path / "epoch_{}_{:03.3f}.pth".format(epoch, dev_eer))

            # do evaluation whenever best model is renewed
            if str_to_bool(config["eval_all_best"]):
                produce_evaluation_file(eval_loader, model, device,
                                        eval_score_path, eval_trial_path)
                eval_eer = calculate_eer_for(
                    cm_scores_file=eval_score_path,
                    output_file=metric_path /
                    "EER_{:03d}epo.txt".format(epoch))

                log_text = "epoch{:03d}, ".format(epoch)
                if eval_eer < best_eval_eer:
                    log_text += "best eer, {:.4f}%".format(eval_eer)
                    best_eval_eer = eval_eer
                    torch.save(model.state_dict(),
                               model_save_path / "best.pth")
                if len(log_text) > 0:
                    print(log_text)
                    f_log.write(log_text + "\n")

            print("Saving epoch {} for swa".format(epoch))
            n_swa_update += 1
        writer.add_scalar("best_dev_eer", best_dev_eer, epoch)
        writer.add_scalar("best_dev_tdcf", best_dev_tdcf, epoch)

    print("Start final evaluation")
    epoch += 1
    produce_evaluation_file(eval_loader, model, device, eval_score_path,
                            eval_trial_path)
    eval_eer = calculate_eer_for(cm_scores_file=eval_score_path,
                                             output_file=model_tag / "t-DCF_EER.txt")
    f_log = open(model_tag / "metric_log.txt", "a")
    f_log.write("=" * 5 + "\n")
    f_log.write("EER: {:.3f}".format(eval_eer))
    f_log.close()

    torch.save(model.state_dict(),
               model_save_path / "swa.pth")

    if eval_eer <= best_eval_eer:
        best_eval_eer = eval_eer
        torch.save(model.state_dict(),
                   model_save_path / "best.pth")

    print("Exp FIN. EER: {:.3f}".format(
        best_eval_eer))


def get_model(model_config: Dict, sr_model: str, device: torch.device):
    """Define DNN model architecture"""
    module = import_module("models.{}".format(model_config["architecture"]))
    _model = getattr(module, "Model")
    model = _model(model_config, sr_model, device).to(device)
    nb_params = sum([param.view(-1).size()[0] for param in model.parameters()])
    print("no. model params:{}".format(nb_params))

    return model
 

def get_loader(
        args: argparse.Namespace,
        database_path: str,
        seed: int,
        config: dict) -> List[torch.utils.data.DataLoader]:
    """Make PyTorch DataLoaders for train / developement / evaluation"""
    if args.fine_tuning or args.eval:
        trn_database_path = database_path / "train/"
        dev_database_path = database_path / "dev/"
        # eval_database_path = database_path / "test/"
        eval_database_path = Path('/home/yzy/data/dataset/HAD_processed/HAD_test_short4/')

        trn_list_path = (database_path / "labels/HAD_train_label.txt")
        dev_trial_path = (database_path / "labels/HAD_dev_label.txt")
        # eval_trial_path = (database_path / "labels/HAD_test_label.txt")
        eval_trial_path =Path('/home/yzy/data/dataset/HAD_processed/HAD_test_short4_protocol/HAD_test_label.txt')
    # else:
    #     trn_database_path = database_path / "ASVspoof2019_LA_train/"
    #     dev_database_path = database_path / "ASVspoof2019_LA_dev/"
    #     eval_database_path = database_path / "ASVspoof2019_LA_eval/"

    #     trn_list_path = (database_path / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt")
    #     dev_trial_path = (database_path / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt")
    #     eval_trial_path = (database_path / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt")       

    d_label_trn, file_train = genSpoof_list_HAD(dir_meta=trn_list_path)
    print("no. training files:", len(file_train))

    train_set = Dataset_HAD(list_IDs=file_train,
                                           labels=d_label_trn,
                                           base_dir=trn_database_path)
    gen = torch.Generator()
    gen.manual_seed(seed)
    trn_loader = DataLoader(train_set,
                            batch_size=config["batch_size"],
                            shuffle=True,
                            drop_last=True,
                            pin_memory=True,
                            worker_init_fn=seed_worker,
                            generator=gen)

    file_dev = genSpoof_list_HAD_devtest(dir_meta=dev_trial_path)
    print("no. validation files:", len(file_dev))

    dev_set = Dataset_HAD_devtest(list_IDs=file_dev,
                                            base_dir=dev_database_path)
    dev_loader = DataLoader(dev_set,
                            batch_size=config["batch_size"],
                            shuffle=False,
                            drop_last=False,
                            pin_memory=True)

    file_eval = genSpoof_list_HAD_devtest(dir_meta=eval_trial_path)
    eval_set = Dataset_HAD_devtest(list_IDs=file_eval,
                                             base_dir=eval_database_path)
    eval_loader = DataLoader(eval_set,
                             batch_size=config["batch_size"],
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
            batch_out = model(batch_x, torch.LongTensor([16000*4]*batch_size))
            batch_score = (batch_out[:, 1]).data.cpu().numpy().ravel()
        # add outputs
        fname_list.extend(utt_id)
        score_list.extend(batch_score.tolist())

    assert len(trial_lines) == len(fname_list) == len(score_list)
    
    pass_count=0
    tmps=[] 
    tmp=0

    with open(save_path, "w") as fh:
        for fn, sco, trl in zip(fname_list, score_list, trial_lines):
            utt_id, details, key = trl.strip().split(' ')
            assert fn == utt_id
            fh.write("{} {} {} {}\n".format(utt_id, details, key, sco)) 

            if sco>0:
                tmp=1
            else:
                tmp=0
            tmps.append(tmp)

                    
        data_sum=len(tmps)
        print(data_sum)
        pass_count=data_sum-sum(tmps)
        pass_rate = pass_count/data_sum
        print('pass rate:',pass_rate)
    print("Scores saved to {}".format(save_path))


def train_epoch(
    trn_loader: DataLoader,
    model,
    optim: Union[torch.optim.SGD, torch.optim.Adam],
    device: torch.device,
    config: argparse.Namespace):
    """Train the model for one epoch"""
    running_loss = 0
    num_total = 0.0
    ii = 0
    model.train()

    # set objective (Loss) functions
    weight = torch.FloatTensor([0.1, 0.9]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    for batch_x, batch_y in trn_loader:
        batch_size = batch_x.size(0)
        num_total += batch_size
        ii += 1
        batch_x = batch_x.to(device)
        batch_y = batch_y.view(-1).type(torch.int64).to(device)
        batch_out = model(batch_x, torch.LongTensor([16000*4]*batch_size))
        batch_loss = criterion(batch_out, batch_y)
        running_loss += batch_loss.item() * batch_size
        optim.zero_grad()
        batch_loss.backward()
        optim.step()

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
    parser.add_argument("--sr_model",
                        type=str,
                        help="upstream model",
                        required=True)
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
#CUDA_VISIBLE_DEVICES=0 python3 main.py --config ./config/HAD_eval_model.conf --sr_model xls_r_300m --comment eval_HAD --eval > /home/yzy/data/streaming_wave/test_result/HAD_test.txt