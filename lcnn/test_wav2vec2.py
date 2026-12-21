import torch
import torch.nn as nn
# from s3prl import S3PRLUpstream
from s3prl.nn import S3PRLUpstream
import torch
import torch.nn as nn
import torch.utils.data
from pathlib import Path
import argparse
from torch.utils.data import DataLoader
from data_utils import (Dataset_ASVspoof2019_train_5s,Dataset_ASVspoof2019_devNeval_5s, genSpoof_list,
                        genSpoof_list_HAD_devtest, genSpoof_list_HAD)

from utils import seed_worker
from evaluation import calculate_tDCF_EER
from typing import Dict, List, Union
import os
import time


def main(args: argparse.Namespace) -> None:


    eval_all_best = True
    output_dir = Path(args.output_dir)
    model_save_path = output_dir / "weights"
    eval_score_path = output_dir / "{}_scores.txt".format(args.comment)
    metric_path = output_dir / "metrics"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(metric_path, exist_ok=True)
    os.makedirs(model_save_path, exist_ok=True) 

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device: {}".format(device))
    if device == "cpu":
        raise ValueError("GPU not detected!")

    database_path = Path('/home/yzy/data/dataset/LA_silence')
    dev_trial_path = (database_path / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt")
    eval_trial_path = (database_path / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt") 
    asv_score_path = "ASVspoof2019_LA_asv_scores/ASVspoof2019.LA.asv.eval.gi.trl.scores.txt"  
    trn_loader, dev_loader, eval_loader = get_loader(parser.parse_args(), database_path, args.seed)
    model = S3PRLUpstream(name="xls_r_300m")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    # total_params = sum(p.numel() for p in model.parameters())
    # print("Total parameters:", total_params)


    optimizer = torch.optim.Adam(model.parameters(), 
                                 lr= 0.000001,
                                 weight_decay=0.0001)
    
    best_dev_eer = 1.
    best_eval_eer = 100.
    best_dev_tdcf = 0.05
    best_eval_tdcf = 1.

    num_epochs = 50
    best_model = ''
    for epoch in range(num_epochs):
        print(f"Epoch {epoch:03d} start...")
        
        # 训练
        loss = train_epoch(trn_loader, model, optimizer, device)
        
        # 评估
        produce_evaluation_file(dev_loader, model, device, metric_path/"dev_score.txt", dev_trial_path)
        dev_eer, dev_tdcf = calculate_tDCF_EER(
            cm_scores_file=metric_path/"dev_score.txt",
            asv_score_file=database_path / asv_score_path,
            output_file=metric_path/"dev_t-DCF_EER_{}epo.txt".format(epoch)
        )
        print("DONE.\nLoss:{:.5f}, dev_eer: {:.3f}, dev_tdcf:{:.5f}".format(
            loss, dev_eer, dev_tdcf))

        # 保存最佳模型
        best_dev_tdcf = min(dev_tdcf, best_dev_tdcf)
        if dev_eer < best_dev_eer:
            best_dev_eer = dev_eer
            torch.save(model.state_dict(), model_save_path / "epoch_{}_{:03.3f}.pth".format(epoch, dev_eer))
            best_model = model_save_path / "epoch_{}_{:03.3f}.pth".format(epoch, dev_eer)
            print(best_model)
        
    print("Best model's evaluation:")
    model.load_state_dict(
            torch.load(best_model, map_location=device))
    print("Model loaded : {}".format(best_model))
    print("Start evaluation...")
    produce_evaluation_file(eval_loader, model, device,
                                eval_score_path, eval_trial_path)
    best_eval_eer, best_eval_tdcf = calculate_tDCF_EER(
            cm_scores_file = eval_score_path,
            asv_score_file = database_path / asv_score_path,
            output_file = output_dir/"best_model_t-DCF_EER.txt")

    print("Exp FIN. EER: {:.3f}, min t-DCF: {:.5f}".format(
        best_eval_eer, best_eval_tdcf))

def get_loader(
        args: argparse.Namespace,
        database_path: str,
        seed: int) -> List[torch.utils.data.DataLoader]:
    """Make PyTorch DataLoaders for train / developement / evaluation"""
    trn_database_path = database_path / "ASVspoof2019_LA_train/"
    dev_database_path = database_path / "ASVspoof2019_LA_dev/"
    eval_database_path = database_path / "ASVspoof2019_LA_eval/"

    trn_list_path = (database_path / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt")
    dev_trial_path = (database_path / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt")
    eval_trial_path = (database_path / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt")       

    d_label_trn, file_train = genSpoof_list(dir_meta=trn_list_path,
                                            is_train=True,
                                            is_eval=False)
    print("no. training files:", len(file_train))

    
    train_set = Dataset_ASVspoof2019_train_5s(list_IDs=file_train,
                                           labels=d_label_trn,
                                           base_dir=trn_database_path)
    gen = torch.Generator()
    gen.manual_seed(seed)

    trn_loader = DataLoader(train_set,
                        batch_size=16,
                        shuffle=True,
                        drop_last=True,
                        pin_memory=True,
                        worker_init_fn=seed_worker,
                        generator=gen)

    _, file_dev = genSpoof_list(dir_meta=dev_trial_path,
                                is_train=False,
                                is_eval=False)
    print("no. validation files:", len(file_dev))

    # dev_set = Dataset_HAD_devtest_whisper_4s(list_IDs=file_dev,
    #                                         base_dir=dev_database_path)
    

    dev_set = Dataset_ASVspoof2019_devNeval_5s(list_IDs=file_dev,
                                            base_dir=dev_database_path)


    dev_loader = DataLoader(dev_set,
                            batch_size=16,
                            shuffle=False,
                            drop_last=False,
                            pin_memory=True)

    file_eval = genSpoof_list(dir_meta=eval_trial_path,
                              is_train=False,
                              is_eval=True)

    # eval_set = Dataset_HAD_devtest_whisper_4s(list_IDs=file_eval,
    #                                          base_dir=eval_database_path)

    eval_set = Dataset_ASVspoof2019_devNeval_5s(list_IDs=file_eval,
                                             base_dir=eval_database_path)


    eval_loader = DataLoader(eval_set,
                             batch_size=16,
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
        fname_list.extend(utt_id)
        score_list.extend(batch_score.tolist())

    assert len(trial_lines) == len(fname_list) == len(score_list)
    with open(save_path, "w") as fh:
        for fn, sco, trl in zip(fname_list, score_list, trial_lines):
            _, utt_id, _, src, key = trl.strip().split(' ')
            assert fn == utt_id
            fh.write("{} {} {} {}\n".format(utt_id, src, key, sco))
    print("Scores saved to {}".format(save_path))

def train_epoch(
    trn_loader: DataLoader,
    model,
    optim: Union[torch.optim.SGD, torch.optim.Adam],
    device: torch.device):
    """Train the model for one epoch"""
    running_loss = 0
    num_total = 0.0
    model.train()

    # criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor([0.1, 0.9]).to(device))
    
    for batch_x, batch_y in trn_loader:
        start_time = time.time()
        batch_x, batch_y = batch_x.to(device), batch_y.view(-1).long().to(device)
        batch_size = batch_x.size(0)
        num_total += batch_size
        
        batch_out = model(batch_x, torch.LongTensor([16000*5]*batch_size))
        # batch_loss = criterion(batch_out, batch_y)
        
        # running_loss += batch_loss.item() * batch_size
        # optim.zero_grad()
        # batch_loss.backward()
        # optim.step()
        print("time cost:{:.2f}s".format(time.time()-start_time))
    running_loss /= num_total
    return running_loss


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
        default="./exp_result_wav2vec_only",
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