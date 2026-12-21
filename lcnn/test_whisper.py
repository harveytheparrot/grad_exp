import torch
import torch.nn as nn
import torch
import torch.nn as nn
import torch.utils.data
from pathlib import Path
import argparse
from torch.utils.data import DataLoader
from data_utils import (Dataset_HAD_whisper_4s, Dataset_HAD_devtest_whisper_4s,Dataset_HAD_whisper, Dataset_HAD_devtest_whisper,
                        genSpoof_list_HAD_devtest, genSpoof_list_HAD)
from utils import seed_worker
from typing import Dict, List, Union
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import whisper


def main(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # model_id = "openai/whisper-large-v3-turbo"
    # torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    # model = AutoModelForSpeechSeq2Seq.from_pretrained(
    # model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True)
    # model.to(device)
    # processor = AutoProcessor.from_pretrained(model_id)
    # print(model)

    model = whisper.load_model("turbo")
    # print(model)
    n_mels = model.dims.n_mels
    print(n_mels)
    print(type(n_mels))
    model = model.encoder
    print(model)

    database_path = Path('/home/yzy/data/dataset/HAD_silence')
    eval_trial_path = Path('/home/yzy/data/dataset/HAD_processed/HAD_test_short4_protocol/HAD_test_label.txt')
    trn_loader, dev_loader, eval_loader = get_loader(parser.parse_args(), database_path, args.seed)
    produce_evaluation_file(eval_loader, model, device, eval_trial_path)

def get_loader(
        args: argparse.Namespace,
        database_path: str,
        seed: int) -> List[torch.utils.data.DataLoader]:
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

    # train_set = Dataset_HAD_whisper_4s(list_IDs=file_train,
    #                                        labels=d_label_trn,
    #                                        base_dir=trn_database_path)
    
    train_set = Dataset_HAD_whisper_4s(list_IDs=file_train,
                                           labels=d_label_trn,
                                           base_dir=trn_database_path)
    gen = torch.Generator()
    gen.manual_seed(seed)
    # trn_loader = DataLoader(train_set,
    #                         batch_size=config["batch_size"],
    #                         shuffle=True,
    #                         drop_last=True,
    #                         pin_memory=True,
    #                         worker_init_fn=seed_worker,
    #                         generator=gen)
    trn_loader = DataLoader(train_set,
                        batch_size=16,
                        shuffle=True,
                        drop_last=True,
                        pin_memory=True,
                        worker_init_fn=seed_worker,
                        generator=gen)

    file_dev = genSpoof_list_HAD_devtest(dir_meta=dev_trial_path)
    print("no. validation files:", len(file_dev))

    # dev_set = Dataset_HAD_devtest_whisper_4s(list_IDs=file_dev,
    #                                         base_dir=dev_database_path)
    

    dev_set = Dataset_HAD_devtest_whisper_4s(list_IDs=file_dev,
                                            base_dir=dev_database_path)


    # dev_loader = DataLoader(dev_set,
    #                         batch_size=config["batch_size"],
    #                         shuffle=False,
    #                         drop_last=False,
    #                         pin_memory=True)

    # file_eval = genSpoof_list_HAD_devtest(dir_meta=eval_trial_path)
    # eval_set = Dataset_HAD_devtest(list_IDs=file_eval,
    #                                          base_dir=eval_database_path)
    # eval_loader = DataLoader(eval_set,
    #                          batch_size=config["batch_size"],
    #                          shuffle=False,
    #                          drop_last=False,
    #                          pin_memory=True)
    dev_loader = DataLoader(dev_set,
                            batch_size=16,
                            shuffle=False,
                            drop_last=False,
                            pin_memory=True)

    file_eval = genSpoof_list_HAD_devtest(dir_meta=eval_trial_path)

    # eval_set = Dataset_HAD_devtest_whisper_4s(list_IDs=file_eval,
    #                                          base_dir=eval_database_path)

    eval_set = Dataset_HAD_devtest_whisper_4s(list_IDs=file_eval,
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
    trial_path: str) -> None:
    """Perform evaluation and save the score to a file"""
    model.eval()
    with open(trial_path, "r") as f_trl:
        trial_lines = f_trl.readlines()
    for batch_x, utt_id in data_loader:
        batch_size = batch_x.size(0)
        batch_x = batch_x.to(device)
        with torch.no_grad():
            # batch_out = model(batch_x, torch.LongTensor([16000*4]*batch_size))
            # print(batch_out[0][0].shape)
            batch_out = model(batch_x)
            # print(batch_out.shape)
            print(batch_out[:,0:250,:].shape)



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