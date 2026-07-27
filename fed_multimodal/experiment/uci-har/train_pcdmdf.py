#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
执行入口：Prototype-Contrastive Dynamic Multimodal Data Fusion (PC-DMDF)
"""

import json
import torch
import random
import numpy as np
import pandas as pd
import torch.nn as nn
import argparse, logging
import copy, os

from tqdm import tqdm
from pathlib import Path

from fed_multimodal.constants import constants
from fed_multimodal.trainers.server_trainer import Server
from fed_multimodal.dataloader.dataload_manager import DataloadManager

# ==========================================
# 导入我们独立编写的 PC-DMDF 模型与客户端训练器
# ==========================================
from fed_multimodal.model.pcdmdf_models import PCDMDF_HARClassifier
from fed_multimodal.trainers.pcdmdf_trainer import ClientPCDMDF

# Define logging console
logging.basicConfig(
    format='%(asctime)s %(levelname)-3s ==> %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S'
)


def set_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def parse_args():
    # read path config files
    path_conf = dict()
    with open(str(Path(os.path.realpath(__file__)).parents[2].joinpath('system.cfg'))) as f:
        for line in f:
            key, val = line.strip().split('=')
            path_conf[key] = val.replace("\"", "")

    # If default setting
    if path_conf["data_dir"] == ".":
        path_conf["data_dir"] = str(Path(os.path.realpath(__file__)).parents[2].joinpath('data'))
    if path_conf["output_dir"] == ".":
        path_conf["output_dir"] = str(Path(os.path.realpath(__file__)).parents[2].joinpath('output'))

    parser = argparse.ArgumentParser(description='FedMultimodal PC-DMDF experiments')
    parser.add_argument('--data_dir', default=path_conf["output_dir"], type=str, help='output feature directory')
    parser.add_argument('--acc_feat', default='acc', type=str, help="acc feature name")
    parser.add_argument('--gyro_feat', default='gyro', type=str, help="gyro feature name")
    parser.add_argument('--learning_rate', default=0.05, type=float, help="learning rate")
    parser.add_argument('--global_learning_rate', default=0.05, type=float, help="global learning rate")
    parser.add_argument('--sample_rate', default=0.1, type=float, help="client sample rate")
    parser.add_argument('--num_epochs', default=300, type=int, help="total training rounds")
    parser.add_argument('--test_frequency', default=1, type=int, help="perform test frequency")
    parser.add_argument('--local_epochs', default=1, type=int, help="local epochs")
    parser.add_argument('--hid_size', type=int, default=64, help='RNN hidden size dim')
    parser.add_argument('--optimizer', default='sgd', type=str, help="optimizer")
    parser.add_argument('--mu', type=float, default=0.001, help='Fed prox term')
    parser.add_argument('--fed_alg', default='fed_avg', type=str, help="federated learning aggregation algorithm")
    parser.add_argument('--batch_size', default=16, type=int, help="training batch size")
    parser.add_argument("--alpha", type=float, default=1.0, help="alpha in direchlet distribution")

    # Simulation Args
    parser.add_argument("--missing_modality", type=bool, default=False)
    parser.add_argument("--en_missing_modality", dest='missing_modality', action='store_true')
    parser.add_argument("--missing_modailty_rate", type=float, default=0.5)
    parser.add_argument("--missing_label", type=bool, default=False)
    parser.add_argument("--en_missing_label", dest='missing_label', action='store_true')
    parser.add_argument("--missing_label_rate", type=float, default=0.5)
    parser.add_argument('--label_nosiy', type=bool, default=False)
    parser.add_argument("--en_label_nosiy", dest='label_nosiy', action='store_true')
    parser.add_argument('--label_nosiy_level', type=float, default=0.1)

    # 为了兼容原 ServerTrainer 的 log 命名逻辑，保留 att 参数，但在模型内部我们使用了固定的注意力融合
    parser.add_argument('--att', type=bool, default=True)
    parser.add_argument('--att_name', type=str, default='pcdmdf_att')

    parser.add_argument("--dataset", type=str, default="uci-har", help='data set name')
    parser.add_argument('--modality', type=str, default='multimodal', help='modality type')

    args = parser.parse_args()
    return args


if __name__ == '__main__':

    # argument parser
    args = parse_args()

    # data manager
    dm = DataloadManager(args)
    dm.get_simulation_setting(alpha=args.alpha)

    # find device
    device = torch.device("cuda:0") if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available(): logging.info('GPU available, use GPU')
    save_result_dict = dict()

    # ==========================================
    # 强制使用我们写好的 ClientPCDMDF
    # ==========================================
    Client = ClientPCDMDF

    # load simulation feature
    dm.load_sim_dict()
    # load client ids
    dm.get_client_ids()
    # set dataloaders
    dataloader_dict = dict()
    logging.info('Reading Data')
    for client_id in tqdm(dm.client_ids):
        acc_dict = dm.load_acc_feat(client_id=client_id)
        gyro_dict = dm.load_gyro_feat(client_id=client_id)
        dm.get_label_dist(gyro_dict, client_id)

        shuffle = False if client_id in ['dev', 'test'] else True
        client_sim_dict = None if client_id in ['dev', 'test'] else dm.get_client_sim_dict(client_id=client_id)
        dataloader_dict[client_id] = dm.set_dataloader(
            acc_dict,
            gyro_dict,
            shuffle=shuffle,
            client_sim_dict=client_sim_dict,
            default_feat_shape_a=np.array([128, constants.feature_len_dict[args.acc_feat]]),
            default_feat_shape_b=np.array([128, constants.feature_len_dict[args.gyro_feat]]),
        )

    # We perform 5 fold experiments with 5 seeds
    for fold_idx in range(1, 6):
        # number of clients
        client_ids = [client_id for client_id in dm.client_ids if client_id not in ['dev', 'test']]
        num_of_clients = len(client_ids)

        # set seeds
        set_seed(8 * fold_idx)
        # loss function
        criterion = nn.NLLLoss().to(device)

        # ==========================================
        # 实例化我们的 PC-DMDF 模型
        # ==========================================
        global_model = PCDMDF_HARClassifier(
            num_classes=constants.num_class_dict[args.dataset],
            acc_input_dim=constants.feature_len_dict[args.acc_feat],
            gyro_input_dim=constants.feature_len_dict[args.gyro_feat],
            d_hid=args.hid_size
        )
        global_model = global_model.to(device)

        # initialize server
        server = Server(
            args,
            global_model,
            device=device,
            criterion=criterion,
            client_ids=client_ids
        )

        server.initialize_log(fold_idx)
        server.sample_clients(
            num_of_clients,
            sample_rate=args.sample_rate
        )
        server.get_num_params()

        # save json path
        save_json_path = Path(os.path.realpath(__file__)).parents[2].joinpath(
            'result',
            'pcdmdf',  # 区分原始算法的结果保存路径
            args.dataset,
            server.feature,
            server.att,
            server.model_setting_str
        )
        Path.mkdir(save_json_path, parents=True, exist_ok=True)

        server.save_json_file(
            dm.label_dist_dict,
            save_json_path.joinpath('label.json')
        )

        # set seeds again
        set_seed(8 * fold_idx)

        # Training steps
        for epoch in range(int(args.num_epochs)):
            server.initialize_epoch_updates(epoch)
            skip_client_ids = list()

            # 1. Local training
            for idx in server.clients_list[epoch]:
                client_id = client_ids[idx]
                dataloader = dataloader_dict[client_id]
                if dataloader is None:
                    skip_client_ids.append(client_id)
                    continue

                # Initialize our new client object
                client = Client(
                    args,
                    device,
                    criterion,
                    dataloader,
                    model=copy.deepcopy(server.global_model),
                    label_dict=dm.label_dist_dict[client_id],
                    num_class=constants.num_class_dict[args.dataset]
                )

                client.update_weights()
                # server append updates
                server.save_train_updates(
                    copy.deepcopy(client.get_parameters()),
                    client.result['sample'],
                    client.result
                )
                del client

            logging.info(f'Client Round: {epoch}, Skip client {skip_client_ids}')

            # 2. aggregate, load new global weights
            if len(server.num_samples_list) == 0: continue

            # Server 端的 average_weights 会自动处理 self.proto_acc 和 self.proto_gyro 的聚合！
            server.average_weights()
            logging.info('---------------------------------------------------------')
            server.log_classification_result(
                data_split='train',
                metric='f1'
            )

            if epoch % args.test_frequency == 0:
                with torch.no_grad():
                    # 3. Perform the validation on dev set
                    server.inference(dataloader_dict['dev'])
                    server.result_dict[epoch]['dev'] = server.result
                    server.log_classification_result(data_split='dev', metric='f1')

                    # 4. Perform the test on holdout set
                    server.inference(dataloader_dict['test'])
                    server.result_dict[epoch]['test'] = server.result
                    server.log_classification_result(data_split='test', metric='f1')

                logging.info('---------------------------------------------------------')
                server.log_epoch_result(metric='f1')
            logging.info('---------------------------------------------------------')

        # Performance save code
        save_result_dict[f'fold{fold_idx}'] = server.summarize_dict_results()

        # output to results
        server.save_json_file(save_result_dict, save_json_path.joinpath('result.json'))

    # Calculate the average of the 5-fold experiments
    save_result_dict['average'] = dict()
    for metric in ['f1', 'acc', 'top5_acc']:
        result_list = list()
        for key in save_result_dict:
            if metric not in save_result_dict[key]: continue
            result_list.append(save_result_dict[key][metric])
        save_result_dict['average'][metric] = np.nanmean(result_list)

    # dump the dictionary
    server.save_json_file(save_result_dict, save_json_path.joinpath('result.json'))