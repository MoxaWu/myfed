#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import copy
import time
import pdb
import torch
import random
import logging
import argparse
import numpy as np
import torch.nn as nn
import torch.multiprocessing
import types

from tqdm import tqdm
from pathlib import Path

from fed_multimodal.constants import constants
from fed_multimodal.trainers.server_trainer import Server
from fed_multimodal.dataloader.dataload_manager import DataloadManager

# 导入咱们自己写的 PC-DMDF 模型和客户端训练器
from fed_multimodal.model.pcdmdf_models import PCDMDF_ECGClassifier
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

    parser = argparse.ArgumentParser(description='FedMultimodal experiments with PC-DMDF-Patch')

    parser.add_argument('--data_dir', default=path_conf['output_dir'], type=str, help='output feature directory')
    parser.add_argument('--learning_rate', default=0.05, type=float, help="learning rate")
    parser.add_argument('--global_learning_rate', default=0.01, type=float, help="global learning rate")
    parser.add_argument('--sample_rate', default=0.1, type=float, help="client sample rate")
    parser.add_argument('--num_epochs', default=300, type=int, help="total training rounds")
    parser.add_argument('--test_frequency', default=5, type=int, help="perform test frequency")
    parser.add_argument('--local_epochs', default=1, type=int, help="local epochs")
    parser.add_argument('--optimizer', default='sgd', type=str, help="optimizer")
    parser.add_argument('--fed_alg', default='fed_avg', type=str, help="federated learning aggregation algorithm")
    parser.add_argument('--mu', type=float, default=0.001, help='Fed prox term')
    parser.add_argument('--batch_size', default=64, type=int, help="training batch size")

    parser.add_argument("--missing_modality", type=bool, default=False, help="missing modality simulation")
    parser.add_argument("--en_missing_modality", dest='missing_modality', action='store_true')
    parser.add_argument("--missing_modailty_rate", type=float, default=0.5, help='missing rate for modality')
    parser.add_argument("--missing_label", type=bool, default=False, help="missing label simulation")
    parser.add_argument("--en_missing_label", dest='missing_label', action='store_true')
    parser.add_argument("--missing_label_rate", type=float, default=0.5)
    parser.add_argument('--label_nosiy', type=bool, default=False)
    parser.add_argument("--en_label_nosiy", dest='label_nosiy', action='store_true')
    parser.add_argument('--label_nosiy_level', type=float, default=0.1)

    parser.add_argument('--att', type=bool, default=False)
    parser.add_argument("--en_att", dest='att', action='store_true')
    parser.add_argument('--hid_size', type=int, default=128, help='PC-DMDF Hidden size dim')
    parser.add_argument('--att_name', type=str, default='multihead', help='attention name')
    parser.add_argument('--modality', type=str, default='multimodal', help='modality type')
    parser.add_argument("--dataset", type=str, default="ptb-xl", help='data set name')

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    # argument parser
    args = parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        print('GPU available, use GPU')

    save_result_dict = dict()

    # 我们这里统一使用我们编写的 PC-DMDF 客户端训练器
    Client = ClientPCDMDF

    # We perform 5 fold experiments with 5 seeds
    for fold_idx in range(1, 6):
        dm = DataloadManager(args)
        dm.get_simulation_setting()
        dm.load_sim_dict()
        dm.get_client_ids(fold_idx=fold_idx)

        # set dataloaders
        dataloader_dict = dict()
        logging.info('Reading Data')
        for client_id in tqdm(dm.client_ids):
            i_avf_dict, v1_v6_dict = dm.load_ecg_feat(client_id=client_id)
            shuffle = False if client_id in ['dev', 'test'] else True
            client_sim_dict = None if client_id in ['dev', 'test'] else dm.get_client_sim_dict(client_id=client_id)
            dataloader_dict[client_id] = dm.set_dataloader(
                i_avf_dict,
                v1_v6_dict,
                shuffle=shuffle,
                client_sim_dict=client_sim_dict,
                default_feat_shape_a=np.array([1000, constants.feature_len_dict["i_to_avf"]]),
                default_feat_shape_b=np.array([1000, constants.feature_len_dict["v1_to_v6"]])
            )

        client_ids = [client_id for client_id in dm.client_ids if client_id not in ['dev', 'test']]
        num_of_clients = len(client_ids)

        set_seed(8 * fold_idx)

        # PTB-XL 专用多标签损失函数
        criterion = nn.BCEWithLogitsLoss().to(device)

        # 实例化咱们自己的模型
        global_model = PCDMDF_ECGClassifier(
            num_classes=constants.num_class_dict[args.dataset],
            i_to_avf_input_dim=constants.feature_len_dict['i_to_avf'],
            v1_to_v6_input_dim=constants.feature_len_dict['v1_to_v6'],
            d_hid=args.hid_size
        ).to(device)

        # =========================================================================
        # 【神级工程技巧：动态代理模式 (Monkey Patching) 适配底层 Server】
        # Server 类的 inference() 函数期望模型输出格式为：preds, x_mm = model(x_a, x_b, l_a, l_b)
        # 但咱们的模型输出了 6 个值 (包含 mask、原型池化等)。
        # 为避免修改底层框架，我们给 forward 动态套一层壳：仅在评估时拦截并截断返回值！
        # =========================================================================
        original_forward = global_model.forward


        def custom_forward_for_server(self, x_i_to_avf, x_v1_to_v6, l_a, l_b):
            # 调用真实的 forward 得到全部 6 个输出
            outs = original_forward(x_i_to_avf, x_v1_to_v6, l_a, l_b)
            # 如果当前是 Server 端的 eval 评估模式，则只吐出前 2 个（第二个可以给 None）
            if not self.training:
                return outs[0], None
                # 如果是在 Client 端训练，则原封不动返回 6 个
            return outs


        # 动态绑定到全局模型上
        global_model.forward = types.MethodType(custom_forward_for_server, global_model)
        # =========================================================================

        server = Server(
            args,
            global_model,
            device=device,
            criterion=criterion,
            client_ids=client_ids
        )
        server.initialize_log(fold_idx)
        server.sample_clients(num_of_clients, sample_rate=args.sample_rate)
        server.get_num_params()

        # save json path
        save_json_path = Path(os.path.realpath(__file__)).parents[2].joinpath(
            'result',
            args.fed_alg,
            args.dataset,
            server.feature,
            server.att,
            server.model_setting_str
        )
        Path.mkdir(save_json_path, parents=True, exist_ok=True)
        set_seed(8 * fold_idx)

        for epoch in range(int(args.num_epochs)):
            server.initialize_epoch_updates(epoch)
            skip_client_ids = list()

            # 1. 客户端本地训练环节 (Local Training)
            for idx in server.clients_list[epoch]:
                client_id = client_ids[idx]
                dataloader = dataloader_dict[client_id]

                # 【这就是你问的 Skip Client 的判断点！】
                # 如果因为 Non-IID 导致这个客户端完全没数据，Server 会直接拦截它
                if dataloader is None:
                    skip_client_ids.append(client_id)
                    continue

                # 初始化我们的 PC-DMDF 客户端训练器
                client = Client(
                    args=args,
                    device=device,
                    criterion=criterion,
                    dataloader=dataloader,
                    model=copy.deepcopy(server.global_model),
                    num_class=constants.num_class_dict[args.dataset]
                )

                # 开启本地梯度更新（原型会跟着一起迭代）
                client.update_weights()

                # 服务器接收该客户端的最新权重（原型已经隐式包含在 get_parameters 中）
                server.save_train_updates(
                    copy.deepcopy(client.get_parameters()),
                    client.result['sample'],
                    client.result
                )
                del client

            # 打印本轮被“淘汰”的休眠客户端
            logging.info(f'Client Round: {epoch}, Skip client {skip_client_ids}')

            # 2. 全局聚合 (FedAvg) - 注意：模型参数和静态原型都在此完成了完美的平均！
            server.average_weights()
            logging.info('---------------------------------------------------------')
            server.log_multilabel_result(data_split='train', metric='macro_f')

            # 3. 定期使用验证集和测试集进行统考，判定是否产生新的 Best Epoch
            if epoch % args.test_frequency == 0 or epoch == int(args.num_epochs) - 1:
                with torch.no_grad():
                    # 在开发集上评估
                    server.inference(dataloader_dict['dev'])
                    server.result_dict[epoch]['dev'] = server.result
                    server.log_multilabel_result(data_split='dev', metric='macro_f')

                    # 在测试集上评估
                    server.inference(dataloader_dict['test'])
                    server.result_dict[epoch]['test'] = server.result
                    server.log_multilabel_result(data_split='test', metric='macro_f')

                logging.info('---------------------------------------------------------')
                server.log_epoch_result(metric='macro_f')
            logging.info('---------------------------------------------------------')

        # 记录 5-fold 每一折的最终成绩
        save_result_dict[f'fold{fold_idx}'] = server.summarize_dict_results()
        server.save_json_file(save_result_dict, save_json_path.joinpath('result.json'))

    # 计算 5折交叉验证 的平均成绩
    save_result_dict['average'] = dict()
    for metric in ['macro_f', 'acc']:
        result_list = list()
        for key in save_result_dict:
            if metric not in save_result_dict[key]: continue
            result_list.append(save_result_dict[key][metric])
        save_result_dict['average'][metric] = np.nanmean(result_list)

    server.save_json_file(save_result_dict, save_json_path.joinpath('result.json'))
    logging.info("Federated Training with PC-DMDF-Patch Completed Successfully! ")