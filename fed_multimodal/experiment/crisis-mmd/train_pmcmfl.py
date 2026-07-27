import os

# 开启底层 C++ 崩溃调试堆栈打印 (针对 Windows 下的 0xC0000409 错误)
os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = '1'
os.environ['PYTHONFAULTHANDLER'] = '1'

import torch
import random
import numpy as np
import torch.nn as nn
import argparse, logging
import torch.multiprocessing
import copy, shutil, sys, pdb

from tqdm import tqdm
from pathlib import Path

from fed_multimodal.constants import constants
from fed_multimodal.trainers.server_trainer import Server
from fed_multimodal.model.mm_models import ImageTextClassifier
from fed_multimodal.dataloader.dataload_manager import DataloadManager

from fed_multimodal.trainers.fed_rs_trainer import ClientFedRS
from fed_multimodal.trainers.fed_avg_trainer import ClientFedAvg
from fed_multimodal.trainers.scaffold_trainer import ClientScaffold

# === 引入 PmcmFL 专用组件 ===
from fed_multimodal.model.pmcmfl_models import PmcmFLClassifier, ClientPmcmFL

# ============================

# define logging console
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

    parser = argparse.ArgumentParser(description='PmcmFL (Baseline) experiments')

    parser.add_argument('--data_dir', default=path_conf['output_dir'], type=str, help='output feature directory')
    parser.add_argument('--text_feat', default='mobilebert', type=str, help="text feature name")
    parser.add_argument('--img_feat', default='mobilenet_v2', type=str, help="image feature name")
    parser.add_argument('--att', type=bool, default=False, help='self attention applied or not')
    parser.add_argument("--en_att", dest='att', action='store_true', help="enable self-attention")
    parser.add_argument('--att_name', type=str, default='multihead', help='attention name')
    parser.add_argument('--learning_rate', default=0.1, type=float, help="learning rate")
    parser.add_argument('--global_learning_rate', default=0.05, type=float, help="learning rate")
    parser.add_argument('--sample_rate', default=0.1, type=float, help="client sample rate")
    parser.add_argument('--num_epochs', default=300, type=int, help="total training rounds")
    parser.add_argument('--mu', type=float, default=0.001, help='Fed prox term')
    parser.add_argument('--hid_size', type=int, default=64, help='RNN hidden size dim')
    parser.add_argument('--test_frequency', default=1, type=int, help="perform test frequency")
    parser.add_argument('--local_epochs', default=1, type=int, help="local epochs")
    parser.add_argument('--optimizer', default='sgd', type=str, help="optimizer")

    # 默认算法设为 pmcmfl
    parser.add_argument('--fed_alg', default='pmcmfl', type=str, help="federated learning aggregation algorithm")

    parser.add_argument('--batch_size', default=16, type=int, help="training batch size")
    parser.add_argument("--alpha", type=float, default=1.0, help="alpha in direchlet distribution")
    parser.add_argument("--missing_modality", type=bool, default=False, help="missing modality simulation")
    parser.add_argument("--en_missing_modality", dest='missing_modality', action='store_true',
                        help="enable missing modality simulation")
    parser.add_argument("--missing_modailty_rate", type=float, default=0.5, help='missing rate for modality')
    parser.add_argument("--missing_label", type=bool, default=False, help="missing label simulation")
    parser.add_argument("--en_missing_label", dest='missing_label', action='store_true',
                        help="enable missing label simulation")
    parser.add_argument("--missing_label_rate", type=float, default=0.5, help='missing rate for modality')
    parser.add_argument('--label_nosiy', type=bool, default=False, help='clean label or nosiy label')
    parser.add_argument("--en_label_nosiy", dest='label_nosiy', action='store_true',
                        help="enable label noise simulation")
    parser.add_argument('--label_nosiy_level', type=float, default=0.1, help='nosiy level for labels')
    parser.add_argument('--modality', type=str, default='multimodal', help='modality type')
    parser.add_argument("--dataset", type=str, default="crisis-mmd", help='data set name')

    args = parser.parse_args()
    return args


if __name__ == '__main__':

    # argument parser
    args = parse_args()

    # data manager
    dm = DataloadManager(args)
    dm.get_simulation_setting(alpha=args.alpha)

    # find device
    device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available(): print('GPU available, use GPU')
    save_result_dict = dict()

    # === Client 选择逻辑 ===
    if args.fed_alg in ['fed_avg', 'fed_prox', 'fed_opt']:
        Client = ClientFedAvg
    elif args.fed_alg in ['scaffold']:
        Client = ClientScaffold
    elif args.fed_alg in ['fed_rs']:
        Client = ClientFedRS
    elif args.fed_alg == 'pmcmfl':
        Client = ClientPmcmFL

    # load simulation feature
    dm.load_sim_dict()
    # load client ids
    dm.get_client_ids()

    # set dataloaders
    dataloader_dict = dict()
    logging.info('Reading Data')
    for client_id in tqdm(dm.client_ids):
        # load image & text features
        img_dict = dm.load_img_feat(client_id=client_id)
        text_dict = dm.load_text_feat(client_id=client_id)
        dm.get_label_dist(img_dict, client_id)

        shuffle = False if client_id in ['dev', 'test'] else True
        client_sim_dict = None if client_id in ['dev', 'test'] else dm.get_client_sim_dict(client_id=client_id)

        dataloader_dict[client_id] = dm.set_dataloader(
            img_dict,
            text_dict,
            shuffle=shuffle,
            client_sim_dict=client_sim_dict,
            default_feat_shape_a=np.array([1, constants.feature_len_dict["mobilenet_v2"]]),
            default_feat_shape_b=np.array([32, constants.feature_len_dict["mobilebert"]])
        )

    # We perform 5 fold experiments with 5 seeds
    for fold_idx in range(1, 6):
        client_ids = [client_id for client_id in dm.client_ids if client_id not in ['dev', 'test']]
        num_of_clients = len(client_ids)

        set_seed(8 * fold_idx)
        criterion = nn.NLLLoss().to(device)

        # Define the base model
        base_model = ImageTextClassifier(
            num_classes=constants.num_class_dict[args.dataset],
            img_input_dim=constants.feature_len_dict["mobilenet_v2"],
            text_input_dim=constants.feature_len_dict["mobilebert"],
            d_hid=args.hid_size,
            en_att=args.att,
            att_name=args.att_name
        )

        # === PmcmFL 模型包装 ===
        if args.fed_alg == 'pmcmfl':
            global_model = PmcmFLClassifier(
                base_model=base_model,
                num_classes=constants.num_class_dict[args.dataset],
                d_hid=args.hid_size,
                en_att=args.att,
                att_name=args.att_name
            )
        else:
            global_model = base_model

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

        server.save_json_file(dm.label_dist_dict, save_json_path.joinpath('label.json'))

        # set seeds again
        set_seed(8 * fold_idx)

        # Training steps
        for epoch in range(int(args.num_epochs)):
            server.initialize_epoch_updates(epoch)
            skip_client_ids = list()

            for idx in server.clients_list[epoch]:
                client_id = client_ids[idx]
                dataloader = dataloader_dict[client_id]
                if dataloader is None:
                    skip_client_ids.append(client_id)
                    continue

                # initialize client object
                client = Client(
                    args,
                    device,
                    criterion,
                    dataloader,
                    model=copy.deepcopy(server.global_model),
                    label_dict=dm.label_dist_dict[client_id],
                    num_class=constants.num_class_dict[args.dataset]
                )

                if args.fed_alg == 'scaffold':
                    client.set_control(
                        server_control=copy.deepcopy(server.server_control),
                        client_control=copy.deepcopy(server.client_controls[client_id])
                    )
                    client.update_weights()
                    server.set_client_control(client_id, copy.deepcopy(client.client_control))
                    server.save_train_updates(
                        copy.deepcopy(client.get_parameters()),
                        client.result['sample'],
                        client.result,
                        delta_control=copy.deepcopy(client.delta_control)
                    )
                else:
                    client.update_weights()
                    server.save_train_updates(
                        copy.deepcopy(client.get_parameters()),
                        client.result['sample'],
                        client.result
                    )
                del client

            logging.info(f'Client Round: {epoch}, Skip client {skip_client_ids}')

            # 2. Aggregate
            if len(server.num_samples_list) == 0: continue
            server.average_weights()

            # === PmcmFL 服务端三类全局原型无偏聚合 ===
            if args.fed_alg == 'pmcmfl':
                num_classes = constants.num_class_dict[args.dataset]
                acc_img = {c: [] for c in range(num_classes)}
                acc_text = {c: [] for c in range(num_classes)}
                acc_fused = {c: [] for c in range(num_classes)}

                # 收集客户端上传的原型
                for res in server.result_dict[epoch]['train']:
                    if 'local_protos' in res:
                        for c in res['local_protos']['img']:
                            acc_img[c].append(res['local_protos']['img'][c])
                        for c in res['local_protos']['text']:
                            acc_text[c].append(res['local_protos']['text'][c])
                        for c in res['local_protos']['fused']:
                            acc_fused[c].append(res['local_protos']['fused'][c])

                # 聚合三种原型
                for c in range(num_classes):
                    if len(acc_img[c]) > 0:
                        server.global_model.global_protos_img[c].copy_(torch.stack(acc_img[c]).mean(dim=0).to(device))
                    if len(acc_text[c]) > 0:
                        server.global_model.global_protos_text[c].copy_(torch.stack(acc_text[c]).mean(dim=0).to(device))
                    if len(acc_fused[c]) > 0:
                        server.global_model.global_protos_fused[c].copy_(
                            torch.stack(acc_fused[c]).mean(dim=0).to(device))
            # ==========================================

            # 强制清空 CUDA 缓存，防止内存越界 / 显存碎片化
            torch.cuda.empty_cache()

            logging.info('---------------------------------------------------------')
            server.log_classification_result(data_split='train', metric='f1')

            if epoch % args.test_frequency == 0 or epoch == int(args.num_epochs) - 1:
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
        server.save_json_file(save_result_dict, save_json_path.joinpath('result.json'))

    # Calculate the average of the 5-fold experiments
    save_result_dict['average'] = dict()
    for metric in ['f1', 'acc', 'top5_acc']:
        result_list = list()
        for key in save_result_dict:
            if metric not in save_result_dict[key]: continue
            result_list.append(save_result_dict[key][metric])
        save_result_dict['average'][metric] = np.nanmean(result_list)

    server.save_json_file(save_result_dict, save_json_path.joinpath('result.json'))