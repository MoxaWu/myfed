#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prototype-Contrastive Dynamic Multimodal Data Fusion (PC-DMDF-Patch)
Client Local Trainer - Compatible with Multiclass & Multilabel (PTB-XL)
"""

import copy
import torch
import warnings
import numpy as np
import torch.nn.functional as F

from torch import nn

warnings.filterwarnings('ignore')

from fed_multimodal.trainers.evaluation import EvalMetric
from fed_multimodal.trainers.optimizer import FedProxOptimizer


class ClientPCDMDF(object):
    """
    专门针对 PC-DMDF-Patch 模型的联邦客户端训练器
    包含主任务分类损失 (CrossEntropy / BCEWithLogits) 与 单模态类级对齐损失 (InfoNCE)
    """

    def __init__(
            self,
            args,
            device,
            criterion,
            dataloader,
            model,
            label_dict=None,
            num_class=None
    ):
        self.args = args
        self.model = model
        self.device = device
        self.criterion = criterion
        self.dataloader = dataloader

        # 自动判定是否为 PTB-XL 的多标签任务
        self.multilabel = True if args.dataset == 'ptb-xl' else False

        # PC-DMDF 超参数
        self.tau = 0.1  # InfoNCE 温度系数
        self.lambda_align = 0.5  # 单模态对齐损失的权重
        self.beta_atten = 1.0  # 注意力监督的权重

    def get_parameters(self):
        # 返回本地更新后的模型参数（包含原型参数）
        return self.model.state_dict()

    def get_model_result(self):
        return self.result

    def get_test_true(self):
        return self.test_true

    def get_test_pred(self):
        return self.test_pred

    def get_train_groundtruth(self):
        return self.train_groundtruth

    def update_weights(self):
        # 开启训练模式
        self.model.train()

        # 初始化评估器
        self.eval = EvalMetric(self.multilabel)

        # 配置优化器
        if self.args.optimizer.lower() == 'adam':
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.args.learning_rate,
                weight_decay=1e-5
            )
        elif self.args.fed_alg in ['fed_avg', 'fed_opt']:
            optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=self.args.learning_rate,
                momentum=0.9,
                weight_decay=1e-5
            )
        else:
            optimizer = FedProxOptimizer(
                self.model.parameters(),
                lr=self.args.learning_rate,
                momentum=0.9,
                weight_decay=1e-5,
                mu=self.args.mu
            )

        for iter in range(int(self.args.local_epochs)):
            for batch_idx, batch_data in enumerate(self.dataloader):
                if self.args.dataset == 'extrasensory' and batch_idx > 20: continue

                self.model.zero_grad()
                optimizer.zero_grad()

                if self.args.modality == "multimodal":
                    x_a, x_b, l_a, l_b, y = batch_data
                    x_a, x_b, y = x_a.to(self.device), x_b.to(self.device), y.to(self.device)
                    l_a, l_b = l_a.to(self.device), l_b.to(self.device)

                    # 1. 前向传播 (完美适配 PTB-XL PC-DMDF-Patch 接口)
                    # 返回的 att_weights 是平均后的风控权重
                    outputs, x_a_pool, x_b_pool, mask_a, mask_b, att_weights_mean = self.model(
                        x_a.float(), x_b.float(), l_a, l_b
                    )

                    # 【致命地雷防御】：
                    # PTB-XL 使用 BCEWithLogitsLoss，绝对不能做 log_softmax 或 sigmoid！
                    # 只有单标签且 criterion 为 NLLLoss 时，才做 log_softmax。
                    if not self.multilabel and isinstance(self.criterion, nn.NLLLoss):
                        outputs = torch.log_softmax(outputs, dim=1)

                    # 2. 计算主任务分类损失 L_task
                    # 如果是 PTB-XL，此时的 outputs 是纯 Logits，y 是 multi-hot 向量
                    loss_task = self.criterion(outputs, y.float() if self.multilabel else y)

                    # =======================================================
                    # 3. 计算单模态类级对齐损失 L_unimodal_align (InfoNCE)
                    # 【核心重构：全向量化，杜绝低效 for 循环】
                    # =======================================================
                    loss_align = 0.0
                    valid_align_count = 0.0

                    # 1. 原型 L2 归一化
                    proto_a = F.normalize(self.model.proto_i_to_avf, p=2, dim=1)
                    proto_b = F.normalize(self.model.proto_v1_to_v6, p=2, dim=1)

                    # 2. 特征 L2 归一化
                    norm_x_a = F.normalize(x_a_pool, p=2, dim=1)
                    norm_x_b = F.normalize(x_b_pool, p=2, dim=1)

                    # 3. 计算相似度矩阵 [B, num_classes]
                    sim_a = torch.matmul(norm_x_a, proto_a.T) / self.tau
                    sim_b = torch.matmul(norm_x_b, proto_b.T) / self.tau

                    # 4. 根据任务类型选择 Loss 计算方式
                    if self.multilabel:
                        # PTB-XL 多标签：独立二分类 (BCE)
                        loss_a_all = F.binary_cross_entropy_with_logits(sim_a, y.float(), reduction='none').mean(dim=1)
                        loss_b_all = F.binary_cross_entropy_with_logits(sim_b, y.float(), reduction='none').mean(dim=1)
                    else:
                        # 单标签任务：InfoNCE (CrossEntropy)
                        loss_a_all = F.cross_entropy(sim_a, y, reduction='none')
                        loss_b_all = F.cross_entropy(sim_b, y, reduction='none')

                    # 5. 应用掩码 (mask) 并汇总
                    loss_a_masked = loss_a_all * mask_a.squeeze(1)
                    loss_align += loss_a_masked.sum()
                    valid_align_count += mask_a.sum().item()

                    loss_b_masked = loss_b_all * mask_b.squeeze(1)
                    loss_align += loss_b_masked.sum()
                    valid_align_count += mask_b.sum().item()

                    if valid_align_count > 0:
                        loss_align = loss_align / valid_align_count

                    # ==========================================
                    # 4. 计算注意力监督损失 L_atten (MSE Loss)
                    # ==========================================
                    confidence = 0.9

                    # 动态生成软目标分布 (Soft target distribution)
                    target_att_a = mask_a * confidence + (1.0 - mask_a) * (1.0 - confidence)
                    target_att_b = mask_b * confidence + (1.0 - mask_b) * (1.0 - confidence)

                    # 再次归一化，确保和为 1
                    sum_target = target_att_a + target_att_b
                    target_att_a = target_att_a / sum_target
                    target_att_b = target_att_b / sum_target

                    # 拼接为 [Batch, 2] 的目标标签矩阵
                    target_att = torch.cat([target_att_a, target_att_b], dim=1).to(self.device)

                    # 接收模型传来的 att_weights_mean (宏观通道均值) [B, 2]
                    loss_atten = F.mse_loss(att_weights_mean, target_att)

                    # ==========================================
                    # 5. 联合优化 Loss
                    # ==========================================
                    loss = loss_task + self.lambda_align * loss_align + self.beta_atten * loss_atten

                else:
                    # 单模态 Baseline 维持不变
                    x, l, y = batch_data
                    x, l, y = x.to(self.device), l.to(self.device), y.to(self.device)
                    outputs, _ = self.model(x.float(), l)

                    if not self.multilabel and isinstance(self.criterion, nn.NLLLoss):
                        outputs = torch.log_softmax(outputs, dim=1)

                    loss = self.criterion(outputs, y.float() if self.multilabel else y)

                # 反向传播与梯度裁剪
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
                optimizer.step()

                # 记录评估结果
                if not self.multilabel:
                    self.eval.append_classification_results(y, outputs, loss_task)
                else:
                    self.eval.append_multilabel_results(y, outputs, loss_task)

        # 汇总 epoch 训练结果
        if not self.multilabel:
            self.result = self.eval.classification_summary()
        else:
            self.result = self.eval.multilabel_summary()