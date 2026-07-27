#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prototype-Contrastive Dynamic Multimodal Data Fusion (PC-DMDF-Patch)
Fine-grained Temporal Patching Architecture for Partial Modality Loss Scenario
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class Conv1dEncoder(nn.Module):
    """
    底层的一维卷积波形模式提取器（保持不变，输出时序步长为原始信号的 1/8）
    """

    def __init__(
            self,
            input_dim: int,
            n_filters: int,
            dropout: float = 0.1
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, n_filters, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(n_filters, n_filters * 2, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(n_filters * 2, n_filters * 4, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.pooling = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor):
        x = x.float()
        x = x.permute(0, 2, 1)
        x = self.dropout(self.pooling(self.relu(self.conv1(x))))
        x = self.dropout(self.pooling(self.relu(self.conv2(x))))
        x = self.dropout(self.pooling(self.relu(self.conv3(x))))
        x = x.permute(0, 2, 1)
        return x  # shape => [batch_size (B), num_data (T), feature_dim (D)]


class PCDMDF_HARClassifier(nn.Module):
    """
    PC-DMDF-Patch: 基于动态原型时序展开、4倍块元化下采样与 Attention-GRU 级联的多模态分类器
    """

    def __init__(
            self,
            num_classes: int,
            acc_input_dim: int,
            gyro_input_dim: int,
            d_hid: int = 128,
            n_filters: int = 32
    ):
        super(PCDMDF_HARClassifier, self).__init__()
        self.dropout_p = 0.1
        self.num_classes = num_classes
        self.tau = 0.1
        self.d_hid = d_hid

        # ==========================================
        # 阶段 1：底层局部波形提取器（注：已将 RNN 移至网络尾部）
        # ==========================================
        self.acc_conv = Conv1dEncoder(input_dim=acc_input_dim, n_filters=n_filters, dropout=self.dropout_p)
        self.gyro_conv = Conv1dEncoder(input_dim=gyro_input_dim, n_filters=n_filters, dropout=self.dropout_p)

        # RNN module
        self.acc_rnn = nn.GRU(
            input_size=n_filters*4,
            hidden_size=d_hid,
            num_layers=1,
            batch_first=True,
            dropout=self.dropout_p,
            bidirectional=False
        )

        self.gyro_rnn = nn.GRU(
            input_size=n_filters*4,
            hidden_size=d_hid,
            num_layers=1,
            batch_first=True,
            dropout=self.dropout_p,
            bidirectional=False
        )

        # ==========================================
        # 阶段 2：全局类别-模态静态原型库
        # ==========================================
        self.proto_acc = nn.Parameter(torch.randn(num_classes, d_hid))
        self.proto_gyro = nn.Parameter(torch.randn(num_classes, d_hid))

        # ==========================================
        # 阶段 3：风控门控网络 与 跨模态通道融合
        # ==========================================
        self.att_fc = nn.Sequential(
            nn.Linear(d_hid * 2, d_hid),
            nn.Tanh(),
            nn.Linear(d_hid, 2 * d_hid)
        )

        # 核心算子：将拼接后的 [B, 256通道, 16步] 融合降维为 [B, 128通道, 16步]
        self.patch_conv = nn.Conv1d(
            in_channels=d_hid * 2,
            out_channels=d_hid,
            kernel_size=1,
            stride=1
        )

        # ==========================================
        # 阶段 4：空间纠缠(Transformer) + 时序因果收敛(GRU)
        # ==========================================
        # 在 16 个动作语义块（Patch）之间进行全局上下文纠缠
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_hid,
            nhead=2,
            dim_feedforward=d_hid * 2,
            batch_first=True,
            dropout=self.dropout_p
        )
        self.cross_modal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # 终点站收水模块：按时间之箭梳理 16 个 Patch，输出单一表征
        self.temporal_gru = nn.GRU(
            input_size=d_hid,
            hidden_size=d_hid,
            num_layers=1,
            batch_first=True
        )

        # 最终线性分类器
        self.classifier = nn.Sequential(
            nn.Linear(d_hid, 64),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(64, num_classes)
        )

        self.init_weight()

    def init_weight(self):
        nn.init.xavier_uniform_(self.proto_acc)
        nn.init.xavier_uniform_(self.proto_gyro)
        for m in self._modules:
            if type(m) == nn.Linear:
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0.01)

    def forward(self, x_acc, x_gyro, l_a, l_b):
        # ==========================================
        # 阶段 1：底层时序波形提取
        # ==========================================
        feat_acc_seq = self.acc_conv(x_acc)    # [B, 16, 128]
        feat_gyro_seq = self.gyro_conv(x_gyro) # [B, 16, 128]

        # # 2. Rnn forward
        # feat_acc_seq, _ = self.acc_rnn(feat_acc_seq)
        # feat_gyro_seq, _ = self.gyro_rnn(feat_gyro_seq)

        # 专供 Trainer 端计算 InfoNCE 单模态局部对齐使用的“均值锚点”
        x_acc_pool = torch.mean(feat_acc_seq, dim=1)   # [B, 128]
        x_gyro_pool = torch.mean(feat_gyro_seq, dim=1) # [B, 128]

        mask_a = (l_a > 0).float().unsqueeze(1)  # [B, 1]
        mask_b = (l_b > 0).float().unsqueeze(1)

        # ==========================================
        # 阶段 2：静态原型的「时序动态展开幻觉」
        # ==========================================
        norm_acc_seq = F.normalize(feat_acc_seq, p=2, dim=-1)     # [B, 16, 128]
        norm_gyro_seq = F.normalize(feat_gyro_seq, p=2, dim=-1)   # [B, 16, 128]
        norm_proto_acc = F.normalize(self.proto_acc, p=2, dim=-1)   # [C, 128]
        norm_proto_gyro = F.normalize(self.proto_gyro, p=2, dim=-1)

        # 逐帧计算瞬间后验概率分布 [B, 16, C]
        sim_acc_seq = torch.matmul(norm_acc_seq, norm_proto_acc.T) / self.tau
        p_acc_seq = torch.softmax(sim_acc_seq, dim=-1)

        sim_gyro_seq = torch.matmul(norm_gyro_seq, norm_proto_gyro.T) / self.tau
        p_gyro_seq = torch.softmax(sim_gyro_seq, dim=-1)

        # 由静生动：利用瞬间概率作为牵引绳，将静态原型展开为 16 步的伪波形
        imputed_acc_seq = torch.matmul(p_gyro_seq, self.proto_acc)   # [B, 16, 128]
        imputed_gyro_seq = torch.matmul(p_acc_seq, self.proto_gyro)  # [B, 16, 128]

        # 时序动态路由（将 mask 扩展为 [B, 1, 1] 以支持时间轴广播机制）
        mask_a_seq = mask_a.unsqueeze(2)
        mask_b_seq = mask_b.unsqueeze(2)

        final_acc_seq = mask_a_seq * feat_acc_seq + (1.0 - mask_a_seq) * imputed_acc_seq
        final_gyro_seq = mask_b_seq * feat_gyro_seq + (1.0 - mask_b_seq) * imputed_gyro_seq

        # ==========================================
        # 阶段 3：缺失感知门控缩放 与 跨模态融合
        # ==========================================
        # 1. 宏观风控评估（基于整段序列的能量均值打分）
        concat_mean = torch.cat([final_acc_seq.mean(dim=1), final_gyro_seq.mean(dim=1)], dim=-1) # [B, 256]
        raw_att = torch.sigmoid(self.att_fc(concat_mean)) # [B, 256]

        att_weights = raw_att.view(-1, 2, self.d_hid) # [B, 2, 128]
        alpha_a = att_weights[:, 0, :].unsqueeze(1)   # [B, 1, 128] (支持时间步广播)
        alpha_b = att_weights[:, 1, :].unsqueeze(1)

        # 2. 物理级通道降权
        scaled_acc_seq = final_acc_seq * alpha_a
        scaled_gyro_seq = final_gyro_seq * alpha_b

        att_weights_mean = att_weights.mean(dim=2)  # [B, 2] 原样吐给 Trainer 算风控 MSE

        # 3. 通道拼接 并执行 跨模态融合
        # [B, 16步, 128] + [B, 16步, 128] -> [B, 16步, 256通道]
        patched_input = torch.cat([scaled_acc_seq, scaled_gyro_seq], dim=-1)

        # Conv1d 接收的维度为 [Batch, Channel, Length]，进出前后需做轴置换
        # [B, 256, 16步] -> Conv1d(1x1) -> [B, 128, 16步] -> 换回 [B, 16, 128]
        patches = self.patch_conv(patched_input.permute(0, 2, 1)).permute(0, 2, 1)

        # ==========================================
        # 阶段 4：Patch级自注意力交互 与 GRU时序因果收敛
        # ==========================================
        # 1. 空间非线性纠缠：在 16 个动作语义块之间交换残缺补全线索
        interacted_patches = self.cross_modal_transformer(patches)  # [B, 16, 128]

        # 2. 注入时间之箭：送入终点站 GRU 按因果顺序严格过一遍
        _, gru_last_hidden = self.temporal_gru(interacted_patches)  # hidden shape: [1, B, 128]

        # 3. 极其优雅的表征坍缩：直接拔出 GRU 脑袋里的最后一步记忆作为终极表征
        h_final = gru_last_hidden.squeeze(0)  # [B, 128]

        # 4. 线性分类判决
        preds = self.classifier(h_final)

        return preds, x_acc_pool, x_gyro_pool, mask_a, mask_b, att_weights_mean


class PCDMDF_ECGClassifier(nn.Module):
    """
    PC-DMDF-Patch 模型 - PTB-XL 适配版
    Modality A: I to aVF (Limb leads)
    Modality B: V1 to V6 (Chest leads)
    """

    def __init__(
            self,
            num_classes: int,
            i_to_avf_input_dim: int,  # 6
            v1_to_v6_input_dim: int,  # 6
            d_hid: int = 64,  # 设置为 128 (对应 n_filters * 4 = 32 * 4)
            n_filters: int = 32
    ):
        super(PCDMDF_ECGClassifier, self).__init__()
        self.dropout_p = 0.1
        self.num_classes = num_classes
        self.tau = 0.1
        self.d_hid = d_hid

        # ==========================================
        # 模块一：底层时序波形提取器（自然时序块元化）
        # ==========================================
        self.i_to_avf_conv = Conv1dEncoder(
            input_dim=i_to_avf_input_dim,
            n_filters=n_filters,
            dropout=self.dropout_p
        )
        self.v1_to_v6_conv = Conv1dEncoder(
            input_dim=v1_to_v6_input_dim,
            n_filters=n_filters,
            dropout=self.dropout_p
        )

        self.proj_a = nn.Linear(n_filters * 4, d_hid)
        self.proj_b = nn.Linear(n_filters * 4, d_hid)

        # ==========================================
        # 模块一与二：全局类别-模态静态原型库 (Learnable Parameters)
        # ==========================================
        self.proto_i_to_avf = nn.Parameter(torch.randn(num_classes, d_hid))
        self.proto_v1_to_v6 = nn.Parameter(torch.randn(num_classes, d_hid))

        # ==========================================
        # 模块三：双维风控门控网络 与 1x1瓶颈卷积预融合
        # ==========================================
        self.att_fc = nn.Sequential(
            nn.Linear(d_hid * 2, d_hid),
            nn.Tanh(),
            nn.Linear(d_hid, 2 * d_hid)
        )

        # 核心算子：将拼接后的 [B, 256通道, T步] 融合降维为 [B, 128通道, T步]
        self.patch_conv = nn.Conv1d(
            in_channels=d_hid * 2,
            out_channels=d_hid,
            kernel_size=4,
            stride=4
        )

        # ==========================================
        # 模块四：空间纠缠(Transformer) + 时序因果收敛(GRU)
        # ==========================================
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_hid,
            nhead=2,
            dim_feedforward=d_hid * 2,
            batch_first=True,
            dropout=self.dropout_p
        )
        self.cross_modal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # 终点站 GRU：接管 Transformer 缝合后的块元，理顺时序逻辑
        self.temporal_gru = nn.GRU(
            input_size=d_hid,
            hidden_size=d_hid,
            num_layers=1,
            batch_first=True
        )

        # 最终分类器
        self.classifier = nn.Sequential(
            nn.Linear(d_hid, 64),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(64, num_classes)
        )

        self.init_weight()

    def init_weight(self):
        nn.init.xavier_uniform_(self.proto_i_to_avf)
        nn.init.xavier_uniform_(self.proto_v1_to_v6)
        for m in self._modules:
            if type(m) == nn.Linear:
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0.01)
            if type(m) == nn.Conv1d:
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0.01)

    def forward(self, x_i_to_avf, x_v1_to_v6, l_a, l_b):
        # 1. 卷积提取 (得到时序特征 [B, T', 128])
        feat_a_seq = self.i_to_avf_conv(x_i_to_avf)
        feat_b_seq = self.v1_to_v6_conv(x_v1_to_v6)

        feat_a_seq = self.proj_a(feat_a_seq)
        feat_b_seq = self.proj_b(feat_b_seq)

        # 专供 Trainer 端计算 InfoNCE 使用的均值锚点
        x_a_pool = torch.mean(feat_a_seq, dim=1)
        x_b_pool = torch.mean(feat_b_seq, dim=1)

        # 判定真实模态存在性掩码
        mask_a = (l_a > 0).float().unsqueeze(1)
        mask_b = (l_b > 0).float().unsqueeze(1)

        # ==========================================
        # 2. 静态原型的「时序动态展开幻觉」
        # ==========================================
        norm_a_seq = F.normalize(feat_a_seq, p=2, dim=-1)
        norm_b_seq = F.normalize(feat_b_seq, p=2, dim=-1)
        norm_proto_a = F.normalize(self.proto_i_to_avf, p=2, dim=-1)
        norm_proto_b = F.normalize(self.proto_v1_to_v6, p=2, dim=-1)

        # 逐帧计算瞬间后验概率
        sim_a_seq = torch.matmul(norm_a_seq, norm_proto_a.T) / self.tau
        p_a_seq = torch.softmax(sim_a_seq, dim=-1)

        sim_b_seq = torch.matmul(norm_b_seq, norm_proto_b.T) / self.tau
        p_b_seq = torch.softmax(sim_b_seq, dim=-1)

        # 概率牵引展开静态原型
        imputed_a_seq = torch.matmul(p_b_seq, self.proto_i_to_avf)
        imputed_b_seq = torch.matmul(p_a_seq, self.proto_v1_to_v6)

        mask_a_seq = mask_a.unsqueeze(2)
        mask_b_seq = mask_b.unsqueeze(2)

        final_a_seq = mask_a_seq * feat_a_seq + (1.0 - mask_a_seq) * imputed_a_seq
        final_b_seq = mask_b_seq * feat_b_seq + (1.0 - mask_b_seq) * imputed_b_seq

        # ==========================================
        # 3. 缺失感知门控缩放 与 1x1瓶颈卷积预融合
        # ==========================================
        concat_mean = torch.cat([final_a_seq.mean(dim=1), final_b_seq.mean(dim=1)], dim=-1)
        raw_att = torch.sigmoid(self.att_fc(concat_mean))

        att_weights = raw_att.view(-1, 2, self.d_hid)
        alpha_a = att_weights[:, 0, :].unsqueeze(1)
        alpha_b = att_weights[:, 1, :].unsqueeze(1)

        scaled_a_seq = final_a_seq * alpha_a
        scaled_b_seq = final_b_seq * alpha_b

        # 原样吐给 Trainer 算风控 MSE
        att_weights_mean = att_weights.mean(dim=2)

        # [B, T', 128] + [B, T', 128] -> [B, T', 256]
        patched_input = torch.cat([scaled_a_seq, scaled_b_seq], dim=-1)

        # Pointwise Conv 通道级搅拌融合: [B, 256, T'] -> Conv1d(1x1) -> [B, 128, T']
        patches = self.patch_conv(patched_input.permute(0, 2, 1)).permute(0, 2, 1)

        # ==========================================
        # 4. Patch级自注意力交互 与 GRU时序因果收敛
        # ==========================================
        interacted_patches = self.cross_modal_transformer(patches)
        _, gru_last_hidden = self.temporal_gru(interacted_patches)

        h_final = gru_last_hidden.squeeze(0)
        preds = self.classifier(h_final)

        # 完美对齐咱们刚写好的 ClientPCDMDF Trainer 接口
        return preds, x_a_pool, x_b_pool, mask_a, mask_b, att_weights_mean