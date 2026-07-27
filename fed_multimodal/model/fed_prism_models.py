import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import warnings

warnings.filterwarnings('ignore')


# ==========================================
# 1. 核心模块：软缩放多头自注意力融合
# ==========================================
class PRISMFuseAttention(nn.Module):
    def __init__(self, d_hid=64, d_head=4):
        super().__init__()
        self.att_fc1 = nn.Linear(d_hid, 512)
        self.att_pool = nn.Tanh()
        self.att_fc2 = nn.Linear(512, d_head)
        self.d_hid = d_hid
        self.d_head = d_head

    def forward(self, x, delta_a, delta_b, t_a, t_b, lambda_val=0.0):
        # 构造序列层面的缺失指示向量 delta_seq
        delta_seq_a = delta_a.repeat(1, t_a)
        delta_seq_b = delta_b.repeat(1, t_b)
        delta_seq = torch.cat((delta_seq_a, delta_seq_b), dim=1)

        # 计算 v 向量：v = (1 - delta) + lambda * delta
        v = (1.0 - delta_seq) + lambda_val * delta_seq
        v = v.unsqueeze(-1)

        # 外积生成二维缩放掩码矩阵 M(lambda)
        M_lambda = torch.bmm(v, v.transpose(1, 2))

        # 基础注意力计算
        att = self.att_pool(self.att_fc1(x))
        att = self.att_fc2(att).transpose(1, 2)
        att_score = torch.matmul(att.transpose(1, 2), att)

        # 注入软缩放惩罚
        att_score = att_score * M_lambda.unsqueeze(1)

        att_weights = F.softmax(att_score, dim=-1)
        x_out = torch.mean(torch.matmul(att_weights, x.unsqueeze(1)), dim=1)
        x_out = x_out.mean(axis=1)

        return x_out


# ==========================================
# 2. 核心模型：联邦软填充多模态分类器
# ==========================================
class FedPRISMClassifier(nn.Module):
    def __init__(self, base_har_model, num_classes, d_hid=64):
        super().__init__()
        self.acc_conv = base_har_model.acc_conv
        self.gyro_conv = base_har_model.gyro_conv
        self.acc_rnn = base_har_model.acc_rnn
        self.gyro_rnn = base_har_model.gyro_rnn
        self.classifier = base_har_model.classifier

        self.fuse_att = PRISMFuseAttention(d_hid=d_hid)
        self.G_phi = nn.Linear(d_hid, d_hid)

        self.num_classes = num_classes
        self.d_hid = d_hid
        self.register_buffer("global_protos_acc", torch.zeros(num_classes, d_hid))
        self.register_buffer("global_protos_gyro", torch.zeros(num_classes, d_hid))

    def forward(self, x_acc, x_gyro, l_a, l_b, y=None, lambda_val=0.0):
        batch_size = x_acc.shape[0]
        delta_a = (l_a == 0).float().unsqueeze(-1)
        delta_b = (l_b == 0).float().unsqueeze(-1)

        # 动态条件分支输入层
        if delta_a.sum() < batch_size:
            x_acc_feat = self.acc_conv(x_acc)
            x_acc_feat, _ = self.acc_rnn(x_acc_feat)
            t_a = x_acc_feat.shape[1]
        else:
            t_a = 128 // 8

        if delta_b.sum() < batch_size:
            x_gyro_feat = self.gyro_conv(x_gyro)
            x_gyro_feat, _ = self.gyro_rnn(x_gyro_feat)
            t_b = x_gyro_feat.shape[1]
        else:
            t_b = 128 // 8

        # 概率化软期望填充 (Soft Expected Imputation)
        tau_impute = 0.1  # 检索温度参数
        f_acc_list, f_gyro_list = [], []

        for i in range(batch_size):
            if delta_a[i] == 1:
                f_gyro_exist = torch.mean(x_gyro_feat[i], dim=0)
                if self.training and y is not None:
                    hat_f_acc = self.global_protos_acc[y[i].item()] + self.G_phi(f_gyro_exist)
                else:
                    # 【核心更新】推理阶段：基于 Softmax 的软期望原型合成
                    sim = F.cosine_similarity(f_gyro_exist.unsqueeze(0), self.global_protos_gyro, dim=1)
                    w = F.softmax(sim / tau_impute, dim=0)
                    tilde_G_acc = torch.sum(w.unsqueeze(1) * self.global_protos_acc, dim=0)
                    hat_f_acc = tilde_G_acc + self.G_phi(f_gyro_exist)
                f_acc_list.append(hat_f_acc.unsqueeze(0).repeat(t_a, 1))
            else:
                f_acc_list.append(x_acc_feat[i])

            if delta_b[i] == 1:
                f_acc_exist = torch.mean(x_acc_feat[i], dim=0)
                if self.training and y is not None:
                    hat_f_gyro = self.global_protos_gyro[y[i].item()] #+ self.G_phi(f_acc_exist)
                else:
                    # 【核心更新】推理阶段：基于 Softmax 的软期望原型合成
                    sim = F.cosine_similarity(f_acc_exist.unsqueeze(0), self.global_protos_acc, dim=1)
                    w = F.softmax(sim / tau_impute, dim=0)
                    tilde_G_gyro = torch.sum(w.unsqueeze(1) * self.global_protos_gyro, dim=0)
                    hat_f_gyro = tilde_G_gyro # + self.G_phi(f_acc_exist)
                f_gyro_list.append(hat_f_gyro.unsqueeze(0).repeat(t_b, 1))
            else:
                f_gyro_list.append(x_gyro_feat[i])

        f_acc_prime = torch.stack(f_acc_list, dim=0)
        f_gyro_prime = torch.stack(f_gyro_list, dim=0)
        x_mm = torch.cat((f_acc_prime, f_gyro_prime), dim=1)

        # 传入动态 lambda_val 进行融合
        x_mm_fused = self.fuse_att(x_mm, delta_a, delta_b, t_a, t_b, lambda_val=lambda_val)
        x_mm_compat = torch.cat((x_mm_fused, x_mm_fused), dim=1)

        preds = self.classifier(x_mm_compat)
        return preds, x_mm_fused


class FedPRISMImageTextClassifier(nn.Module):
    def __init__(self, base_model, num_classes, d_hid=64):
        super().__init__()
        # 复用传入的原系统的图文编码器
        self.img_proj = base_model.img_proj
        self.text_rnn = base_model.text_rnn
        self.classifier = base_model.classifier

        # 复用已定义的 PRISMFuseAttention
        self.fuse_att = PRISMFuseAttention(d_hid=d_hid)
        self.G_phi = nn.Linear(d_hid, d_hid)

        self.num_classes = num_classes
        self.d_hid = d_hid
        # 图文对应的全局原型缓存
        self.register_buffer("global_protos_img", torch.zeros(num_classes, d_hid))
        self.register_buffer("global_protos_text", torch.zeros(num_classes, d_hid))

    def forward(self, x_img, x_text, len_i, len_t, y=None, lambda_val=0.0):
        # 兼容打包序列引入的 API
        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

        batch_size = x_img.shape[0]
        # 判断模态是否缺失
        delta_img = (len_i == 0).float().unsqueeze(-1)
        delta_text = (len_t == 0).float().unsqueeze(-1)

        # 对于 Image，投影后没有时间维度 (或者认为时间步 t_img = 1)
        t_img = 1
        if delta_img.sum() < batch_size:
            x_img_feat = self.img_proj(x_img[:, 0, :])  # [B, d_hid]
        else:
            # 极限防御：如果整个 Batch 图全丢，手动初始化全0特征防报错
            x_img_feat = torch.zeros(batch_size, self.d_hid).to(x_img.device)

        # --- 模态 Text 处理分支 (防崩终极版) ---
        if delta_text.sum() < batch_size:
            # 1. 强制转换为 CPU 的 int64 类型 (避开 Windows Numpy 32位越界坑)
            lens_safe = len_t.clone().cpu().to(torch.int64)
            # 2. 安全钳位，消灭所有长度为 0 的样本
            lens_safe[lens_safe == 0] = 1

            # 3. 直接传 Tensor 进行打包，绝对不要用 .numpy()
            x_text_packed = pack_padded_sequence(x_text, lens_safe, batch_first=True, enforce_sorted=False)
            x_text_feat, _ = self.text_rnn(x_text_packed)
            x_text_feat, _ = pad_packed_sequence(x_text_feat, batch_first=True)
            t_text = x_text_feat.shape[1]
        else:
            # 极限防御：自动读取当前数据集的文本序列最大长度，兼容不同数据集
            t_text = x_text.shape[1] if x_text.dim() > 1 else 32
            x_text_feat = torch.zeros(batch_size, t_text, self.d_hid).to(x_text.device)

        # 概率化软期望填充 (Soft Expected Imputation)
        tau_impute = 0.1
        f_img_list, f_text_list = [], []

        for i in range(batch_size):
            # 处理 Image 缺失
            if delta_img[i] == 1:
                # 提取已有的 Text 特征均值
                f_text_exist = torch.mean(x_text_feat[i], dim=0)
                if self.training and y is not None:
                    hat_f_img = self.global_protos_img[y[i].item()] + self.G_phi(f_text_exist)
                else:
                    sim = F.cosine_similarity(f_text_exist.unsqueeze(0), self.global_protos_text, dim=1)
                    w = F.softmax(sim / tau_impute, dim=0)
                    tilde_G_img = torch.sum(w.unsqueeze(1) * self.global_protos_img, dim=0)
                    hat_f_img = tilde_G_img + self.G_phi(f_text_exist)
                f_img_list.append(hat_f_img)  # [d_hid]
            else:
                f_img_list.append(x_img_feat[i])  # [d_hid]

            # 处理 Text 缺失
            if delta_text[i] == 1:
                f_img_exist = x_img_feat[i]
                if self.training and y is not None:
                    hat_f_text = self.global_protos_text[y[i].item()] + self.G_phi(f_img_exist)
                else:
                    sim = F.cosine_similarity(f_img_exist.unsqueeze(0), self.global_protos_img, dim=1)
                    w = F.softmax(sim / tau_impute, dim=0)
                    tilde_G_text = torch.sum(w.unsqueeze(1) * self.global_protos_text, dim=0)
                    hat_f_text = tilde_G_text + self.G_phi(f_img_exist)
                # 填充时序特征，重复 t_text 次
                f_text_list.append(hat_f_text.unsqueeze(0).repeat(t_text, 1))  # [t_text, d_hid]
            else:
                f_text_list.append(x_text_feat[i])  # [t_text, d_hid]

        f_img_prime = torch.stack(f_img_list, dim=0)  # [B, d_hid]
        f_text_prime = torch.stack(f_text_list, dim=0)  # [B, t_text, d_hid]

        # 拼接：将 Image 特征升维后与 Text 拼接
        x_mm = torch.cat((f_img_prime.unsqueeze(1), f_text_prime), dim=1)

        # 软缩放自注意力
        x_mm_fused = self.fuse_att(x_mm, delta_img, delta_text, t_img, t_text, lambda_val=lambda_val)

        # 兼容原始 classifier 头
        if self.classifier[0].in_features == self.d_hid * 2:
            x_mm_compat = torch.cat((x_mm_fused, x_mm_fused), dim=1)
        else:
            # 有的原型可能已经是 d_hid*6 (多头拼接等)
            x_mm_compat = x_mm_fused.repeat(1, self.classifier[0].in_features // self.d_hid)

        preds = self.classifier(x_mm_compat)
        return preds, x_mm_fused


