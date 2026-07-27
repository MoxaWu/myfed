import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import warnings
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

warnings.filterwarnings('ignore')
from fed_multimodal.trainers.fed_avg_trainer import ClientFedAvg
from fed_multimodal.trainers.evaluation import EvalMetric


# ==========================================
# 1. PmcmFL 核心模型：原型硬掩码替换 (Prototype Mask)
# ==========================================
class PmcmFLClassifier(nn.Module):
    """
    IEEE TNNLS 2026: PmcmFL (Prototype Mask and Contrast for Multimodal FL)
    """

    def __init__(self, base_model, num_classes, d_hid=64, en_att=False, att_name=''):
        super().__init__()
        # 复用基础模型结构
        self.img_proj = base_model.img_proj
        self.text_rnn = base_model.text_rnn
        self.classifier = base_model.classifier

        self.en_att = en_att
        self.att_name = att_name
        if self.en_att and hasattr(base_model, 'fuse_att'):
            self.fuse_att = base_model.fuse_att

        self.num_classes = num_classes
        self.d_hid = d_hid

        # PmcmFL 维护三种全局原型 (Image, Text, Fused)
        self.register_buffer("global_protos_img", torch.zeros(num_classes, d_hid))
        self.register_buffer("global_protos_text", torch.zeros(num_classes, d_hid))

        # 修复维度 mismatch 错误：
        # 融合原型的维度必须和分类头 classifier 期望的输入维度完全一致（如 d_hid*2=128）
        self.register_buffer("global_protos_fused", torch.zeros(num_classes, self.classifier[0].in_features))

    def forward(self, x_img, x_text, len_i, len_t, y=None):
        batch_size = x_img.shape[0]
        delta_img = (len_i == 0).float()
        delta_text = (len_t == 0).float()

        # -------------------------------------------
        # 1. 独立模态特征提取
        # -------------------------------------------
        x_img_raw = self.img_proj(x_img[:, 0, :])  # [B, d_hid]
        t_img = 1

        # Text RNN 提取 (带防崩保护)
        lens_safe = len_t.clone().cpu().to(torch.int64)
        lens_safe[lens_safe == 0] = 1
        x_text_packed = pack_padded_sequence(x_text, lens_safe, batch_first=True, enforce_sorted=False)
        x_text_raw, _ = self.text_rnn(x_text_packed)
        x_text_raw, _ = pad_packed_sequence(x_text_raw, batch_first=True)  # [B, t_text, d_hid]
        t_text = x_text_raw.shape[1]

        # -------------------------------------------
        # 2. PmcmFL 核心：Prototype Masking (Eq. 5, 6, 7)
        # -------------------------------------------
        f_img_list, f_text_list = [], []

        for i in range(batch_size):
            # 处理 Image 缺失
            if delta_img[i] == 1:
                if self.training and y is not None:
                    # 训练阶段：直接使用 ground truth 对应的 Image 原型
                    hat_f_img = self.global_protos_img[y[i].item()]
                else:
                    # 推理阶段 (Eq. 7)：利用存在的 Text 寻找最匹配的 Text 原型类别 c*
                    f_text_exist = torch.mean(x_text_raw[i], dim=0)
                    sim = F.cosine_similarity(f_text_exist.unsqueeze(0), self.global_protos_text, dim=1)
                    c_star = torch.argmax(sim).item()  # L2 / Cosine matching
                    hat_f_img = self.global_protos_img[c_star]  # 用该类的 Image 原型填补
                f_img_list.append(hat_f_img)
            else:
                f_img_list.append(x_img_raw[i])

            # 处理 Text 缺失
            if delta_text[i] == 1:
                if self.training and y is not None:
                    # 训练阶段：直接使用 ground truth 对应的 Text 原型
                    hat_f_text = self.global_protos_text[y[i].item()]
                else:
                    # 推理阶段 (Eq. 7)：利用存在的 Image 寻找最匹配的 Image 原型类别 c*
                    f_img_exist = x_img_raw[i]
                    sim = F.cosine_similarity(f_img_exist.unsqueeze(0), self.global_protos_img, dim=1)
                    c_star = torch.argmax(sim).item()
                    hat_f_text = self.global_protos_text[c_star]
                # 文本是序列，需要将单一原型 copy 出时间维度
                f_text_list.append(hat_f_text.unsqueeze(0).repeat(t_text, 1))
            else:
                f_text_list.append(x_text_raw[i])

        x_img_masked = torch.stack(f_img_list, dim=0)  # [B, d_hid]
        x_text_masked = torch.stack(f_text_list, dim=0)  # [B, t_text, d_hid]

        # -------------------------------------------
        # 3. 融合与分类 (Fusion & Task Head)
        # -------------------------------------------
        if self.en_att and self.att_name == "fuse_base":
            x_mm = torch.cat((x_img_masked.unsqueeze(dim=1), x_text_masked), dim=1)
            # 这里的 1 代表使用真实的掩码输入 self.fuse_att
            x_mm_fused = self.fuse_att(x_mm, len_i, len_t, 1)
        else:
            x_text_pooled = torch.mean(x_text_masked, axis=1)
            x_mm_fused = torch.cat((x_img_masked, x_text_pooled), dim=1)

        preds = self.classifier(x_mm_fused)

        # 返回未融合的原生特征以供客户端计算本地原型
        x_text_pooled_raw = torch.mean(x_text_raw, axis=1)
        return preds, x_mm_fused, x_img_raw, x_text_pooled_raw


# ==========================================
# 2. PmcmFL 训练器：InfoNCE 对比损失与三类原型提取
# ==========================================
class ClientPmcmFL(ClientFedAvg):
    def __init__(self, args, device, criterion, dataloader, model, label_dict=None, num_class=None):
        super().__init__(args, device, criterion, dataloader, model, label_dict, num_class)
        self.gamma = 0.1  # PmcmFL 论文中的 L_contr 权重超参
        self.tau = 0.1  # InfoNCE 温度参数

    def update_weights(self):
        self.model.train()
        self.eval = EvalMetric(self.multilabel)

        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.args.learning_rate, momentum=0.9,
                                    weight_decay=1e-5)

        # PmcmFL 需要在本地维护三种类型的原型 (Eq. 1, 2, 3)
        local_protos_img = {c: torch.zeros(self.model.d_hid).to(self.device) for c in range(self.model.num_classes)}
        local_protos_text = {c: torch.zeros(self.model.d_hid).to(self.device) for c in range(self.model.num_classes)}
        local_protos_fused = {c: torch.zeros(self.model.classifier[0].in_features).to(self.device) for c in
                              range(self.model.num_classes)}
        class_counts = {c: 0 for c in range(self.model.num_classes)}

        for iter in range(int(self.args.local_epochs)):
            for batch_idx, batch_data in enumerate(self.dataloader):
                self.model.zero_grad()
                optimizer.zero_grad()

                x_a, x_b, l_a, l_b, y = batch_data
                x_a, x_b, y = x_a.to(self.device), x_b.to(self.device), y.to(self.device)
                l_a, l_b = l_a.to(self.device), l_b.to(self.device)

                # 修复参数名不匹配: 用 len_i 和 len_t 代替 l_a 和 l_b
                outputs, x_mm_fused, x_img_raw, x_text_raw = self.model(
                    x_img=x_a.float(), x_text=x_b.float(), len_i=l_a, len_t=l_b, y=y
                )

                if not self.multilabel:
                    outputs = torch.log_softmax(outputs, dim=1)

                # 1. 任务损失 L_task
                loss_task = self.criterion(outputs, y)

                # 2. 原型对比损失 L_contr (Eq. 8, InfoNCE on fused representations)
                loss_contr = 0.0
                global_protos_F = self.model.global_protos_fused

                for i in range(len(y)):
                    label = y[i].item()

                    # 仅在最后一个 Epoch 计算本地原型质心
                    if iter == int(self.args.local_epochs) - 1:
                        with torch.no_grad():
                            # 累加求质心 (避免缺失模态引入全 0 噪声)
                            if l_a[i] > 0:
                                local_protos_img[label] += x_img_raw[i].detach()
                            if l_b[i] > 0:
                                local_protos_text[label] += x_text_raw[i].detach()

                            local_protos_fused[label] += x_mm_fused[i].detach()
                            class_counts[label] += 1

                    # InfoNCE 分子 (与同类全局融合原型)
                    sim_pos = F.cosine_similarity(x_mm_fused[i].unsqueeze(0), global_protos_F[label].unsqueeze(0))
                    # InfoNCE 分母 (与所有类全局融合原型)
                    sim_all = torch.stack(
                        [F.cosine_similarity(x_mm_fused[i].unsqueeze(0), global_protos_F[c].unsqueeze(0)) for c in
                         range(self.model.num_classes)])

                    loss_contr += -torch.log(torch.exp(sim_pos / self.tau) / torch.sum(torch.exp(sim_all / self.tau)))

                loss_contr /= len(y)

                # 3. 总损失
                total_loss = loss_task + self.gamma * loss_contr
                total_loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
                optimizer.step()

                if not self.multilabel:
                    self.eval.append_classification_results(y, outputs, loss_task)
                else:
                    self.eval.append_multilabel_results(y, outputs, loss_task)

        # 求平均得到真实的 Class Centroids
        valid_local_protos = {'img': {}, 'text': {}, 'fused': {}}
        for c in range(self.model.num_classes):
            if class_counts[c] > 0:
                valid_local_protos['img'][c] = (local_protos_img[c] / class_counts[c]).cpu()
                valid_local_protos['text'][c] = (local_protos_text[c] / class_counts[c]).cpu()
                valid_local_protos['fused'][c] = (local_protos_fused[c] / class_counts[c]).cpu()

        if not self.multilabel:
            self.result = self.eval.classification_summary()
        else:
            self.result = self.eval.multilabel_summary()

        self.result['sample'] = len(self.dataloader.dataset)
        # 上传三种类型的原型
        self.result['local_protos'] = valid_local_protos