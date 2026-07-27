import copy
import torch
import torch.nn.functional as F
import math
import warnings

warnings.filterwarnings('ignore')
from fed_multimodal.trainers.fed_avg_trainer import ClientFedAvg
from fed_multimodal.trainers.evaluation import EvalMetric


class ClientFedPRISM(ClientFedAvg):
    """
    FedPRISM (Federated Prototype Imputation and Soft-Masking) 客户端训练器
    专为解决多模态联邦学习中部分模态缺失 (Partial Modality Missing) 场景设计。
    """

    def __init__(
            self,
            args,
            device,
            criterion,
            dataloader,
            model,
            label_dict=None,
            num_class=None,
            current_epoch=0,
            total_epochs=300
    ):
        super().__init__(args, device, criterion, dataloader, model, label_dict, num_class)
        # 接收当前 epoch 用于动态退火计算
        self.current_epoch = current_epoch
        self.total_epochs = total_epochs

    def update_weights(self):
        self.model.train()
        self.eval = EvalMetric(self.multilabel)

        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.args.learning_rate, momentum=0.9,
                                    weight_decay=1e-5)

        local_protos = {c: torch.zeros(self.model.d_hid).to(self.device) for c in range(self.model.num_classes)}
        class_counts = {c: 0 for c in range(self.model.num_classes)}
        ema_momentum = 0.9

        # 【核心更新】S 型爬坡动态退火 lambda
        lambda_max = 0.3
        T_max = max(1, self.total_epochs)
        lambda_val = lambda_max * math.exp(-5 * (1 - self.current_epoch / T_max) ** 2)

        for iter in range(int(self.args.local_epochs)):
            for batch_idx, batch_data in enumerate(self.dataloader):
                if self.args.dataset == 'extrasensory' and batch_idx > 20: continue

                self.model.zero_grad()
                optimizer.zero_grad()

                x_a, x_b, l_a, l_b, y = batch_data
                x_a, x_b, y = x_a.to(self.device), x_b.to(self.device), y.to(self.device)
                l_a, l_b = l_a.to(self.device), l_b.to(self.device)

                # 传入动态 lambda_val
                outputs, x_mm_fused = self.model(
                    x_a.float(), x_b.float(),
                    l_a, l_b, y, lambda_val
                )

                if not self.multilabel:
                    outputs = torch.log_softmax(outputs, dim=1)

                # 1. 任务预测损失
                loss_ce = self.criterion(outputs, y)

                # 全局融合原型提取 (做通用属性映射兼容)
                if hasattr(self.model, "global_protos_acc"):
                    global_protos_Z = self.model.global_protos_acc
                elif hasattr(self.model, "global_protos_img"):
                    global_protos_Z = self.model.global_protos_img

                # 【核心更新】2. 本地-全局原型对齐损失 (Alignment Loss)
                # 向量化快速计算当前 batch 特征与对应全局原型的 MSE
                loss_align = F.mse_loss(x_mm_fused, global_protos_Z[y])

                # 3. 融合特征对比损失 (ProtoNCE Loss)
                loss_contra = 0.0
                tau = 0.1

                for i in range(len(y)):
                    label = y[i].item()

                    if iter == int(self.args.local_epochs) - 1:
                        with torch.no_grad():
                            current_fused_feat = x_mm_fused[i].detach()
                            if class_counts[label] == 0:
                                local_protos[label] = current_fused_feat
                            else:
                                local_protos[label] = ema_momentum * local_protos[label] + (
                                        1 - ema_momentum) * current_fused_feat
                            class_counts[label] += 1

                    sim_pos = F.cosine_similarity(x_mm_fused[i].unsqueeze(0), global_protos_Z[label].unsqueeze(0))
                    sim_all = torch.stack(
                        [F.cosine_similarity(x_mm_fused[i].unsqueeze(0), global_protos_Z[c].unsqueeze(0)) for c in
                         range(self.model.num_classes)])
                    loss_contra += -torch.log(torch.exp(sim_pos / tau) / torch.sum(torch.exp(sim_all / tau)))
                loss_contra /= len(y)

                # 【核心更新】4. 三项联合总损失
                alpha = 0.1
                beta = 0.1
                total_loss = loss_ce + alpha * loss_contra + beta * loss_align

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
                optimizer.step()

                if not self.multilabel:
                    self.eval.append_classification_results(y, outputs, loss_ce)
                else:
                    self.eval.append_multilabel_results(y, outputs, loss_ce)

        valid_local_protos = {}
        for c in range(self.model.num_classes):
            if class_counts[c] > 0:
                valid_local_protos[c] = local_protos[c].cpu()

        if not self.multilabel:
            self.result = self.eval.classification_summary()
        else:
            self.result = self.eval.multilabel_summary()

        self.result['sample'] = len(self.dataloader.dataset)
        self.result['local_protos'] = valid_local_protos