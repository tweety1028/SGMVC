import torch
import torch.nn as nn
import math
import sys
import torch.nn.functional as F
EPS = sys.float_info.epsilon

def target_l2(q):
    return ((q ** 2).t() / (q ** 2).sum(1)).t()
class Loss(nn.Module):
    def __init__(self, batch_size, class_num, temperature_f, temperature_l, device):
        super(Loss, self).__init__()
        self.batch_size = batch_size
        self.class_num = class_num
        self.temperature_f = temperature_f
        self.temperature_l = temperature_l
        self.device = device

        self.mask = self.mask_correlated_samples(batch_size)
        self.similarity = nn.CosineSimilarity(dim=2)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")

    def mask_correlated_samples(self, N):
        mask = torch.ones((N, N))
        mask = mask.fill_diagonal_(0)
        for i in range(N//2):
            mask[i, N//2 + i] = 0
            mask[N//2 + i, i] = 0
        mask = mask.bool()
        return mask

    def forward_feature(self, h_i, h_j, y):
        n = len(h_i)
        N = 2 * n     #定义正负样本总数为batch size的2倍
        h = torch.cat((h_i, h_j), dim=0)        #拼接两个batch的特征表示

        y = y.fill_diagonal_(0)
        y = y.repeat(2, 2).bool()
        sim = torch.matmul(h, h.T) / self.temperature_f     #计算特征表示的余弦相似度矩阵
        sim_i_j = torch.diag(sim, n)          #提取对角线上batch_size长度的正样本相似度
        sim_j_i = torch.diag(sim, -n)
        extracted_elements = y * sim
        extracted_elements_column = extracted_elements[extracted_elements != 0]
        num = extracted_elements_column.size(0)
        posnum = num + N
        positive_samples = torch.cat((sim_i_j, sim_j_i, extracted_elements_column), dim=0).reshape(posnum, 1)       #拼接正样本,reshape成列向量

        negf = ~y
        mask = self.mask_correlated_samples(N).to(y.device)      #生成遮盖已有正样本的mask
        finallmask = mask & negf

        negative_samples = sim * finallmask    #采样负样本,reshape成矩阵
        non_zero_indices = extracted_elements.nonzero()
        non_zero_row_indices = non_zero_indices[:, 0]
        selected_rows = negative_samples[non_zero_row_indices, :]
        allnegative_samples = torch.cat((negative_samples, selected_rows), dim=0)
        labels = torch.zeros(posnum).to(positive_samples.device).long()              #构造标签,正样本标签为1
        logits = torch.cat((positive_samples, allnegative_samples), dim=1)             #拼接正负样本为二分类
        loss = self.criterion(logits, labels)           #计算二分类交叉熵
        loss /= N
        return loss

    def forward_feature2(self, h_i, h_j):
        n = len(h_i)
        N = 2 * n
        h = torch.cat((h_i, h_j), dim=0)

        sim = torch.matmul(h, h.T) / self.temperature_f
        sim_i_j = torch.diag(sim, n)
        sim_j_i = torch.diag(sim, -n)

        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        mask = self.mask_correlated_samples(N)
        negative_samples = sim[mask].reshape(N, -1)

        labels = torch.zeros(N).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N
        return loss
