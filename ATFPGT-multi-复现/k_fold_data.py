import random
import sklearn.metrics as metrics
import numpy as np
import torch
from sklearn.model_selection import KFold
from torch.utils.data import SubsetRandomSampler
from torch_geometric.data import DataLoader

from Dataset import MolNet


def load_fold_data(i, batch, cpus_per_gpu, k, dataset):
    # 直接加载已处理的数据
    data = MolNet(root='./dataset', dataset=dataset)
    
    # 获取数据集中的所有样本索引
    num_samples = len(data)
    indices = list(range(num_samples))
    
    # 检查是否有足够的样本进行k折交叉验证
    if num_samples < k:
        raise ValueError(f"Cannot have number of splits n_splits={k} greater than the number of samples: n_samples={num_samples}.")
    
    # 创建K折交叉验证分割器
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    
    # 获取第i折的训练和验证索引
    all_folds = list(kf.split(indices))
    train_indices, val_indices = all_folds[i]
    
    # 创建子集采样器
    train_sampler = SubsetRandomSampler(train_indices)
    valid_sampler = SubsetRandomSampler(val_indices)

    train_loader = DataLoader(data, batch_size=batch, sampler=train_sampler, pin_memory=True, num_workers=cpus_per_gpu, drop_last=False)
    valid_loader = DataLoader(data, batch_size=batch, sampler=valid_sampler, pin_memory=True, num_workers=cpus_per_gpu, drop_last=False)

    return train_loader, valid_loader


def compute_auc(output, labels):
    # 计算样本权重
    sample_weights = compute_sample_weights(labels)

    # 使用权重计算AUC
    auc = metrics.roc_auc_score(labels, output, sample_weight=sample_weights)

    return auc


def compute_accuracy(output, labels):
    # 计算样本权重
    sample_weights = compute_sample_weights(labels)

    # 计算准确率
    predictions = (output > 0.5).astype(int)
    accuracy = metrics.accuracy_score(labels, predictions, sample_weight=sample_weights)

    return accuracy


def compute_precision_recall(output, labels):
    # 计算样本权重
    sample_weights = compute_sample_weights(labels)

    # 计算精确度和召回率
    predictions = (output > 0.5).astype(int)
    precision = metrics.precision_score(labels, predictions, sample_weight=sample_weights)
    recall = metrics.recall_score(labels, predictions, sample_weight=sample_weights)

    return precision, recall


def compute_sample_weights(labels):
    # 计算样本权重，可以根据样本的标签分布等进行调整
    # 这里简单地示范了一种均衡权重的方法，可根据实际情况进行调整
    num_positive = sum(labels)
    num_negative = len(labels) - num_positive
    weight_positive = num_negative / len(labels)
    weight_negative = num_positive / len(labels)

    sample_weights = [weight_positive if label == 0 else weight_negative for label in labels]

    return sample_weights