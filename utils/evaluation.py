"""
模型评估模块
"""
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, classification_report, confusion_matrix
)


def evaluate_model(model, data_loader, device='cpu'):
    """
    评估模型
    
    Args:
        model: PyTorch 模型
        data_loader: 数据加载器
        device: 计算设备
    
    Returns:
        dict: 评估指标
    """
    model.eval()
    model.to(device)
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for X, y in data_loader:
            X = X.to(device)
            outputs = model(X)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # 计算指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    # 每个类别的指标
    precision_per_class = precision_score(all_labels, all_preds, average=None, zero_division=0)
    recall_per_class = recall_score(all_labels, all_preds, average=None, zero_division=0)
    f1_per_class = f1_score(all_labels, all_preds, average=None, zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'y_true': all_labels,
        'y_pred': all_preds,
        'probs': all_probs
    }


def get_classification_report(y_true, y_pred, classes):
    """
    生成分类报告
    
    Returns:
        str: 格式化的分类报告
    """
    return classification_report(y_true, y_pred, target_names=classes, zero_division=0)


def compare_models(results_list, classes):
    """
    比较多个模型的评估结果
    
    Args:
        results_list: list of dict, 每个模型的评估结果
        classes: 类别名称列表
    
    Returns:
        dict: 对比结果
    """
    comparison = {
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': []
    }
    
    for result in results_list:
        comparison['accuracy'].append(result['accuracy'])
        comparison['precision'].append(result['precision'])
        comparison['recall'].append(result['recall'])
        comparison['f1'].append(result['f1'])
    
    return comparison


if __name__ == "__main__":
    # 测试
    print("评估模块测试成功")
