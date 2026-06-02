"""
数据加载模块
支持 CSV/Excel 格式，包含 time、optical、electrical、label 列
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader


class TactileDataset(Dataset):
    """触觉传感器数据集"""
    
    def __init__(self, X, y):
        """
        Args:
            X: numpy array, shape [N, 2, T] 或 [N, 1, T]
            y: numpy array, shape [N]
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_data(file_path):
    """
    加载数据文件
    
    Args:
        file_path: str, 文件路径
    
    Returns:
        dict: 包含 DataFrame 和标签编码器
    """
    file_path = Path(file_path)
    
    # 读取文件
    if file_path.suffix.lower() in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path)
    elif file_path.suffix.lower() == '.csv':
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {file_path.suffix}")
    
    # 列名标准化（小写化）并映射
    column_mapping = {}
    for col in df.columns:
        col_lower = col.lower().strip()
        if col_lower in ['time', 't']:
            column_mapping[col] = 'time'
        elif col_lower in ['optical', 'opt']:
            column_mapping[col] = 'optical'
        elif col_lower in ['electrical', 'elec']:
            column_mapping[col] = 'electrical'
        elif col_lower in ['label', 'class', 'category', 'type']:
            column_mapping[col] = 'label'
        elif col_lower == 'sample_id':
            column_mapping[col] = 'sample_id'
    
    df = df.rename(columns=column_mapping)
    
    # 检查必要列
    required_columns = ['time', 'optical', 'electrical']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        raise ValueError(f"缺少必要列: {missing_columns}，当前列: {list(df.columns)}")
    
    # 如果没有 label 列，返回特殊标记让调用者处理
    if 'label' not in df.columns:
        label_encoder = LabelEncoder()
        # 返回一个默认的 label_encoder 和 num_classes = 0
        return {
            'df': df,
            'label_encoder': label_encoder,
            'has_sample_id': 'sample_id' in df.columns,
            'num_classes': 0,
            'classes': [],
            'has_label': False
        }
    
    # 标签编码
    label_encoder = LabelEncoder()
    df['label_encoded'] = label_encoder.fit_transform(df['label'])
    
    # 如果有 sample_id 列，按样本分组
    has_sample_id = 'sample_id' in df.columns
    
    return {
        'df': df,
        'label_encoder': label_encoder,
        'has_sample_id': has_sample_id,
        'num_classes': len(label_encoder.classes_),
        'classes': list(label_encoder.classes_),
        'has_label': True
    }


def prepare_dataset(df, sequence_length=1024, has_sample_id=False,
                    train_ratio=0.7, val_ratio=0.1, test_ratio=0.2,
                    random_seed=42, samples_per_label=20):
    """
    准备数据集
    
    Args:
        df: DataFrame, 包含 time、optical、electrical、label 列
        sequence_length: int, 重采样长度
        has_sample_id: bool, 是否有 sample_id 列
        train_ratio, val_ratio, test_ratio: 数据划分比例
        samples_per_label: 每个类别生成的样本数（当整体作为一个样本时使用）
    
    Returns:
        dict: 包含训练集、验证集、测试集和标签编码器
    """
    np.random.seed(random_seed)
    
    # 确保必要的列存在
    if 'label' not in df.columns:
        df['label'] = 'unknown'
    if 'label_encoded' not in df.columns:
        le = LabelEncoder()
        df['label_encoded'] = le.fit_transform(df['label'])
    
    # 按 sample_id 分组
    if has_sample_id and 'sample_id' in df.columns:
        samples = []
        for sample_id, group in df.groupby('sample_id'):
            sample = {
                'sample_id': sample_id,
                'time': group['time'].values,
                'optical': group['optical'].values,
                'electrical': group['electrical'].values,
                'label': group['label'].iloc[0],
                'label_encoded': group['label_encoded'].iloc[0]
            }
            samples.append(sample)
    else:
        # 将数据按固定窗口切分为多个样本
        step = max(sequence_length // 2, 1)  # 50% 重叠
        label = df['label'].iloc[0]
        label_encoded = df['label_encoded'].iloc[0]
        
        samples = []
        total_len = len(df)
        
        # 按标签分组处理
        for label_val in df['label'].unique():
            label_df = df[df['label'] == label_val]
            data_len = len(label_df)
            
            if data_len >= sequence_length:
                # 数据足够长，按窗口切分
                for start in range(0, data_len - sequence_length + 1, step):
                    end = start + sequence_length
                    group = label_df.iloc[start:end]
                    samples.append({
                        'sample_id': len(samples),
                        'time': group['time'].values,
                        'optical': group['optical'].values,
                        'electrical': group['electrical'].values,
                        'label': label_val,
                        'label_encoded': group['label_encoded'].iloc[0]
                    })
            else:
                # 数据太短，添加 padding 或跳过
                if data_len > sequence_length // 4:  # 至少要有 25%
                    samples.append({
                        'sample_id': len(samples),
                        'time': label_df['time'].values,
                        'optical': label_df['optical'].values,
                        'electrical': label_df['electrical'].values,
                        'label': label_val,
                        'label_encoded': group['label_encoded'].iloc[0]
                    })
    
    if len(samples) == 0:
        raise ValueError(f"数据量太少，无法生成有效样本（需要至少 {sequence_length // 4} 个数据点）")
    
    # 重采样函数
    def resample(signal, target_length):
        if len(signal) == target_length:
            return signal
        x_old = np.linspace(0, 1, len(signal))
        x_new = np.linspace(0, 1, target_length)
        return np.interp(x_new, x_old, signal).astype(np.float32)
    
    # 处理每个样本
    X_optical = []
    X_electric = []
    y = []
    
    for sample in samples:
        opt = resample(sample['optical'], sequence_length)
        elec = resample(sample['electrical'], sequence_length)
        
        X_optical.append(opt)
        X_electric.append(elec)
        y.append(sample['label_encoded'])
    
    X_optical = np.array(X_optical, dtype=np.float32)
    X_electric = np.array(X_electric, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    
    # 确保每个类别至少有一定数量的样本
    unique_labels, counts = np.unique(y, return_counts=True)
    for label, count in zip(unique_labels, counts):
        if count < 2:
            raise ValueError(f"类别 '{label}' 的样本数不足（需要至少 2 个样本进行训练和测试）")
    
    # 划分数据集
    indices = np.arange(len(samples))
    
    # 确保训练集至少有 1 个样本
    min_train_samples = max(1, int(len(indices) * train_ratio))
    train_size = min_train_samples if len(indices) > 1 else len(indices)
    
    # 剩余样本分配给验证集和测试集
    remaining = len(indices) - train_size
    val_size = max(0, int(remaining * val_ratio / (val_ratio + test_ratio))) if remaining > 0 else 0
    
    train_idx = indices[:train_size]
    val_idx = indices[train_size:train_size + val_size]
    test_idx = indices[train_size + val_size:]
    
    # 如果测试集为空，将一些训练样本移到测试集
    if len(test_idx) == 0 and len(train_idx) > 2:
        test_idx = train_idx[-1:]
        train_idx = train_idx[:-1]
    
    # 如果验证集为空，从训练集分一些
    if len(val_idx) == 0 and len(train_idx) > 2:
        val_idx = train_idx[-1:]
        train_idx = train_idx[:-1]
    
    # 组合双通道数据
    X_bimodal = np.stack([X_optical, X_electric], axis=1)  # [N, 2, T]
    
    result = {
        'X_optical': X_optical,  # [N, T]
        'X_electric': X_electric,  # [N, T]
        'X_bimodal': X_bimodal,  # [N, 2, T]
        'y': y,
        'train_idx': train_idx,
        'val_idx': val_idx,
        'test_idx': test_idx,
        'samples': samples
    }
    
    return result


def get_dataloaders(dataset_dict, mode='bimodal', batch_size=32):
    """
    获取 DataLoader
    
    Args:
        dataset_dict: prepare_dataset 返回的字典
        mode: 'bimodal', 'unimodal_optical', 'unimodal_electrical'
        batch_size: batch 大小
    
    Returns:
        dict: train_loader, val_loader, test_loader
    """
    idx_train = dataset_dict['train_idx']
    idx_val = dataset_dict['val_idx']
    idx_test = dataset_dict['test_idx']
    
    if mode == 'bimodal':
        X = dataset_dict['X_bimodal']
    elif mode == 'unimodal_optical':
        X = dataset_dict['X_optical'][:, np.newaxis, :]  # [N, 1, T]
    else:  # unimodal_electrical
        X = dataset_dict['X_electric'][:, np.newaxis, :]  # [N, 1, T]
    
    y = dataset_dict['y']
    
    train_dataset = TactileDataset(X[idx_train], y[idx_train])
    val_dataset = TactileDataset(X[idx_val], y[idx_val])
    test_dataset = TactileDataset(X[idx_test], y[idx_test])
    
    return {
        'train_loader': DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        'val_loader': DataLoader(val_dataset, batch_size=batch_size, shuffle=False),
        'test_loader': DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    }


if __name__ == "__main__":
    # 测试
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
