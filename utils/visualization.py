"""
可视化模块
"""
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
import io


# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def plot_signals(df, sample_indices=None, title="信号曲线", figsize=(12, 6)):
    """
    绘制光信号和电信号曲线
    
    Args:
        df: DataFrame，包含 time, optical, electrical 列
        sample_indices: list, 要显示的样本索引（如果有 sample_id）
        title: 图表标题
    
    Returns:
        matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    
    if sample_indices is not None and 'sample_id' in df.columns:
        # 绘制指定样本
        for idx in sample_indices:
            sample_data = df[df['sample_id'] == idx]
            axes[0].plot(sample_data['time'], sample_data['optical'], 
                        label=f'Sample {idx}')
            axes[1].plot(sample_data['time'], sample_data['electrical'], 
                        label=f'Sample {idx}')
    else:
        # 绘制全部数据
        axes[0].plot(df['time'], df['optical'], 'b-', label='Optical')
        axes[1].plot(df['time'], df['electrical'], 'r-', label='Electrical')
    
    axes[0].set_ylabel('光信号 (Optical)', fontsize=11)
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('时间 (s)', fontsize=11)
    axes[1].set_ylabel('电信号 (Electrical)', fontsize=11)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


def plot_signals_comparison(df1, df2, label1="原始", label2="预处理后", figsize=(14, 8)):
    """
    对比原始信号和预处理后信号
    
    Returns:
        matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # 原始信号
    axes[0, 0].plot(df1['time'], df1['optical'], 'b-')
    axes[0, 0].set_title(f'{label1} - 光信号', fontsize=11)
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[1, 0].plot(df1['time'], df1['electrical'], 'r-')
    axes[1, 0].set_title(f'{label1} - 电信号', fontsize=11)
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Amplitude')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 预处理后
    axes[0, 1].plot(df2['time'], df2['optical'], 'b-')
    axes[0, 1].set_title(f'{label2} - 光信号', fontsize=11)
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 1].plot(df2['time'], df2['electrical'], 'r-')
    axes[1, 1].set_title(f'{label2} - 电信号', fontsize=11)
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_training_curves(history, figsize=(12, 4)):
    """
    绘制训练曲线
    
    Args:
        history: dict, {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    Returns:
        matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Loss 曲线
    epochs = range(1, len(history['train_loss']) + 1)
    axes[0].plot(epochs, history['train_loss'], 'b-', label='训练 Loss')
    axes[0].plot(epochs, history['val_loss'], 'r-', label='验证 Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('训练与验证 Loss', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy 曲线
    axes[1].plot(epochs, history['train_acc'], 'b-', label='训练准确率')
    axes[1].plot(epochs, history['val_acc'], 'r-', label='验证准确率')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('训练与验证准确率', fontsize=12)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, classes, figsize=(10, 8)):
    """
    绘制混淆矩阵
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        classes: 类别名称列表
    
    Returns:
        matplotlib.figure.Figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel('预测标签', fontsize=12)
    ax.set_ylabel('真实标签', fontsize=12)
    ax.set_title('混淆矩阵', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig


def plot_class_distribution(y, classes, figsize=(10, 5)):
    """
    绘制类别分布
    
    Returns:
        matplotlib.figure.Figure
    """
    unique, counts = np.unique(y, return_counts=True)
    
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar([classes[i] for i in unique], counts, color='steelblue')
    ax.set_xlabel('物体类别', fontsize=11)
    ax.set_ylabel('样本数量', fontsize=11)
    ax.set_title('数据集类别分布', fontsize=14, fontweight='bold')
    
    # 添加数值标签
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(count), ha='center', va='bottom', fontsize=10)
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    return fig


def plot_model_comparison(results_dict, metric='accuracy', figsize=(10, 6)):
    """
    绘制模型对比图
    
    Args:
        results_dict: dict, {'模型名称': {'accuracy': ..., 'precision': ..., ...}}
        metric: 要对比的指标
    
    Returns:
        matplotlib.figure.Figure
    """
    models = list(results_dict.keys())
    values = [results_dict[m].get(metric, 0) for m in models]
    
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(models, values, color=['#3498db', '#e74c3c', '#2ecc71'])
    
    ax.set_xlabel(metric.capitalize(), fontsize=11)
    ax.set_title(f'模型 {metric.capitalize()} 对比', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1.1)
    
    # 添加数值标签
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', ha='left', va='center', fontsize=10)
    
    plt.tight_layout()
    return fig


def plot_prediction_probabilities(probs, classes, figsize=(10, 5)):
    """
    绘制预测概率分布
    
    Returns:
        matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(len(classes))
    colors = plt.cm.RdYlGn(probs)
    bars = ax.bar(x, probs, color=colors)
    
    ax.set_xlabel('物体类别', fontsize=11)
    ax.set_ylabel('预测概率', fontsize=11)
    ax.set_title('预测概率分布', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.set_ylim(0, 1.0)
    
    # 添加数值标签
    for bar, prob in zip(bars, probs):
        if prob > 0.05:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{prob:.2%}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    return fig


def fig_to_image(fig):
    """将 matplotlib figure 转换为 PIL Image"""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    plt.close(fig)
    return buf


if __name__ == "__main__":
    # 测试
    fig = plot_class_distribution([0, 0, 1, 1, 2, 2, 2], ['A', 'B', 'C'])
    print("可视化测试成功")
