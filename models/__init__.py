"""
模型定义模块
"""
from .cnn1d import SimpleCNN1D, UnimodalCNN
from .bimodal_cnn import BimodalCNN, DualBranchCNN
from .resnet1d import ResNet1D

__all__ = [
    'SimpleCNN1D',
    'UnimodalCNN',
    'BimodalCNN',
    'DualBranchCNN',
    'ResNet1D'
]


def create_model(model_type, num_classes, config=None):
    """
    创建模型
    
    Args:
        model_type: str, 模型类型
        num_classes: int, 类别数
        config: dict, 模型配置
    
    Returns:
        torch.nn.Module
    """
    config = config or {}
    
    if model_type in ['unimodal_cnn', 'unimodal_electrical', 'unimodal_optical']:
        return UnimodalCNN(
            in_channels=config.get('in_channels', 1),
            num_classes=num_classes,
            base_filters=config.get('base_filters', 32),
            depth=config.get('depth', 4),
            dropout=config.get('dropout', 0.3)
        )
    elif model_type in ['bimodal_cnn', 'dual_branch_cnn']:
        return BimodalCNN(
            in_channels=config.get('in_channels', 2),
            num_classes=num_classes,
            base_filters=config.get('base_filters', 32),
            depth=config.get('depth', 4),
            dropout=config.get('dropout', 0.3)
        )
    elif model_type == 'resnet1d':
        return ResNet1D(
            in_channels=config.get('in_channels', 2),
            num_classes=num_classes,
            base_filters=config.get('base_filters', 64),
            dropout=config.get('dropout', 0.3)
        )
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
