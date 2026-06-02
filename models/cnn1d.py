"""
1D-CNN 模型
用于单模态时间序列分类
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN1D(nn.Module):
    """简单1D-CNN模型"""
    
    def __init__(self, in_channels=1, num_classes=10, sequence_length=1024):
        super().__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class UnimodalCNN(nn.Module):
    """
    单模态 CNN 模型
    适用于：仅电信号 或 仅光信号
    """
    
    def __init__(self, in_channels=1, num_classes=10, base_filters=32, depth=4, dropout=0.3):
        super().__init__()
        
        self.in_channels = in_channels
        self.num_classes = num_classes
        
        # 特征提取层
        self.conv_layers = nn.ModuleList()
        current_channels = in_channels
        
        for i in range(depth):
            out_channels = base_filters * (2 ** min(i, 2))  # 逐渐增加通道
            self.conv_layers.append(nn.Sequential(
                nn.Conv1d(current_channels, out_channels, kernel_size=7, padding=3, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.MaxPool1d(2)
            ))
            current_channels = out_channels
        
        # 全局池化
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(current_channels, num_classes)
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # x: [batch_size, 1, sequence_length]
        for conv in self.conv_layers:
            x = conv(x)
        
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        
        return x


if __name__ == "__main__":
    # 测试模型
    model = UnimodalCNN(in_channels=1, num_classes=5)
    x = torch.randn(8, 1, 1024)
    output = model(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
