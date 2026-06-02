"""
双模态融合 CNN 模型
支持光-电双通道输入和双分支特征提取
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionBlock(nn.Module):
    """Inception 模块"""
    
    def __init__(self, in_channels, n_filters, kernel_sizes=[7, 15, 31]):
        super().__init__()
        
        self.n_filters = n_filters
        
        # 多个并行卷积分支
        self.convs = nn.ModuleList()
        for ks in kernel_sizes:
            padding = ks // 2
            self.convs.append(nn.Sequential(
                nn.Conv1d(in_channels, n_filters, kernel_size=ks, padding=padding, bias=False),
                nn.BatchNorm1d(n_filters),
                nn.ReLU()
            ))
        
        # 池化分支
        self.pool_conv = nn.Sequential(
            nn.MaxPool1d(3, stride=1, padding=1),
            nn.Conv1d(in_channels, n_filters, kernel_size=1, bias=False),
            nn.BatchNorm1d(n_filters),
            nn.ReLU()
        )
        
        # 输出通道数
        self.out_channels = n_filters * (len(kernel_sizes) + 1)
    
    def forward(self, x):
        conv_outs = [conv(x) for conv in self.convs]
        pool_out = self.pool_conv(x)
        conv_outs.append(pool_out)
        
        return torch.cat(conv_outs, dim=1)


class BimodalCNN(nn.Module):
    """
    双模态 CNN（通道级联）
    输入: [batch_size, 2, sequence_length] - 光电双通道
    """
    
    def __init__(self, in_channels=2, num_classes=10, base_filters=32, depth=4, dropout=0.3):
        super().__init__()
        
        # 初始卷积
        self.first_conv = nn.Sequential(
            nn.Conv1d(in_channels, base_filters, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(base_filters),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        # Inception 模块堆叠
        self.inception_blocks = nn.ModuleList()
        current_channels = base_filters
        
        for i in range(depth):
            block = InceptionBlock(current_channels, base_filters * (2 ** min(i, 2)))
            self.inception_blocks.append(block)
            current_channels = block.out_channels
        
        # 全局池化
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(current_channels, num_classes)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # x: [batch_size, 2, sequence_length]
        x = self.first_conv(x)
        
        for block in self.inception_blocks:
            x = block(x)
        
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        
        return x


class BranchBlock(nn.Module):
    """分支特征提取块"""
    
    def __init__(self, in_channels, out_channels, dropout=0.3):
        super().__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv1d(out_channels, out_channels * 2, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(out_channels * 2),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv1d(out_channels * 2, out_channels * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels * 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return x


class DualBranchCNN(nn.Module):
    """
    双分支 CNN（推荐用于光-电双模态）
    光信号和电信号分别通过独立的分支提取特征，然后融合
    
    输入:
        optical: [batch_size, 1, sequence_length]
        electric: [batch_size, 1, sequence_length]
    """
    
    def __init__(self, num_classes=10, base_filters=32, depth=4, dropout=0.3):
        super().__init__()
        
        self.num_classes = num_classes
        
        # 光信号分支
        self.optical_branch = BranchBlock(1, base_filters, dropout)
        
        # 电信号分支
        self.electric_branch = BranchBlock(1, base_filters, dropout)
        
        # 特征融合层
        fusion_channels = base_filters * 2 * 2  # conv3 output channels
        self.fusion = nn.Sequential(
            nn.Linear(fusion_channels * 2, base_filters * 4),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 分类器
        self.classifier = nn.Linear(base_filters * 4, num_classes)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Args:
            x: [batch_size, 2, sequence_length] 光电双通道
        
        Returns:
            logits: [batch_size, num_classes]
        """
        # 分离光信号和电信号
        optical = x[:, 0:1, :]   # [B, 1, T]
        electric = x[:, 1:2, :]  # [B, 1, T]
        
        # 分别提取特征
        opt_feat = self.optical_branch(optical)  # [B, base*4, 1]
        elec_feat = self.electric_branch(electric)  # [B, base*4, 1]
        
        # 展平并拼接
        opt_feat = opt_feat.view(opt_feat.size(0), -1)
        elec_feat = elec_feat.view(elec_feat.size(0), -1)
        fused = torch.cat([opt_feat, elec_feat], dim=1)
        
        # 融合
        fused = self.fusion(fused)
        
        # 分类
        logits = self.classifier(fused)
        
        return logits
    
    def forward_branches(self, optical, electric):
        """
        分别返回两个分支的特征
        
        Args:
            optical: [batch_size, 1, sequence_length]
            electric: [batch_size, 1, sequence_length]
        
        Returns:
            optical_features, electric_features, fused_features
        """
        opt_feat = self.optical_branch(optical)
        elec_feat = self.electric_branch(electric)
        
        opt_feat = opt_feat.view(opt_feat.size(0), -1)
        elec_feat = elec_feat.view(elec_feat.size(0), -1)
        fused = torch.cat([opt_feat, elec_feat], dim=1)
        fused = self.fusion(fused)
        
        return opt_feat, elec_feat, fused


if __name__ == "__main__":
    # 测试双分支模型
    model = DualBranchCNN(num_classes=5, base_filters=32)
    
    # 双通道输入
    x = torch.randn(8, 2, 1024)
    output = model(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 测试单模态模型
    model_single = BimodalCNN(in_channels=1, num_classes=5)
    x_single = torch.randn(8, 1, 1024)
    output_single = model_single(x_single)
    print(f"\n单模态输入形状: {x_single.shape}")
    print(f"单模态输出形状: {output_single.shape}")
