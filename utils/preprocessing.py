"""
数据预处理模块
支持去噪、平滑、归一化、重采样等功能
"""
import numpy as np
from scipy.signal import savgol_filter, medfilt
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import yaml


class SignalPreprocessor:
    """信号预处理器"""
    
    def __init__(self, config=None):
        """
        Args:
            config: dict, 预处理配置
        """
        self.config = config or {}
        
        self.fill_missing = self.config.get('fill_missing', True)
        self.remove_outliers = self.config.get('remove_outliers', True)
        self.outlier_threshold = self.config.get('outlier_std_threshold', 3.0)
        self.smoothing = self.config.get('smoothing', True)
        self.smoothing_window = self.config.get('smoothing_window', 7)
        self.baseline_correction = self.config.get('baseline_correction', True)
        self.normalization = self.config.get('normalization', 'zscore')
        
        # 标准化器
        self.scaler_optical = None
        self.scaler_electric = None
    
    def handle_missing(self, signal):
        """处理缺失值"""
        if np.any(np.isnan(signal)):
            nans = np.isnan(signal)
            x = np.arange(len(signal))
            signal[nans] = np.interp(x[nans], x[~nans], signal[~nans])
        return signal
    
    def remove_outliers_zscore(self, signal):
        """基于 Z-score 去除异常值"""
        mean = np.mean(signal)
        std = np.std(signal)
        lower = mean - self.outlier_threshold * std
        upper = mean + self.outlier_threshold * std
        return np.clip(signal, lower, upper)
    
    def smooth_signal(self, signal):
        """信号平滑"""
        if len(signal) < self.smoothing_window:
            return signal
        return savgol_filter(signal, self.smoothing_window, 3)
    
    def baseline_correct(self, signal):
        """基线校正"""
        return signal - signal[0]
    
    def fit_normalize(self, X_optical, X_electric):
        """
        拟合归一化参数
        
        Args:
            X_optical: shape [N, T]
            X_electric: shape [N, T]
        """
        if self.normalization == 'zscore':
            self.scaler_optical = StandardScaler()
            self.scaler_electric = StandardScaler()
        elif self.normalization == 'minmax':
            self.scaler_optical = MinMaxScaler()
            self.scaler_electric = MinMaxScaler()
        else:
            return  # relative 不需要 scaler
        
        # 处理 1D 数据
        X_opt_flat = X_optical.reshape(X_optical.shape[0], -1)
        X_elec_flat = X_electric.reshape(X_electric.shape[0], -1)
        
        self.scaler_optical.fit(X_opt_flat)
        self.scaler_electric.fit(X_elec_flat)
    
    def transform_normalize(self, X_optical, X_electric):
        """
        应用归一化
        
        Args:
            X_optical: shape [N, T]
            X_electric: shape [N, T]
        
        Returns:
            归一化后的数据
        """
        if self.normalization == 'relative':
            # 相对变化量
            opt_mean = np.mean(X_optical, axis=1, keepdims=True)
            elec_mean = np.mean(X_electric, axis=1, keepdims=True)
            opt_norm = (X_optical - opt_mean) / (opt_mean + 1e-8)
            elec_norm = (X_electric - elec_mean) / (elec_mean + 1e-8)
        else:
            X_opt_flat = X_optical.reshape(X_optical.shape[0], -1)
            X_elec_flat = X_electric.reshape(X_electric.shape[0], -1)
            
            opt_norm = self.scaler_optical.transform(X_opt_flat)
            elec_norm = self.scaler_electric.transform(X_elec_flat)
            
            opt_norm = opt_norm.reshape(X_optical.shape)
            elec_norm = elec_norm.reshape(X_electric.shape)
        
        return opt_norm.astype(np.float32), elec_norm.astype(np.float32)
    
    def fit_transform(self, X_optical, X_electric):
        """拟合并转换"""
        self.fit_normalize(X_optical, X_electric)
        return self.transform_normalize(X_optical, X_electric)
    
    def transform_single(self, optical, electric):
        """
        转换单个样本
        
        Args:
            optical: shape [T]
            electric: shape [T]
        
        Returns:
            处理后的 optical, electric
        """
        # 预处理步骤
        if self.fill_missing:
            optical = self.handle_missing(optical.copy())
            electric = self.handle_missing(electric.copy())
        
        if self.remove_outliers:
            optical = self.remove_outliers_zscore(optical)
            electric = self.remove_outliers_zscore(electric)
        
        if self.smoothing:
            optical = self.smooth_signal(optical)
            electric = self.smooth_signal(electric)
        
        if self.baseline_correction:
            optical = self.baseline_correct(optical)
            electric = self.baseline_correct(electric)
        
        # 归一化
        if self.normalization == 'relative':
            opt_mean = np.mean(optical)
            elec_mean = np.mean(electric)
            optical = (optical - opt_mean) / (opt_mean + 1e-8)
            electric = (electric - elec_mean) / (elec_mean + 1e-8)
        elif self.scaler_optical is not None and self.scaler_electric is not None:
            opt_flat = optical.reshape(1, -1)
            elec_flat = electric.reshape(1, -1)
            optical = self.scaler_optical.transform(opt_flat).flatten()
            electric = self.scaler_electric.transform(elec_flat).flatten()
        else:
            # 如果没有训练过scaler，使用简单的标准化作为后备
            optical = (optical - np.mean(optical)) / (np.std(optical) + 1e-8)
            electric = (electric - np.mean(electric)) / (np.std(electric) + 1e-8)
        
        return optical.astype(np.float32), electric.astype(np.float32)
    
    def preprocess_pipeline(self, signal, is_fit=True):
        """
        完整的预处理流程
        
        Args:
            signal: 输入信号
            is_fit: 是否为拟合模式（训练时为 True）
        
        Returns:
            处理后的信号
        """
        # 1. 处理缺失值
        if self.fill_missing:
            signal = self.handle_missing(signal.copy())
        
        # 2. 去除异常值
        if self.remove_outliers:
            signal = self.remove_outliers_zscore(signal)
        
        # 3. 平滑
        if self.smoothing:
            signal = self.smooth_signal(signal)
        
        # 4. 基线校正
        if self.baseline_correction:
            signal = self.baseline_correct(signal)
        
        return signal


def preprocess_signals(data_dict, config=None, fit=True):
    """
    预处理数据
    
    Args:
        data_dict: prepare_dataset 返回的数据字典
        config: 预处理配置
        fit: 是否拟合归一化参数
    
    Returns:
        处理后的数据字典
    """
    preprocessor = SignalPreprocessor(config)
    
    X_opt = data_dict['X_optical']
    X_elec = data_dict['X_electric']
    
    if fit:
        X_opt_norm, X_elec_norm = preprocessor.fit_transform(X_opt, X_elec)
    else:
        X_opt_norm, X_elec_norm = preprocessor.transform_normalize(X_opt, X_elec)
    
    # 组合双通道
    X_bimodal = np.stack([X_opt_norm, X_elec_norm], axis=1)
    
    return {
        **data_dict,
        'X_optical': X_opt_norm,
        'X_electric': X_elec_norm,
        'X_bimodal': X_bimodal,
        'preprocessor': preprocessor
    }


if __name__ == "__main__":
    import numpy as np
    
    # 测试
    preprocessor = SignalPreprocessor()
    signal = np.random.randn(100)
    signal[10] = np.nan
    processed = preprocessor.preprocess_pipeline(signal)
    print("预处理测试成功")
