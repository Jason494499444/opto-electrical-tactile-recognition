"""
生成示例数据
用于演示软件功能
"""
import numpy as np
import pandas as pd
from pathlib import Path


def generate_sample_data(
    output_path='data/example_data.csv',
    num_objects=5,
    samples_per_object=20,
    points_per_sample=1000,
    time_step=0.01,
    random_seed=42
):
    """
    生成示例数据
    
    Args:
        output_path: 输出文件路径
        num_objects: 物体类别数
        samples_per_object: 每个类别的样本数
        points_per_sample: 每个样本的点数
        time_step: 时间步长
        random_seed: 随机种子
    """
    np.random.seed(random_seed)
    
    # 物体类别
    object_names = ['Apple', 'Orange', 'Cup', 'Bottle', 'Sponge'][:num_objects]
    
    # 每个物体的信号特征
    object_params = {
        'Apple': {
            'optical_mean': 0.8, 'optical_std': 0.15,
            'electric_mean': 1.2, 'electric_std': 0.2,
            'optical_rise': 0.3, 'electric_rise': 0.4
        },
        'Orange': {
            'optical_mean': 0.6, 'optical_std': 0.12,
            'electric_mean': 1.0, 'electric_std': 0.15,
            'optical_rise': 0.25, 'electric_rise': 0.35
        },
        'Cup': {
            'optical_mean': 0.4, 'optical_std': 0.08,
            'electric_mean': 0.8, 'electric_std': 0.1,
            'optical_rise': 0.15, 'electric_rise': 0.2
        },
        'Bottle': {
            'optical_mean': 0.5, 'optical_std': 0.1,
            'electric_mean': 0.9, 'electric_std': 0.12,
            'optical_rise': 0.2, 'electric_rise': 0.25
        },
        'Sponge': {
            'optical_mean': 0.7, 'optical_std': 0.2,
            'electric_mean': 1.5, 'electric_std': 0.3,
            'optical_rise': 0.4, 'electric_rise': 0.5
        }
    }
    
    all_data = []
    sample_id = 0
    
    for obj_name in object_names:
        params = object_params[obj_name]
        
        for i in range(samples_per_object):
            # 时间序列
            t = np.arange(points_per_sample) * time_step
            
            # 生成光信号（带特征的响应曲线）
            optical_base = params['optical_mean'] + np.random.randn() * params['optical_std']
            optical_rise = params['optical_rise'] * (1 + np.random.randn() * 0.2)
            optical = optical_base + optical_rise * (1 - np.exp(-t / (0.5 + np.random.rand())))
            optical_noise = np.random.randn(points_per_sample) * 0.02
            optical = optical + optical_noise
            
            # 生成电信号
            electric_base = params['electric_mean'] + np.random.randn() * params['electric_std']
            electric_rise = params['electric_rise'] * (1 + np.random.randn() * 0.2)
            electric = electric_base + electric_rise * (1 - np.exp(-t / (0.3 + np.random.rand())))
            electric_noise = np.random.randn(points_per_sample) * 0.03
            electric = electric + electric_noise
            
            # 创建 DataFrame
            df_sample = pd.DataFrame({
                'sample_id': sample_id,
                'time': t,
                'optical': optical,
                'electrical': electric,
                'label': obj_name
            })
            
            all_data.append(df_sample)
            sample_id += 1
    
    # 合并所有数据
    df = pd.concat(all_data, ignore_index=True)
    
    # 保存
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"示例数据已生成: {output_path}")
    print(f"  - 物体类别: {object_names}")
    print(f"  - 每类样本数: {samples_per_object}")
    print(f"  - 总样本数: {sample_id}")
    print(f"  - 每样本点数: {points_per_sample}")
    
    return df


def generate_multi_sample_file(
    output_path='data/multi_sample_data.csv',
    num_objects=5,
    samples_per_object=10,
    points_per_sample=500,
    random_seed=42
):
    """
    生成包含多次抓取实验的数据文件
    """
    return generate_sample_data(
        output_path=output_path,
        num_objects=num_objects,
        samples_per_object=samples_per_object,
        points_per_sample=points_per_sample,
        random_seed=random_seed
    )


if __name__ == "__main__":
    # 生成示例数据
    generate_sample_data()
    
    # 生成多样本文件
    generate_multi_sample_file('data/multi_sample_data.csv')
    
    print("\n所有示例数据已生成完成！")
