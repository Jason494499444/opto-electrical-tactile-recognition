# 光-电双模态物体识别系统
# Opto-Electrical Bimodal Object Recognition System

基于柔性传感器光-电双模态信号融合的物体识别软件

## 功能特点

- 支持 CSV/Excel 数据导入
- 光信号、电信号可视化
- 数据预处理（去噪、归一化、重采样）
- 单模态（仅电信号/仅光信号）和双模态融合识别
- 多种模型支持（1D-CNN、ResNet1D、双分支CNN）
- 完整的训练、评估和预测流程
- 混淆矩阵、分类报告等评估指标

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
cd opto_electrical_recognition
streamlit run app.py
```

## 项目结构

```
opto_electrical_recognition/
├── app.py                 # Streamlit 主应用
├── generate_sample_data.py # 生成示例数据
├── config.yaml            # 配置文件
├── utils/                 # 工具模块
├── models/                # 模型定义
└── pages/                # Streamlit 页面
```

## 使用流程

1. **数据导入**: 上传包含 time、optical、electrical、label 列的数据文件
2. **数据可视化**: 查看光/电信号曲线
3. **数据预处理**: 去噪、归一化、重采样
4. **模型训练**: 选择模式（电信号/光信号/双模态）并训练
5. **模型评估**: 查看准确率、混淆矩阵等
6. **预测**: 加载模型，对新数据进行预测
