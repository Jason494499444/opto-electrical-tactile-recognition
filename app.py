"""
光-电双模态物体识别系统
Streamlit 主应用

运行方式:
    streamlit run app.py
"""
import streamlit as st
import sys
from pathlib import Path
import matplotlib.pyplot as plt

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
import pandas as pd
import yaml
import pickle
import io
from datetime import datetime

from utils.data_loader import load_data, prepare_dataset, get_dataloaders
from utils.preprocessing import SignalPreprocessor
from utils.visualization import (
    plot_signals, plot_training_curves, plot_confusion_matrix,
    plot_class_distribution, plot_model_comparison, plot_prediction_probabilities,
    fig_to_image
)
from utils.evaluation import evaluate_model, get_classification_report
from models import create_model

# 页面配置
st.set_page_config(
    page_title="光-电双模态物体识别系统",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 标题
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E86AB;
        text-align: center;
        padding: 1rem;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-title">🔬 光-电双模态物体识别系统</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">基于柔性传感器光-电双模态信号融合的物体识别</p>', unsafe_allow_html=True)


def load_config():
    """加载配置"""
    config_path = Path(__file__).parent / 'config.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def init_session_state():
    """初始化会话状态"""
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False
    if 'preprocessor' not in st.session_state:
        st.session_state.preprocessor = None
    if 'classes' not in st.session_state:
        st.session_state.classes = []
    if 'training_history' not in st.session_state:
        st.session_state.training_history = None
    if 'eval_results' not in st.session_state:
        st.session_state.eval_results = None


def main():
    init_session_state()
    config = load_config()
    
    # 侧边栏导航
    st.sidebar.title("📋 功能导航")
    page = st.sidebar.radio(
        "选择功能",
        ["🏠 首页", "📁 数据导入", "📊 数据可视化", "⚙️ 数据预处理", 
         "🧠 模型训练", "📈 模型评估", "🔮 预测", "📖 使用说明"],
        index=0
    )
    
    if page == "🏠 首页":
        show_home_page()
    elif page == "📁 数据导入":
        show_data_import_page()
    elif page == "📊 数据可视化":
        show_visualization_page()
    elif page == "⚙️ 数据预处理":
        show_preprocessing_page()
    elif page == "🧠 模型训练":
        show_training_page()
    elif page == "📈 模型评估":
        show_evaluation_page()
    elif page == "🔮 预测":
        show_prediction_page()
    elif page == "📖 使用说明":
        show_help_page()


def show_home_page():
    """首页"""
    st.header("欢迎使用光-电双模态物体识别系统")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🎯 软件功能")
        st.markdown("""
        - **数据导入**: 支持 CSV/Excel 格式的光电信号数据
        - **数据可视化**: 查看光信号、电信号曲线
        - **数据预处理**: 去噪、平滑、归一化、重采样
        - **模型训练**: 支持三种模式
            - 仅电信号（单模态 baseline）
            - 仅光信号（单模态对比）
            - 光-电双模态融合识别
        - **模型评估**: 准确率、混淆矩阵、分类报告
        - **预测**: 加载新数据进行物体识别
        """)
    
    with col2:
        st.subheader("🚀 快速开始")
        st.markdown("""
        1. **准备数据**: 确保数据包含 `time`, `optical`, `electrical`, `label` 列
        2. **导入数据**: 点击左侧「数据导入」上传文件
        3. **预处理**: 在「数据预处理」页面设置参数并执行
        4. **训练模型**: 选择模式并训练
        5. **评估与预测**: 查看结果或对新数据预测
        """)
    
    st.subheader("📁 数据格式要求")
    st.code("""
    # CSV 格式示例
    time, optical, electrical, label
    0.00, 0.812, 1.236, apple
    0.01, 0.815, 1.240, apple
    ...
    
    # 或包含 sample_id
    sample_id, time, optical, electrical, label
    1, 0.00, 0.812, 1.236, apple
    1, 0.01, 0.815, 1.240, apple
    2, 0.00, 0.756, 1.189, orange
    ...
    """)
    
    # 检查是否有数据
    if not st.session_state.data_loaded:
        st.warning("⚠️ 请先在「数据导入」页面导入数据")
    else:
        st.success(f"✅ 数据已加载: {len(st.session_state.data['df'])} 条记录")


def show_data_import_page():
    """数据导入页面"""
    st.header("📁 数据导入")
    
    uploaded_file = st.file_uploader(
        "选择 CSV 或 Excel 文件",
        type=['csv', 'xlsx', 'xls'],
        help="支持 CSV 或 Excel 格式，需包含 time, optical, electrical, label 列"
    )
    
    if uploaded_file is not None:
        try:
            # 读取文件
            if uploaded_file.name.endswith('.xlsx') or uploaded_file.name.endswith('.xls'):
                df = pd.read_excel(uploaded_file)
            else:
                df = pd.read_csv(uploaded_file)
            
            st.success(f"✅ 文件读取成功: {uploaded_file.name}")
            
            # 显示数据预览
            st.subheader("📋 数据预览")
            st.dataframe(df.head(10))
            
            # 数据信息
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("总行数", len(df))
            with col2:
                st.metric("总列数", len(df.columns))
            with col3:
                if 'label' in df.columns:
                    st.metric("物体类别", df['label'].nunique())
            
            # 检查必要列
            st.subheader("🔍 列检查")
            required_cols = ['time', 'optical', 'electrical', 'label']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                st.error(f"❌ 缺少必要列: {missing_cols}")
            else:
                st.success("✅ 所有必要列都存在")
                
                # 标签分布
                st.subheader("📊 标签分布")
                label_counts = df['label'].value_counts()
                st.bar_chart(label_counts)
                
                # 保存到会话状态
                if st.button("✅ 确认导入数据"):
                    st.session_state.data = {'df': df}
                    st.session_state.data_loaded = True
                    st.session_state.classes = list(df['label'].unique())
                    st.success("数据已保存到会话！")
                    st.rerun()
        
        except Exception as e:
            st.error(f"❌ 文件读取失败: {str(e)}")
    
    # 使用示例数据
    st.divider()
    st.subheader("📌 使用示例数据")
    if st.button("🎲 生成示例数据"):
        with st.spinner("正在生成示例数据..."):
            from generate_sample_data import generate_sample_data
            
            output_path = Path(__file__).parent / 'data' / 'example_data.csv'
            generate_sample_data(str(output_path), num_objects=5, samples_per_object=20)
            
            df = pd.read_csv(output_path)
            st.session_state.data = {'df': df}
            st.session_state.data_loaded = True
            st.session_state.classes = list(df['label'].unique())
            st.success(f"✅ 示例数据已生成并导入！共 {len(df)} 条记录")
            st.rerun()


def show_visualization_page():
    """数据可视化页面"""
    st.header("📊 数据可视化")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ 请先导入数据")
        return
    
    df = st.session_state.data['df']
    
    # 选择样本
    if 'sample_id' in df.columns:
        sample_ids = st.selectbox("选择样本 ID", df['sample_id'].unique())
        df_plot = df[df['sample_id'] == sample_ids]
        title = f"样本 {sample_ids} - {df_plot['label'].iloc[0]}"
    else:
        df_plot = df
        title = f"数据可视化"
    
    # 选择显示模式
    viz_mode = st.radio("显示模式", ["光信号", "电信号", "双信号对比"], horizontal=True)
    
    if viz_mode == "光信号":
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(df_plot['time'], df_plot['optical'], 'b-', linewidth=1)
        ax.set_xlabel('时间 (s)')
        ax.set_ylabel('光信号')
        ax.set_title(f'光信号曲线 - {title}')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    elif viz_mode == "电信号":
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(df_plot['time'], df_plot['electrical'], 'r-', linewidth=1)
        ax.set_xlabel('时间 (s)')
        ax.set_ylabel('电信号')
        ax.set_title(f'电信号曲线 - {title}')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    else:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        
        ax1.plot(df_plot['time'], df_plot['optical'], 'b-', linewidth=1)
        ax1.set_ylabel('光信号')
        ax1.grid(True, alpha=0.3)
        ax1.set_title(f'光电信号对比 - {title}')
        
        ax2.plot(df_plot['time'], df_plot['electrical'], 'r-', linewidth=1)
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('电信号')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    # 类别分布
    st.subheader("📊 类别分布")
    label_counts = df['label'].value_counts()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(label_counts.index, label_counts.values, color='steelblue')
    ax.set_xlabel('物体类别')
    ax.set_ylabel('样本数量')
    ax.set_title('数据集类别分布')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    st.pyplot(fig)


def show_preprocessing_page():
    """数据预处理页面"""
    st.header("⚙️ 数据预处理")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ 请先导入数据")
        return
    
    # 预处理参数
    st.subheader("🔧 预处理参数")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.checkbox("处理缺失值", value=True, disabled=True)
        remove_outliers = st.checkbox("去除异常值", value=True)
        outlier_threshold = st.slider("异常值阈值 (σ)", 2.0, 5.0, 3.0) if remove_outliers else 3.0
    
    with col2:
        smoothing = st.checkbox("信号平滑", value=True)
        smoothing_window = st.slider("平滑窗口", 3, 15, 7) if smoothing else 7
        baseline_correct = st.checkbox("基线校正", value=True)
    
    st.divider()
    
    # 归一化参数
    st.subheader("📏 归一化设置")
    norm_method = st.selectbox(
        "归一化方法",
        ["zscore", "minmax", "relative"],
        format_func=lambda x: {"zscore": "Z-Score 标准化", "minmax": "Min-Max 归一化", "relative": "相对变化量"}[x]
    )
    
    # 重采样
    st.subheader("⏱️ 重采样设置")
    sequence_length = st.number_input("序列长度", 256, 2048, 1024, step=128)
    
    # 数据划分
    st.subheader("📂 数据划分")
    col1, col2, col3 = st.columns(3)
    with col1:
        train_ratio = st.slider("训练集比例", 0.5, 0.9, 0.7)
    with col2:
        val_ratio = st.slider("验证集比例", 0.05, 0.3, 0.1)
    with col3:
        st.text(f"测试集比例: {1-train_ratio-val_ratio:.0%}")
    
    # 执行预处理
    if st.button("🚀 执行预处理", type="primary"):
        with st.spinner("正在预处理数据..."):
            try:
                df = st.session_state.data['df']
                has_sample_id = 'sample_id' in df.columns
                
                # 准备数据集
                data_dict = prepare_dataset(
                    df,
                    sequence_length=sequence_length,
                    has_sample_id=has_sample_id,
                    train_ratio=train_ratio,
                    val_ratio=val_ratio,
                    test_ratio=1-train_ratio-val_ratio
                )
                
                # 创建预处理器
                preprocess_config = {
                    'fill_missing': True,
                    'remove_outliers': remove_outliers,
                    'outlier_std_threshold': outlier_threshold,
                    'smoothing': smoothing,
                    'smoothing_window': smoothing_window,
                    'baseline_correction': baseline_correct,
                    'normalization': norm_method
                }
                
                preprocessor = SignalPreprocessor(preprocess_config)
                
                # 预处理
                X_opt_norm, X_elec_norm = preprocessor.fit_transform(
                    data_dict['X_optical'],
                    data_dict['X_electric']
                )
                
                # 组合双通道
                X_bimodal = np.stack([X_opt_norm, X_elec_norm], axis=1)
                
                # 保存预处理后的数据
                st.session_state.data = {
                    **data_dict,
                    'X_optical': X_opt_norm,
                    'X_electric': X_elec_norm,
                    'X_bimodal': X_bimodal
                }
                st.session_state.preprocessor = preprocessor
                st.session_state.sequence_length = sequence_length
                
                # 显示结果
                st.success("✅ 预处理完成！")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("训练集", len(data_dict['train_idx']))
                with col2:
                    st.metric("验证集", len(data_dict['val_idx']))
                with col3:
                    st.metric("测试集", len(data_dict['test_idx']))
                with col4:
                    st.metric("序列长度", sequence_length)
                
                # 预览预处理后的信号
                st.subheader("📈 预处理后信号预览")
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 4), sharex=True)
                
                sample_idx = data_dict['train_idx'][0]
                ax1.plot(X_opt_norm[sample_idx], 'b-')
                ax1.set_ylabel('光信号')
                ax1.grid(True, alpha=0.3)
                ax1.set_title('预处理后的信号（示例）')
                
                ax2.plot(X_elec_norm[sample_idx], 'r-')
                ax2.set_xlabel('采样点')
                ax2.set_ylabel('电信号')
                ax2.grid(True, alpha=0.3)
                
                plt.tight_layout()
                st.pyplot(fig)
            
            except Exception as e:
                st.error(f"❌ 预处理失败: {str(e)}")


def show_training_page():
    """模型训练页面"""
    st.header("🧠 模型训练")
    
    if 'X_bimodal' not in st.session_state.data:
        st.warning("⚠️ 请先完成数据预处理")
        return
    
    # 选择训练模式
    st.subheader("🎯 选择识别模式")
    mode = st.radio(
        "输入模式",
        ["bimodal_cnn", "unimodal_electrical", "unimodal_optical"],
        format_func=lambda x: {
            "bimodal_cnn": "🔗 光-电双模态融合（推荐）",
            "unimodal_electrical": "⚡ 仅电信号",
            "unimodal_optical": "💡 仅光信号"
        }[x],
        horizontal=True
    )
    
    mode_descriptions = {
        "bimodal_cnn": "光信号和电信号分别通过独立分支提取特征，然后进行特征融合",
        "unimodal_electrical": "仅使用电学响应信号进行识别（对标文献 baseline）",
        "unimodal_optical": "仅使用光信号进行识别"
    }
    st.info(mode_descriptions[mode])
    
    # 训练参数
    st.subheader("⚙️ 训练参数")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        epochs = st.number_input("训练轮数", 10, 500, 100)
        batch_size = st.selectbox("批次大小", [16, 32, 64], index=1)
    with col2:
        learning_rate = st.number_input("学习率", 0.0001, 0.01, 0.001, format="%.4f")
        weight_decay = st.number_input("权重衰减", 0.0, 0.001, 0.0001, format="%.5f")
    with col3:
        patience = st.slider("早停耐心值", 5, 50, 15)
        base_filters = st.slider("基础滤波器数", 16, 64, 32)
    
    # 开始训练
    if st.button("🚀 开始训练", type="primary"):
        with st.spinner("正在训练模型..."):
            try:
                data = st.session_state.data
                
                # 获取数据加载器
                loaders = get_dataloaders(data, mode=mode, batch_size=batch_size)
                
                # 创建模型
                num_classes = len(st.session_state.classes)
                model_config = {
                    'in_channels': 1 if mode != 'bimodal_cnn' else 2,
                    'base_filters': base_filters,
                    'depth': 4,
                    'dropout': 0.3
                }
                model = create_model(mode, num_classes, model_config)
                
                # 训练设置
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                model = model.to(device)
                
                criterion = torch.nn.CrossEntropyLoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
                
                # 训练循环
                history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
                best_val_acc = 0
                patience_counter = 0
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for epoch in range(epochs):
                    # 训练
                    model.train()
                    train_loss = 0
                    train_correct = 0
                    train_total = 0
                    
                    for batch_X, batch_y in loaders['train_loader']:
                        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                        
                        optimizer.zero_grad()
                        outputs = model(batch_X)
                        loss = criterion(outputs, batch_y)
                        loss.backward()
                        optimizer.step()
                        
                        train_loss += loss.item() * batch_X.size(0)
                        _, predicted = torch.max(outputs, 1)
                        train_total += batch_y.size(0)
                        train_correct += (predicted == batch_y).sum().item()
                    
                    train_acc = train_correct / train_total
                    train_loss = train_loss / train_total
                    
                    # 验证
                    model.eval()
                    val_loss = 0
                    val_correct = 0
                    val_total = 0
                    
                    with torch.no_grad():
                        for batch_X, batch_y in loaders['val_loader']:
                            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                            outputs = model(batch_X)
                            loss = criterion(outputs, batch_y)
                            
                            val_loss += loss.item() * batch_X.size(0)
                            _, predicted = torch.max(outputs, 1)
                            val_total += batch_y.size(0)
                            val_correct += (predicted == batch_y).sum().item()
                    
                    val_acc = val_correct / val_total
                    val_loss = val_loss / val_total
                    
                    # 记录历史
                    history['train_loss'].append(train_loss)
                    history['val_loss'].append(val_loss)
                    history['train_acc'].append(train_acc)
                    history['val_acc'].append(val_acc)
                    
                    # 早停
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        patience_counter = 0
                        # 保存最佳模型
                        best_model_state = model.state_dict().copy()
                    else:
                        patience_counter += 1
                    
                    # 更新进度
                    progress = (epoch + 1) / epochs
                    progress_bar.progress(progress)
                    status_text.text(f"Epoch {epoch+1}/{epochs} - Train Acc: {train_acc:.4f} - Val Acc: {val_acc:.4f}")
                    
                    if patience_counter >= patience:
                        st.info(f"⏹️ 早停于 Epoch {epoch+1}")
                        break
                
                # 加载最佳模型
                model.load_state_dict(best_model_state)
                
                # 保存结果
                st.session_state.model = model
                st.session_state.model_type = mode
                st.session_state.training_history = history
                st.session_state.model_trained = True
                st.session_state.best_val_acc = best_val_acc
                
                # 显示训练曲线
                st.success(f"✅ 训练完成！最佳验证准确率: {best_val_acc:.4f}")
                
                fig = plot_training_curves(history)
                st.pyplot(fig)
                
            except Exception as e:
                st.error(f"❌ 训练失败: {str(e)}")
                import traceback
                st.code(traceback.format_exc())


def show_evaluation_page():
    """模型评估页面"""
    st.header("📈 模型评估")
    
    if not st.session_state.model_trained:
        st.warning("⚠️ 请先训练模型")
        return
    
    if 'X_bimodal' not in st.session_state.data:
        st.warning("⚠️ 请先完成数据预处理")
        return
    
    try:
        data = st.session_state.data
        model = st.session_state.model
        mode = st.session_state.model_type
        classes = st.session_state.classes
        
        # 获取测试数据
        loaders = get_dataloaders(data, mode=mode, batch_size=32)
        
        # 评估
        results = evaluate_model(model, loaders['test_loader'])
        
        # 显示指标
        st.subheader("📊 测试集评估结果")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("准确率 (Accuracy)", f"{results['accuracy']:.4f}")
        with col2:
            st.metric("精确率 (Precision)", f"{results['precision']:.4f}")
        with col3:
            st.metric("召回率 (Recall)", f"{results['recall']:.4f}")
        with col4:
            st.metric("F1 分数", f"{results['f1']:.4f}")
        
        # 混淆矩阵
        st.subheader("🎯 混淆矩阵")
        fig = plot_confusion_matrix(results['y_true'], results['y_pred'], classes)
        st.pyplot(fig)
        
        # 分类报告
        st.subheader("📋 详细分类报告")
        report = get_classification_report(results['y_true'], results['y_pred'], classes)
        st.code(report)
        
        # 保存结果
        st.session_state.eval_results = results
        
    except Exception as e:
        st.error(f"❌ 评估失败: {str(e)}")


def show_prediction_page():
    """预测页面"""
    st.header("🔮 新数据预测")
    
    if not st.session_state.model_trained:
        st.warning("⚠️ 请先训练模型")
        return
    
    if st.session_state.preprocessor is None:
        st.warning("⚠️ 请确保已进行数据预处理")
        return
    
    # 上传新数据
    uploaded_file = st.file_uploader(
        "上传待预测数据",
        type=['csv', 'xlsx', 'xls'],
        help="数据格式需与训练数据一致"
    )
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.xlsx') or uploaded_file.name.endswith('.xls'):
                df = pd.read_excel(uploaded_file)
            else:
                df = pd.read_csv(uploaded_file)
            
            st.success(f"✅ 文件读取成功")
            st.dataframe(df.head())
            
            # 检查列
            required_cols = ['time', 'optical', 'electrical']
            missing = [col for col in required_cols if col not in df.columns]
            if missing:
                st.error(f"❌ 缺少必要列: {missing}")
                return
            
            # 预处理
            if st.button("🔍 开始预测"):
                with st.spinner("正在预测..."):
                    preprocessor = st.session_state.preprocessor
                    model = st.session_state.model
                    classes = st.session_state.classes
                    seq_len = st.session_state.sequence_length
                    
                    # 重采样
                    def resample(signal, target_len):
                        if len(signal) == target_len:
                            return signal
                        x_old = np.linspace(0, 1, len(signal))
                        x_new = np.linspace(0, 1, target_len)
                        return np.interp(x_new, x_old, signal).astype(np.float32)
                    
                    optical = resample(df['optical'].values, seq_len)
                    electric = resample(df['electrical'].values, seq_len)
                    
                    # 预处理
                    optical_proc, electric_proc = preprocessor.transform_single(optical, electric)
                    
                    # 组合
                    X = np.stack([optical_proc, electric_proc], axis=0)[np.newaxis, ...]
                    X = torch.FloatTensor(X)
                    
                    # 预测
                    model.eval()
                    with torch.no_grad():
                        output = model(X)
                        probs = torch.softmax(output, dim=1)[0].numpy()
                    
                    # 显示结果
                    pred_idx = np.argmax(probs)
                    pred_label = classes[pred_idx]
                    confidence = probs[pred_idx] * 100
                    
                    st.subheader("🎯 预测结果")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("预测类别", pred_label)
                    with col2:
                        st.metric("置信度", f"{confidence:.2f}%")
                    
                    # 概率分布
                    fig = plot_prediction_probabilities(probs, classes)
                    st.pyplot(fig)
        
        except Exception as e:
            st.error(f"❌ 预测失败: {str(e)}")


def show_help_page():
    """帮助页面"""
    st.header("📖 使用说明")
    
    st.markdown("""
    ## 系统概述
    
    本系统是一个基于柔性传感器光-电双模态信号融合的物体识别软件。
    
    ## 数据格式
    
    ### 格式一：单样本文件
    ```csv
    time, optical, electrical, label
    0.00, 0.812, 1.236, apple
    0.01, 0.815, 1.240, apple
    ...
    ```
    
    ### 格式二：多样本文件
    ```csv
    sample_id, time, optical, electrical, label
    1, 0.00, 0.812, 1.236, apple
    1, 0.01, 0.815, 1.240, apple
    2, 0.00, 0.756, 1.189, orange
    ...
    ```
    
    ## 识别模式说明
    
    | 模式 | 说明 | 适用场景 |
    |------|------|---------|
    | 光-电双模态融合 | 光信号和电信号分别提取特征后融合 | 充分利用双模态信息，推荐使用 |
    | 仅电信号 | 仅使用电学响应信号 | 对标文献 baseline |
    | 仅光信号 | 仅使用光信号 | 对比分析用 |
    
    ## 预处理说明
    
    - **缺失值处理**: 使用线性插值填补
    - **异常值处理**: 基于 3σ 原则剔除
    - **信号平滑**: Savitzky-Golay 滤波器
    - **基线校正**: 减去初始值
    - **归一化**: Z-Score / Min-Max / 相对变化量
    
    ## 模型说明
    
    ### 双分支 CNN（推荐）
    
    ```
    光信号 ──→ [Conv + BN + ReLU] ──→ [Conv + BN + ReLU] ──→ 特征A ──┐
                                                                    ├─→ [融合] ─→ [分类] ─→ 类别
    电信号 ──→ [Conv + BN + ReLU] ──→ [Conv + BN + ReLU] ──→ 特征B ──┘
    ```
    
    ## 常见问题
    
    1. **Q: 训练时显示 CUDA 错误？**
       A: 系统会自动使用 CPU，无需担心。GPU 训练会更快，但不是必需的。
    
    2. **Q: 如何提高识别准确率？**
       A: 尝试调整序列长度、基础滤波器数量、训练轮数等参数。
    
    3. **Q: 预测结果不理想？**
       A: 确保新数据的采集条件与训练数据一致，预处理参数也要保持相同。
    """)


if __name__ == "__main__":
    main()
