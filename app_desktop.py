"""
光-电双模态物体识别系统
Tkinter 桌面应用

运行方式:
    python app_desktop.py
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from pathlib import Path
import sys
import os

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import torch

from utils.data_loader import load_data, prepare_dataset, get_dataloaders
from utils.preprocessing import SignalPreprocessor
from utils.evaluation import evaluate_model, get_classification_report
from models import create_model


class OptoElecticalApp:
    """光-电双模态识别应用"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("光-电双模态物体识别系统")
        self.root.geometry("1200x800")
        
        # 会话状态
        self.data = None
        self.preprocessor = None
        self.model = None
        self.model_type = None
        self.classes = []
        self.history = None
        
        self.setup_ui()
    
    def setup_ui(self):
        """设置界面"""
        # 顶部标题
        title_frame = tk.Frame(self.root, bg="#2E86AB", height=60)
        title_frame.pack(fill=tk.X)
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(title_frame, text="🔬 光-电双模态物体识别系统", 
                              font=("Microsoft YaHei", 20, "bold"), 
                              fg="white", bg="#2E86AB")
        title_label.pack(pady=15)
        
        # 左侧导航栏
        nav_frame = tk.Frame(self.root, width=200, bg="#f0f0f0")
        nav_frame.pack(side=tk.LEFT, fill=tk.Y)
        nav_frame.pack_propagate(False)
        
        nav_buttons = [
            ("📁 数据导入", self.show_data_import),
            ("📊 数据可视化", self.show_visualization),
            ("⚙️ 数据预处理", self.show_preprocessing),
            ("🧠 模型训练", self.show_training),
            ("📈 模型评估", self.show_evaluation),
            ("🔮 预测", self.show_prediction),
        ]
        
        for i, (text, cmd) in enumerate(nav_buttons):
            btn = tk.Button(nav_frame, text=text, font=("Microsoft YaHei", 12),
                          command=cmd, anchor=tk.W, padx=20, pady=15,
                          bg="#e0e0e0", relief=tk.FLAT)
            btn.pack(fill=tk.X, padx=5, pady=2)
        
        # 右侧内容区
        self.content_frame = tk.Frame(self.root, bg="white")
        self.content_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # 状态栏
        self.status_label = tk.Label(self.root, text="就绪", 
                                    bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)
        
        # 显示首页
        self.show_data_import()
    
    def clear_content(self):
        """清空内容区"""
        for widget in self.content_frame.winfo_children():
            widget.destroy()
    
    def set_status(self, text):
        """设置状态栏"""
        self.status_label.config(text=text)
        self.root.update()
    
    def show_data_import(self):
        """数据导入页面"""
        self.clear_content()
        
        title = tk.Label(self.content_frame, text="📁 数据导入", 
                        font=("Microsoft YaHei", 18, "bold"))
        title.pack(pady=20)
        
        # 说明
        info_text = """数据格式要求:
• CSV 或 Excel 文件
• 必须包含列: time, optical, electrical, label
• 可选: sample_id (多样本文件)"""
        info = tk.Label(self.content_frame, text=info_text, font=("Microsoft YaHei", 10),
                       justify=tk.LEFT, fg="#666")
        info.pack(pady=10)
        
        # 按钮
        btn_frame = tk.Frame(self.content_frame)
        btn_frame.pack(pady=20)
        
        tk.Button(btn_frame, text="📂 选择数据文件", font=("Microsoft YaHei", 12),
                 command=self.load_file, width=20).pack(pady=10)
        
        tk.Button(btn_frame, text="🎲 生成示例数据", font=("Microsoft YaHei", 12),
                 command=self.generate_sample, width=20).pack(pady=10)
        
        # 数据预览
        self.data_preview_frame = tk.LabelFrame(self.content_frame, text="数据预览",
                                               font=("Microsoft YaHei", 12))
        self.data_preview_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        self.preview_text = scrolledtext.ScrolledText(self.data_preview_frame, 
                                                       height=15, font=("Consolas", 10))
        self.preview_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    def load_file(self):
        """加载文件"""
        file_path = filedialog.askopenfilename(
            title="选择数据文件",
            filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx *.xls")]
        )
        
        if not file_path:
            return
        
        try:
            self.set_status("正在加载数据...")
            
            # 使用标准化的列名加载数据
            data_dict = load_data(file_path)
            df = data_dict['df']
            
            # 如果没有 label 列，弹出对话框让用户输入标签
            if not data_dict.get('has_label', True):
                label = self._ask_label_from_filename(file_path)
                if label:
                    df['label'] = label
                    df['label_encoded'] = 0
                else:
                    messagebox.showwarning("警告", "未指定标签，数据将被标记为无标签数据")
                    df['label'] = 'unknown'
                    df['label_encoded'] = 0
            
            self.data = {'df': df, 'label_encoder': data_dict.get('label_encoder')}
            self.classes = list(df['label'].unique())
            
            self.preview_text.delete(1.0, tk.END)
            self.preview_text.insert(tk.END, f"文件: {file_path}\n")
            self.preview_text.insert(tk.END, f"行数: {len(df)}\n")
            self.preview_text.insert(tk.END, f"列: {list(df.columns)}\n")
            self.preview_text.insert(tk.END, f"类别: {len(self.classes)} - {self.classes}\n\n")
            self.preview_text.insert(tk.END, "前10行数据:\n")
            self.preview_text.insert(tk.END, df.head(10).to_string())
            
            messagebox.showinfo("成功", f"数据加载成功！\n共 {len(df)} 条记录，{len(self.classes)} 个类别")
            self.set_status(f"已加载: {file_path}")
            
        except Exception as e:
            messagebox.showerror("错误", f"加载失败: {str(e)}")
            self.set_status("加载失败")
    
    def _ask_label_from_filename(self, file_path):
        """从文件名推断标签，或弹出输入框"""
        # 从文件名中提取可能的标签
        filename = Path(file_path).stem.replace('-input', '').replace('_input', '').strip()
        
        # 弹出对话框询问标签
        dialog = tk.Toplevel(self.root)
        dialog.title("设置标签")
        dialog.geometry("400x150")
        dialog.transient(self.root)
        dialog.grab_set()
        
        result = [None]
        
        tk.Label(dialog, text=f"文件: {filename}\n请输入该数据的类别标签:", 
                font=("Microsoft YaHei", 10)).pack(pady=10)
        
        entry_var = tk.StringVar(value=filename)
        entry = tk.Entry(dialog, textvariable=entry_var, font=("Microsoft YaHei", 12), width=30)
        entry.pack(pady=5)
        entry.select_range(0, tk.END)
        entry.focus()
        
        def on_confirm():
            result[0] = entry_var.get().strip()
            dialog.destroy()
        
        def on_cancel():
            dialog.destroy()
        
        btn_frame = tk.Frame(dialog)
        btn_frame.pack(pady=10)
        tk.Button(btn_frame, text="确定", command=on_confirm, width=10).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="取消", command=on_cancel, width=10).pack(side=tk.LEFT, padx=5)
        
        dialog.bind('<Return>', lambda e: on_confirm())
        dialog.bind('<Escape>', lambda e: on_cancel())
        
        # 等待对话框关闭
        dialog.wait_window()
        
        return result[0]
    
    def generate_sample(self):
        """生成示例数据"""
        try:
            from generate_sample_data import generate_sample_data
            self.set_status("正在生成示例数据...")
            
            output_path = Path(__file__).parent / 'data' / 'example_data.csv'
            generate_sample_data(str(output_path), num_objects=5, samples_per_object=20)
            
            df = pd.read_csv(output_path)
            self.data = {'df': df}
            self.classes = list(df['label'].unique())
            
            self.preview_text.delete(1.0, tk.END)
            self.preview_text.insert(tk.END, f"示例数据已生成!\n")
            self.preview_text.insert(tk.END, f"文件: {output_path}\n")
            self.preview_text.insert(tk.END, f"行数: {len(df)}\n")
            self.preview_text.insert(tk.END, f"类别: {len(self.classes)} - {self.classes}\n\n")
            self.preview_text.insert(tk.END, "前10行数据:\n")
            self.preview_text.insert(tk.END, df.head(10).to_string())
            
            messagebox.showinfo("成功", f"示例数据生成成功！\n共 {len(df)} 条记录，{len(self.classes)} 个类别")
            self.set_status("示例数据已生成")
            
        except Exception as e:
            messagebox.showerror("错误", f"生成失败: {str(e)}")
            self.set_status("生成失败")
    
    def show_visualization(self):
        """数据可视化"""
        self.clear_content()
        
        if self.data is None:
            messagebox.showwarning("警告", "请先导入数据")
            self.show_data_import()
            return
        
        title = tk.Label(self.content_frame, text="📊 数据可视化", 
                        font=("Microsoft YaHei", 18, "bold"))
        title.pack(pady=20)
        
        df = self.data['df']
        
        # 绘制图表
        fig = Figure(figsize=(12, 6))
        
        ax1 = fig.add_subplot(2, 1, 1)
        ax1.plot(df['time'].values[:500], df['optical'].values[:500], 'b-')
        ax1.set_ylabel('光信号')
        ax1.set_title('光电信号曲线')
        ax1.grid(True, alpha=0.3)
        
        ax2 = fig.add_subplot(2, 1, 2)
        ax2.plot(df['time'].values[:500], df['electrical'].values[:500], 'r-')
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('电信号')
        ax2.grid(True, alpha=0.3)
        
        canvas = FigureCanvasTkAgg(fig, master=self.content_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
    
    def show_preprocessing(self):
        """数据预处理"""
        self.clear_content()
        
        if self.data is None:
            messagebox.showwarning("警告", "请先导入数据")
            self.show_data_import()
            return
        
        title = tk.Label(self.content_frame, text="⚙️ 数据预处理", 
                        font=("Microsoft YaHei", 18, "bold"))
        title.pack(pady=20)
        
        # 参数设置
        param_frame = tk.LabelFrame(self.content_frame, text="预处理参数",
                                   font=("Microsoft YaHei", 12))
        param_frame.pack(side=tk.LEFT, fill=tk.Y, padx=20, pady=20)
        
        self.remove_outliers_var = tk.BooleanVar(value=True)
        tk.Checkbutton(param_frame, text="去除异常值", variable=self.remove_outliers_var).pack(anchor=tk.W, pady=5)
        
        self.smoothing_var = tk.BooleanVar(value=True)
        tk.Checkbutton(param_frame, text="信号平滑", variable=self.smoothing_var).pack(anchor=tk.W, pady=5)
        
        self.baseline_var = tk.BooleanVar(value=True)
        tk.Checkbutton(param_frame, text="基线校正", variable=self.baseline_var).pack(anchor=tk.W, pady=5)
        
        tk.Label(param_frame, text="归一化方法:").pack(pady=(10, 0))
        self.norm_method = ttk.Combobox(param_frame, values=["zscore", "minmax", "relative"])
        self.norm_method.current(0)
        self.norm_method.pack(pady=5)
        
        tk.Label(param_frame, text="序列长度:").pack(pady=(10, 0))
        self.seq_length = tk.IntVar(value=1024)
        tk.Entry(param_frame, textvariable=self.seq_length, width=15).pack(pady=5)
        
        tk.Label(param_frame, text="训练集比例:").pack(pady=(10, 0))
        self.train_ratio = tk.DoubleVar(value=0.7)
        tk.Scale(param_frame, from_=0.5, to=0.9, orient=tk.HORIZONTAL,
                variable=self.train_ratio).pack(pady=5)
        
        # 执行按钮
        tk.Button(param_frame, text="🚀 执行预处理", font=("Microsoft YaHei", 12),
                 command=self.run_preprocessing, bg="#4CAF50", fg="white",
                 width=20).pack(pady=20)
        
        # 结果显示
        self.preproc_result = scrolledtext.ScrolledText(self.content_frame, 
                                                        height=20, font=("Consolas", 10))
        self.preproc_result.pack(fill=tk.BOTH, expand=True, padx=10, pady=20)
    
    def run_preprocessing(self):
        """执行预处理"""
        try:
            self.set_status("正在预处理...")
            df = self.data['df']
            
            config = {
                'fill_missing': True,
                'remove_outliers': self.remove_outliers_var.get(),
                'outlier_std_threshold': 3.0,
                'smoothing': self.smoothing_var.get(),
                'smoothing_window': 7,
                'baseline_correction': self.baseline_var.get(),
                'normalization': self.norm_method.get()
            }
            
            has_sample_id = 'sample_id' in df.columns
            seq_len = self.seq_length.get()
            train_r = self.train_ratio.get()
            
            # 准备数据集
            data_dict = prepare_dataset(
                df, sequence_length=seq_len,
                has_sample_id=has_sample_id,
                train_ratio=train_r,
                val_ratio=0.1,
                test_ratio=1-train_r-0.1
            )
            
            # 检查数据集是否足够
            total_samples = len(data_dict['train_idx']) + len(data_dict['val_idx']) + len(data_dict['test_idx'])
            if total_samples < 2:
                messagebox.showerror("错误", f"样本数不足！当前只有 {total_samples} 个样本\n建议：增加数据量或减小序列长度")
                return
            
            # 预处理
            self.preprocessor = SignalPreprocessor(config)
            X_opt, X_elec = self.preprocessor.fit_transform(
                data_dict['X_optical'],
                data_dict['X_electric']
            )
            
            # 保存
            self.data = {
                **data_dict,
                'X_optical': X_opt,
                'X_electric': X_elec,
                'X_bimodal': np.stack([X_opt, X_elec], axis=1)
            }
            
            result = f"""预处理完成!

训练集: {len(data_dict['train_idx'])} 样本
验证集: {len(data_dict['val_idx'])} 样本
测试集: {len(data_dict['test_idx'])} 样本
序列长度: {seq_len}
类别: {self.classes}"""
            
            self.preproc_result.delete(1.0, tk.END)
            self.preproc_result.insert(tk.END, result)
            
            messagebox.showinfo("成功", "预处理完成！")
            self.set_status("预处理完成")
            
        except Exception as e:
            messagebox.showerror("错误", f"预处理失败: {str(e)}")
            self.set_status("预处理失败")
    
    def show_training(self):
        """模型训练"""
        self.clear_content()
        
        if 'X_bimodal' not in self.data:
            messagebox.showwarning("警告", "请先完成数据预处理")
            self.show_preprocessing()
            return
        
        title = tk.Label(self.content_frame, text="🧠 模型训练", 
                        font=("Microsoft YaHei", 18, "bold"))
        title.pack(pady=20)
        
        # 参数设置
        param_frame = tk.LabelFrame(self.content_frame, text="训练参数",
                                   font=("Microsoft YaHei", 12))
        param_frame.pack(padx=20, pady=20)
        
        row1 = tk.Frame(param_frame)
        row1.pack(pady=5)
        tk.Label(row1, text="模式:").pack(side=tk.LEFT)
        self.model_mode = ttk.Combobox(row1, values=["bimodal_cnn", "unimodal_electrical", "unimodal_optical"],
                                       width=25)
        self.model_mode.current(0)
        self.model_mode.pack(side=tk.LEFT, padx=10)
        
        row2 = tk.Frame(param_frame)
        row2.pack(pady=5)
        tk.Label(row2, text="轮数:").pack(side=tk.LEFT)
        self.epochs = tk.IntVar(value=50)
        tk.Entry(row2, textvariable=self.epochs, width=10).pack(side=tk.LEFT, padx=10)
        tk.Label(row2, text="批次:").pack(side=tk.LEFT)
        self.batch_size = tk.IntVar(value=32)
        tk.Entry(row2, textvariable=self.batch_size, width=10).pack(side=tk.LEFT, padx=10)
        
        row3 = tk.Frame(param_frame)
        row3.pack(pady=5)
        tk.Label(row3, text="学习率:").pack(side=tk.LEFT)
        self.lr = tk.DoubleVar(value=0.001)
        tk.Entry(row3, textvariable=self.lr, width=10).pack(side=tk.LEFT, padx=10)
        
        # 开始训练按钮
        tk.Button(param_frame, text="🚀 开始训练", font=("Microsoft YaHei", 14),
                 command=self.run_training, bg="#2196F3", fg="white",
                 width=20, height=2).pack(pady=20)
        
        # 训练日志
        self.train_log = scrolledtext.ScrolledText(self.content_frame, 
                                                   height=15, font=("Consolas", 10))
        self.train_log.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
    
    def run_training(self):
        """执行训练"""
        try:
            self.set_status("正在训练...")
            mode = self.model_mode.get()
            epochs = self.epochs.get()
            batch_size = self.batch_size.get()
            lr = self.lr.get()
            
            self.train_log.delete(1.0, tk.END)
            self.train_log.insert(tk.END, f"开始训练: {mode}\n")
            self.train_log.insert(tk.END, f"轮数: {epochs}, 批次: {batch_size}, 学习率: {lr}\n\n")
            
            # 获取数据
            loaders = get_dataloaders(self.data, mode=mode, batch_size=batch_size)
            
            # 创建模型
            num_classes = len(self.classes)
            config = {
                'in_channels': 1 if mode != 'bimodal_cnn' else 2,
                'base_filters': 32,
                'depth': 4,
                'dropout': 0.3
            }
            self.model = create_model(mode, num_classes, config)
            
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model = self.model.to(device)
            
            criterion = torch.nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
            
            # 训练
            history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
            best_val_acc = 0
            
            for epoch in range(epochs):
                self.model.train()
                train_loss = 0
                
                for batch_X, batch_y in loaders['train_loader']:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    optimizer.zero_grad()
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item()
                
                # 验证
                self.model.eval()
                val_correct = 0
                val_total = 0
                
                with torch.no_grad():
                    for batch_X, batch_y in loaders['val_loader']:
                        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                        outputs = self.model(batch_X)
                        _, preds = torch.max(outputs, 1)
                        val_correct += (preds == batch_y).sum().item()
                        val_total += batch_y.size(0)
                
                val_acc = val_correct / val_total if val_total > 0 else 0
                
                self.train_log.insert(tk.END, f"Epoch {epoch+1}/{epochs} - Loss: {train_loss:.4f} - Val Acc: {val_acc:.4f}\n")
                self.train_log.see(tk.END)
                self.root.update()
                
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = self.model.state_dict().copy()
            
            self.model.load_state_dict(best_state)
            self.model_type = mode
            self.history = history
            
            self.train_log.insert(tk.END, f"\n训练完成! 最佳验证准确率: {best_val_acc:.4f}")
            messagebox.showinfo("成功", f"训练完成！\n最佳验证准确率: {best_val_acc:.4f}")
            self.set_status("训练完成")
            
        except Exception as e:
            messagebox.showerror("错误", f"训练失败: {str(e)}")
            self.set_status("训练失败")
    
    def show_evaluation(self):
        """模型评估"""
        self.clear_content()
        
        if self.model is None:
            messagebox.showwarning("警告", "请先训练模型")
            self.show_training()
            return
        
        title = tk.Label(self.content_frame, text="📈 模型评估", 
                        font=("Microsoft YaHei", 18, "bold"))
        title.pack(pady=20)
        
        try:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model.eval()
            
            loaders = get_dataloaders(self.data, mode=self.model_type, batch_size=32)
            results = evaluate_model(self.model, loaders['test_loader'], device)
            
            # 显示结果
            result_frame = tk.Frame(self.content_frame)
            result_frame.pack(pady=20)
            
            for i, (key, val) in enumerate([
                ("准确率", results['accuracy']),
                ("精确率", results['precision']),
                ("召回率", results['recall']),
                ("F1分数", results['f1'])
            ]):
                lf = tk.LabelFrame(result_frame, text=key, font=("Microsoft YaHei", 12))
                lf.grid(row=0, column=i, padx=10)
                tk.Label(lf, text=f"{val:.4f}", font=("Arial", 20, "bold")).pack(pady=10)
            
            # 混淆矩阵
            fig = Figure(figsize=(8, 6))
            ax = fig.add_subplot(111)
            
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(results['y_true'], results['y_pred'])
            
            im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
            ax.figure.colorbar(im, ax=ax)
            ax.set_xlabel('预测')
            ax.set_ylabel('真实')
            ax.set_title('混淆矩阵')
            
            canvas = FigureCanvasTkAgg(fig, master=self.content_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
            
            self.set_status("评估完成")
            
        except Exception as e:
            messagebox.showerror("错误", f"评估失败: {str(e)}")
    
    def show_prediction(self):
        """预测"""
        self.clear_content()
        
        if self.model is None:
            messagebox.showwarning("警告", "请先训练模型")
            self.show_training()
            return
        
        title = tk.Label(self.content_frame, text="🔮 新数据预测", 
                        font=("Microsoft YaHei", 18, "bold"))
        title.pack(pady=20)
        
        tk.Button(self.content_frame, text="📂 选择预测文件", font=("Microsoft YaHei", 12),
                 command=self.run_prediction, width=20).pack(pady=20)
        
        self.pred_result = scrolledtext.ScrolledText(self.content_frame, 
                                                     height=20, font=("Consolas", 10))
        self.pred_result.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
    
    def run_prediction(self):
        """执行预测"""
        file_path = filedialog.askopenfilename(
            title="选择预测文件",
            filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx *.xls")]
        )
        
        if not file_path:
            return
        
        try:
            self.set_status("正在预测...")
            
            if file_path.endswith('.xlsx') or file_path.endswith('.xls'):
                df = pd.read_excel(file_path)
            else:
                df = pd.read_csv(file_path)
            
            seq_len = self.data.get('X_bimodal', np.zeros((1, 2, 1024))).shape[2]
            
            # 重采样
            def resample(signal, target_len):
                x_old = np.linspace(0, 1, len(signal))
                x_new = np.linspace(0, 1, target_len)
                return np.interp(x_new, x_old, signal).astype(np.float32)
            
            optical = resample(df['optical'].values, seq_len)
            electric = resample(df['electrical'].values, seq_len)
            
            # 预处理
            if self.preprocessor:
                optical, electric = self.preprocessor.transform_single(optical, electric)
            
            X = np.stack([optical, electric], axis=0)[np.newaxis, ...]
            X = torch.FloatTensor(X)
            
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model.eval()
            
            with torch.no_grad():
                output = self.model(X.to(device))
                probs = torch.softmax(output, dim=1)[0].cpu().numpy()
            
            pred_idx = np.argmax(probs)
            pred_label = self.classes[pred_idx]
            confidence = probs[pred_idx] * 100
            
            self.pred_result.delete(1.0, tk.END)
            self.pred_result.insert(tk.END, f"预测结果:\n\n")
            self.pred_result.insert(tk.END, f"预测类别: {pred_label}\n")
            self.pred_result.insert(tk.END, f"置信度: {confidence:.2f}%\n\n")
            self.pred_result.insert(tk.END, "各类别概率:\n")
            
            for cls, prob in zip(self.classes, probs):
                self.pred_result.insert(tk.END, f"  {cls}: {prob*100:.2f}%\n")
            
            messagebox.showinfo("预测完成", f"预测类别: {pred_label}\n置信度: {confidence:.2f}%")
            self.set_status("预测完成")
            
        except Exception as e:
            messagebox.showerror("错误", f"预测失败: {str(e)}")


def main():
    root = tk.Tk()
    app = OptoElecticalApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
