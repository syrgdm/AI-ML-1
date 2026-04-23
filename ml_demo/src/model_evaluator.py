"""
模型评估模块
提供全面的模型评估指标和可视化功能
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json


class ModelEvaluator:
    """
    模型评估器类
    提供各种评估指标和可视化
    """
    
    def __init__(self, model_name="模型"):
        """
        初始化评估器
        
        参数:
            model_name: 模型名称，用于图表标题
        """
        self.model_name = model_name
        self.metrics = {}
        self.y_true = None
        self.y_pred = None
        self.y_proba = None
        
    def evaluate(self, y_true, y_pred, y_proba=None):
        """
        计算所有评估指标
        
        参数:
            y_true: 真实标签
            y_pred: 预测标签
            y_proba: 预测概率（可选，用于AUC计算）
            
        返回:
            dict: 评估指标字典
        """
        self.y_true = y_true
        self.y_pred = y_pred
        self.y_proba = y_proba
        
        # 基础指标
        self.metrics['accuracy'] = accuracy_score(y_true, y_pred)
        self.metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        self.metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        self.metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
        
        # AUC（需要预测概率）
        if y_proba is not None:
            self.metrics['auc'] = roc_auc_score(y_true, y_proba[:, 1])
        
        # 混淆矩阵
        self.metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
        
        return self.metrics
    
    def print_report(self):
        """打印评估报告"""
        print("\n" + "=" * 60)
        print(f"            {self.model_name} 评估报告")
        print("=" * 60)
        
        # 打印基础指标
        print(f"\n【基础指标】")
        print(f"  Accuracy  (准确率):  {self.metrics['accuracy']:.4f}")
        print(f"  Precision (精确率):  {self.metrics['precision']:.4f}")
        print(f"  Recall    (召回率):  {self.metrics['recall']:.4f}")
        print(f"  F1-Score  (F1分数):  {self.metrics['f1']:.4f}")
        
        if 'auc' in self.metrics:
            print(f"  AUC-ROC   (AUC值):   {self.metrics['auc']:.4f}")
        
        # 打印混淆矩阵
        print(f"\n【混淆矩阵】")
        cm = np.array(self.metrics['confusion_matrix'])
        print(f"              预测")
        print(f"  真实    留存(0)  流失(1)")
        print(f"  留存(0)   {cm[0,0]:4d}     {cm[0,1]:4d}")
        print(f"  流失(1)   {cm[1,0]:4d}     {cm[1,1]:4d}")
        
        # 详细分类报告
        print(f"\n【分类报告】")
        print(classification_report(self.y_true, self.y_pred, 
                                   target_names=['留存', '流失'],
                                   zero_division=0))
        
        print("=" * 60)
    
    def plot_confusion_matrix(self, save_path=None, figsize=(8, 6)):
        """
        绘制混淆矩阵热力图
        
        参数:
            save_path: 保存路径（可选）
            figsize: 图表大小
        """
        if self.y_true is None:
            raise ValueError("请先调用 evaluate() 进行评估")
        
        cm = confusion_matrix(self.y_true, self.y_pred)
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['留存', '流失'],
                   yticklabels=['留存', '流失'])
        plt.title(f'{self.model_name} - 混淆矩阵', fontsize=14)
        plt.xlabel('预测标签', fontsize=12)
        plt.ylabel('真实标签', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"混淆矩阵图已保存到: {save_path}")
        
        plt.show()
        
        return self
    
    def plot_roc_curve(self, save_path=None, figsize=(8, 6)):
        """
        绘制ROC曲线
        
        参数:
            save_path: 保存路径（可选）
            figsize: 图表大小
        """
        if self.y_proba is None:
            print("没有预测概率，无法绘制ROC曲线")
            return self
        
        fpr, tpr, _ = roc_curve(self.y_true, self.y_proba[:, 1])
        auc = self.metrics.get('auc', roc_auc_score(self.y_true, self.y_proba[:, 1]))
        
        plt.figure(figsize=figsize)
        plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'{self.model_name} (AUC = {auc:.4f})')
        plt.plot([0, 1], [0, 1], 'r--', linewidth=1, label='随机猜测')
        plt.fill_between(fpr, tpr, alpha=0.3)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('假阳性率 (False Positive Rate)', fontsize=12)
        plt.ylabel('真阳性率 (True Positive Rate)', fontsize=12)
        plt.title(f'{self.model_name} - ROC曲线', fontsize=14)
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"ROC曲线图已保存到: {save_path}")
        
        plt.show()
        
        return self
    
    def plot_precision_recall_curve(self, save_path=None, figsize=(8, 6)):
        """
        绘制精确率-召回率曲线
        
        参数:
            save_path: 保存路径（可选）
            figsize: 图表大小
        """
        if self.y_proba is None:
            print("没有预测概率，无法绘制PR曲线")
            return self
        
        precision, recall, _ = precision_recall_curve(self.y_true, self.y_proba[:, 1])
        
        plt.figure(figsize=figsize)
        plt.plot(recall, precision, 'g-', linewidth=2, label=self.model_name)
        plt.fill_between(recall, precision, alpha=0.3, color='green')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('召回率 (Recall)', fontsize=12)
        plt.ylabel('精确率 (Precision)', fontsize=12)
        plt.title(f'{self.model_name} - PR曲线', fontsize=14)
        plt.legend(loc='lower left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"PR曲线图已保存到: {save_path}")
        
        plt.show()
        
        return self
    
    def plot_all(self, output_dir=None):
        """
        绘制所有图表
        
        参数:
            output_dir: 输出目录（可选）
            
        返回:
            self
        """
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            self.plot_confusion_matrix(save_path=output_dir / f'{self.model_name}_confusion_matrix.png')
            self.plot_roc_curve(save_path=output_dir / f'{self.model_name}_roc_curve.png')
            self.plot_precision_recall_curve(save_path=output_dir / f'{self.model_name}_pr_curve.png')
        else:
            self.plot_confusion_matrix()
            self.plot_roc_curve()
            self.plot_precision_recall_curve()
        
        return self
    
    def save_metrics(self, save_path):
        """
        保存评估指标到JSON
        
        参数:
            save_path: 保存路径
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(self.metrics, f, ensure_ascii=False, indent=2)
        
        print(f"评估指标已保存到: {save_path}")


def compare_models(evaluators, save_path=None):
    """
    对比多个模型的性能
    
    参数:
        evaluators: ModelEvaluator 列表
        save_path: 保存路径（可选）
    """
    # 收集指标
    comparison = []
    for evaluator in evaluators:
        metrics = {
            '模型': evaluator.model_name,
            'Accuracy': evaluator.metrics['accuracy'],
            'Precision': evaluator.metrics['precision'],
            'Recall': evaluator.metrics['recall'],
            'F1-Score': evaluator.metrics['f1']
        }
        if 'auc' in evaluator.metrics:
            metrics['AUC'] = evaluator.metrics['auc']
        comparison.append(metrics)
    
    # 创建对比表格
    df_comparison = pd.DataFrame(comparison)
    
    print("\n" + "=" * 70)
    print("                      模型性能对比")
    print("=" * 70)
    print(df_comparison.to_string(index=False))
    print("=" * 70)
    
    # 保存对比结果
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df_comparison.to_csv(save_path, index=False, encoding='utf-8')
        print(f"对比结果已保存到: {save_path}")
    
    return df_comparison


if __name__ == '__main__':
    # 测试模型评估
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from generate_data import generate_customer_data
    from data_processor import DataProcessor, split_data
    from model_trainer import ModelTrainer
    
    # 生成数据
    df = generate_customer_data(n_samples=500)
    
    # 预处理
    processor = DataProcessor()
    X, y = processor.fit_transform(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # 训练和评估
    trainer = ModelTrainer(model_type='logistic')
    trainer.train(X_train, y_train)
    
    y_pred = trainer.predict(X_test)
    y_proba = trainer.predict_proba(X_test)
    
    evaluator = ModelEvaluator("逻辑回归")
    evaluator.evaluate(y_test, y_pred, y_proba)
    evaluator.print_report()
    
    print("\n测试通过!")
