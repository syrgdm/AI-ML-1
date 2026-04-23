"""
模型训练与评估模块
支持逻辑回归和随机森林，包含交叉验证和模型评估
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from typing import Dict, Any, Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class ModelTrainer:
    """
    模型训练与评估类
    支持多种模型训练、交叉验证、性能评估
    """
    
    def __init__(self, random_state: int = 42):
        """
        初始化模型训练器
        
        Args:
            random_state: 随机种子
        """
        self.random_state = random_state
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict[str, Any]] = {}
    
    def create_models(self) -> Dict[str, Any]:
        """
        创建模型字典
        
        Returns:
            模型字典
        """
        models = {
            '逻辑回归': LogisticRegression(
                max_iter=1000,
                random_state=self.random_state,
                class_weight='balanced'
            ),
            '随机森林': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=self.random_state,
                class_weight='balanced',
                n_jobs=-1
            )
        }
        self.models = models
        return models
    
    def cross_validate(
        self,
        model: Any,
        X: pd.DataFrame,
        y: pd.Series,
        cv_folds: int = 5
    ) -> Dict[str, float]:
        """
        交叉验证评估模型稳定性
        
        Args:
            model: 模型对象
            X: 特征数据
            y: 目标数据
            cv_folds: 交叉验证折数
        
        Returns:
            交叉验证结果字典
        """
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        accuracy_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
        f1_scores = cross_val_score(model, X, y, cv=cv, scoring='f1')
        
        return {
            'cv_accuracy_mean': accuracy_scores.mean(),
            'cv_accuracy_std': accuracy_scores.std(),
            'cv_f1_mean': f1_scores.mean(),
            'cv_f1_std': f1_scores.std()
        }
    
    def train_model(
        self,
        model_name: str,
        model: Any,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        do_cross_validation: bool = True
    ) -> Dict[str, Any]:
        """
        训练单个模型并评估
        
        Args:
            model_name: 模型名称
            model: 模型对象
            X_train: 训练特征
            y_train: 训练目标
            X_test: 测试特征
            y_test: 测试目标
            do_cross_validation: 是否进行交叉验证
        
        Returns:
            训练结果字典
        """
        print(f"\n{'='*50}")
        print(f"训练模型: {model_name}")
        print(f"{'='*50}")
        
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0)
        }
        
        if do_cross_validation:
            cv_results = self.cross_validate(model, X_train, y_train)
            metrics.update(cv_results)
        
        cm = confusion_matrix(y_test, y_pred)
        
        result = {
            'model': model,
            'model_name': model_name,
            'metrics': metrics,
            'confusion_matrix': cm,
            'y_test': y_test,
            'y_pred': y_pred
        }
        
        self.results[model_name] = result
        
        print(f"\n评估指标:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
        
        if do_cross_validation:
            print(f"\n交叉验证结果 ({5}折):")
            print(f"  CV Accuracy: {metrics['cv_accuracy_mean']:.4f} (+/- {metrics['cv_accuracy_std']:.4f})")
            print(f"  CV F1 Score: {metrics['cv_f1_mean']:.4f} (+/- {metrics['cv_f1_std']:.4f})")
        
        print(f"\n混淆矩阵:")
        print(cm)
        
        print(f"\n分类报告:")
        print(classification_report(y_test, y_pred, target_names=['未流失', '流失']))
        
        return result
    
    def train_all_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict[str, Dict[str, Any]]:
        """
        训练所有模型
        
        Args:
            X_train: 训练特征
            y_train: 训练目标
            X_test: 测试特征
            y_test: 测试目标
        
        Returns:
            所有模型的训练结果
        """
        if not self.models:
            self.create_models()
        
        for model_name, model in self.models.items():
            self.train_model(
                model_name, model,
                X_train, y_train,
                X_test, y_test
            )
        
        return self.results
    
    def plot_confusion_matrix(
        self,
        model_name: str,
        save_path: Optional[str] = None
    ) -> None:
        """
        绘制混淆矩阵图
        
        Args:
            model_name: 模型名称
            save_path: 保存路径，如果为None则显示
        """
        if model_name not in self.results:
            print(f"模型 '{model_name}' 未找到")
            return
        
        result = self.results[model_name]
        cm = result['confusion_matrix']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        
        ax.set(xticks=[0, 1],
               yticks=[0, 1],
               xticklabels=['未流失', '流失'],
               yticklabels=['未流失', '流失'],
               xlabel='预测标签',
               ylabel='真实标签',
               title=f'{model_name} - 混淆矩阵')
        
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=16)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"混淆矩阵图已保存: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_metrics_comparison(
        self,
        save_path: Optional[str] = None
    ) -> None:
        """
        绘制模型性能对比图
        
        Args:
            save_path: 保存路径
        """
        if not self.results:
            print("没有训练结果可供对比")
            return
        
        metrics_names = ['accuracy', 'precision', 'recall', 'f1']
        model_names = list(self.results.keys())
        
        data = {metric: [] for metric in metrics_names}
        for model_name in model_names:
            metrics = self.results[model_name]['metrics']
            for metric in metrics_names:
                data[metric].append(metrics[metric])
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(metrics_names))
        width = 0.35
        
        for i, model_name in enumerate(model_names):
            values = [data[m][i] for m in metrics_names]
            ax.bar(x + i * width, values, width, label=model_name)
        
        ax.set_xlabel('评估指标')
        ax.set_ylabel('分数')
        ax.set_title('模型性能对比')
        ax.set_xticks(x + width * (len(model_names) - 1) / 2)
        ax.set_xticklabels(['准确率', '精确率', '召回率', 'F1分数'])
        ax.legend()
        ax.set_ylim(0, 1.1)
        
        for i, model_name in enumerate(model_names):
            values = [data[m][i] for m in metrics_names]
            for j, v in enumerate(values):
                ax.text(x[j] + i * width, v + 0.02, f'{v:.3f}',
                        ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"性能对比图已保存: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def get_best_model(self, metric: str = 'f1') -> Tuple[str, Any, Dict[str, Any]]:
        """
        获取最佳模型
        
        Args:
            metric: 评估指标
        
        Returns:
            模型名称、模型对象、结果字典
        """
        if not self.results:
            raise ValueError("没有训练结果")
        
        best_model_name = None
        best_score = -1
        
        for model_name, result in self.results.items():
            score = result['metrics'].get(metric, 0)
            if score > best_score:
                best_score = score
                best_model_name = model_name
        
        best_result = self.results[best_model_name]
        return best_model_name, best_result['model'], best_result
    
    def get_results_summary(self) -> pd.DataFrame:
        """
        获取结果摘要表格
        
        Returns:
            结果摘要DataFrame
        """
        if not self.results:
            return pd.DataFrame()
        
        summary_data = []
        for model_name, result in self.results.items():
            metrics = result['metrics']
            summary_data.append({
                '模型': model_name,
                '准确率': f"{metrics['accuracy']:.4f}",
                '精确率': f"{metrics['precision']:.4f}",
                '召回率': f"{metrics['recall']:.4f}",
                'F1分数': f"{metrics['f1']:.4f}",
                'CV准确率': f"{metrics.get('cv_accuracy_mean', 0):.4f} ± {metrics.get('cv_accuracy_std', 0):.4f}",
                'CV F1': f"{metrics.get('cv_f1_mean', 0):.4f} ± {metrics.get('cv_f1_std', 0):.4f}"
            })
        
        return pd.DataFrame(summary_data)


if __name__ == "__main__":
    from data_processor import DataProcessor
    import os
    
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_data.csv')
    
    if os.path.exists(data_path):
        processor = DataProcessor(target_column='churn')
        df = processor.load_data(data_path)
        df_clean = processor.clean_data(df)
        X, y = processor.fit_transform(df_clean)
        X_train, X_test, y_train, y_test = processor.split_data(X, y)
        
        trainer = ModelTrainer()
        trainer.train_all_models(X_train, y_train, X_test, y_test)
        
        print("\n结果摘要:")
        print(trainer.get_results_summary())
        
        best_name, best_model, _ = trainer.get_best_model()
        print(f"\n最佳模型: {best_name}")
    else:
        print(f"数据文件不存在: {data_path}")
