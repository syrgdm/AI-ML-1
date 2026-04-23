"""
模型训练模块
实现逻辑回归和随机森林模型，针对小样本场景优化
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
import pickle
from pathlib import Path


class ModelTrainer:
    """
    模型训练器类
    支持逻辑回归和随机森林，针对小样本优化
    """
    
    def __init__(self, model_type='logistic', class_weight='balanced'):
        """
        初始化模型训练器
        
        参数:
            model_type: 模型类型 ('logistic' 或 'random_forest')
            class_weight: 类别权重策略，默认'balanced'处理不平衡数据
        """
        self.model_type = model_type
        self.class_weight = class_weight
        self.model = None
        self.is_trained = False
        self.cv_scores = None
        
        # 初始化模型
        self._init_model()
    
    def _init_model(self):
        """初始化模型"""
        if self.model_type == 'logistic':
            # 逻辑回归：使用L2正则化，适合小样本
            self.model = LogisticRegression(
                penalty='l2',
                C=1.0,
                class_weight=self.class_weight,
                random_state=42,
                max_iter=1000,
                solver='lbfgs'
            )
        elif self.model_type == 'random_forest':
            # 随机森林：限制树的深度防止过拟合，适合小样本
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight=self.class_weight,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")
    
    def train(self, X_train, y_train):
        """
        训练模型
        
        参数:
            X_train: 训练特征
            y_train: 训练标签
            
        返回:
            self
        """
        print(f"\n开始训练 {self.model_type} 模型...")
        print(f"训练样本数: {len(X_train)}, 特征维度: {X_train.shape[1]}")
        
        # 训练模型
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        print(f"模型训练完成!")
        
        # 交叉验证评估（小样本场景）
        self._cross_validate(X_train, y_train)
        
        return self
    
    def _cross_validate(self, X, y, cv=5):
        """
        交叉验证（针对小样本场景）
        
        参数:
            X: 特征
            y: 标签
            cv: 折数
        """
        print(f"\n执行 {cv} 折交叉验证...")
        
        # 使用分层交叉验证
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        
        # 多指标评估
        scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        cv_results = {}
        
        for metric in scoring:
            scores = cross_val_score(self.model, X, y, cv=skf, scoring=metric)
            cv_results[metric] = scores
            print(f"  {metric}: {scores.mean():.4f} (+/- {scores.std()*2:.4f})")
        
        self.cv_scores = cv_results
        
        return cv_results
    
    def predict(self, X):
        """
        预测类别
        
        参数:
            X: 特征
            
        返回:
            array: 预测类别
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用 train()")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        预测概率
        
        参数:
            X: 特征
            
        返回:
            array: 预测概率
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用 train()")
        return self.model.predict_proba(X)
    
    def get_feature_importance(self, feature_names=None):
        """
        获取特征重要性
        
        参数:
            feature_names: 特征名称列表
            
        返回:
            dict: 特征重要性字典
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        if self.model_type == 'logistic':
            importance = np.abs(self.model.coef_[0])
        else:  # random_forest
            importance = self.model.feature_importances_
        
        if feature_names is None:
            feature_names = [f"Feature_{i}" for i in range(len(importance))]
        
        # 排序
        importance_dict = dict(zip(feature_names, importance))
        importance_dict = dict(sorted(importance_dict.items(), 
                                     key=lambda x: x[1], reverse=True))
        
        return importance_dict
    
    def save(self, path):
        """
        保存模型
        
        参数:
            path: 保存路径
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，无法保存")
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'model_type': self.model_type,
                'is_trained': self.is_trained,
                'cv_scores': self.cv_scores
            }, f)
        
        print(f"模型已保存到: {path}")
    
    def load(self, path):
        """
        加载模型
        
        参数:
            path: 模型路径
        """
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        self.model = data['model']
        self.model_type = data['model_type']
        self.is_trained = data['is_trained']
        self.cv_scores = data['cv_scores']
        
        print(f"模型已从 {path} 加载")
        return self


class ModelEnsemble:
    """
    模型集成（针对小样本场景提升稳定性）
    简单投票集成逻辑回归和随机森林
    """
    
    def __init__(self):
        """初始化集成模型"""
        self.models = {}
        self.weights = {'logistic': 0.4, 'random_forest': 0.6}
    
    def add_model(self, name, model):
        """
        添加模型
        
        参数:
            name: 模型名称
            model: 训练好的模型
        """
        self.models[name] = model
    
    def predict(self, X):
        """
        集成预测
        
        参数:
            X: 特征
            
        返回:
            array: 预测结果
        """
        if not self.models:
            raise ValueError("没有可用的模型")
        
        # 获取加权平均概率
        weighted_proba = np.zeros((len(X), 2))
        
        for name, model in self.models.items():
            weight = self.weights.get(name, 0.5)
            proba = model.predict_proba(X)
            weighted_proba += weight * proba
        
        # 归一化
        weighted_proba = weighted_proba / sum(self.weights.values())
        
        # 取概率最大的类别
        return np.argmax(weighted_proba, axis=1)
    
    def predict_proba(self, X):
        """
        集成预测概率
        
        参数:
            X: 特征
            
        返回:
            array: 预测概率
        """
        if not self.models:
            raise ValueError("没有可用的模型")
        
        weighted_proba = np.zeros((len(X), 2))
        
        for name, model in self.models.items():
            weight = self.weights.get(name, 0.5)
            proba = model.predict_proba(X)
            weighted_proba += weight * proba
        
        return weighted_proba / sum(self.weights.values())


def train_multiple_models(X_train, y_train, X_val=None, y_val=None):
    """
    训练多个模型并返回最佳模型
    
    参数:
        X_train: 训练特征
        y_train: 训练标签
        X_val: 验证特征（可选）
        y_val: 验证标签（可选）
        
    返回:
        dict: 训练好的模型字典
    """
    models = {}
    
    # 训练逻辑回归
    print("\n" + "=" * 50)
    print("训练逻辑回归模型...")
    lr_trainer = ModelTrainer(model_type='logistic')
    lr_trainer.train(X_train, y_train)
    models['logistic'] = lr_trainer
    
    # 训练随机森林
    print("\n" + "=" * 50)
    print("训练随机森林模型...")
    rf_trainer = ModelTrainer(model_type='random_forest')
    rf_trainer.train(X_train, y_train)
    models['random_forest'] = rf_trainer
    
    print("\n" + "=" * 50)
    print("所有模型训练完成!")
    
    return models


if __name__ == '__main__':
    # 测试模型训练
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from generate_data import generate_customer_data
    from data_processor import DataProcessor, split_data
    
    # 生成数据
    df = generate_customer_data(n_samples=500)
    
    # 预处理
    processor = DataProcessor()
    X, y = processor.fit_transform(df)
    
    # 划分数据
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # 训练多个模型
    models = train_multiple_models(X_train, y_train)
    
    print("\n测试通过!")
