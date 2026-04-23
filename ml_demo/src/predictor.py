"""
预测器模块
提供模型加载和单样本预测功能
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle


class Predictor:
    """
    预测器类
    封装模型加载、预处理和预测功能
    """
    
    def __init__(self, model_path=None, processor_path=None):
        """
        初始化预测器
        
        参数:
            model_path: 模型文件路径
            processor_path: 预处理器文件路径
        """
        self.model = None
        self.processor = None
        self.model_type = None
        self.is_ready = False
        
        if model_path and processor_path:
            self.load(model_path, processor_path)
    
    def load(self, model_path, processor_path):
        """
        加载模型和预处理器
        
        参数:
            model_path: 模型文件路径
            processor_path: 预处理器文件路径
        """
        print(f"正在加载模型...")
        
        # 加载模型
        model_path = Path(model_path)
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        if isinstance(model_data, dict) and 'model' in model_data:
            self.model = model_data['model']
            self.model_type = model_data.get('model_type', 'unknown')
        else:
            self.model = model_data
        
        print(f"  模型已加载: {model_path.name} (类型: {self.model_type})")
        
        # 加载预处理器
        processor_path = Path(processor_path)
        with open(processor_path, 'rb') as f:
            processor_data = pickle.load(f)
        
        # 重建预处理器
        from .data_processor import DataProcessor
        self.processor = DataProcessor()
        self.processor.scaler = processor_data['scaler']
        self.processor.label_encoders = processor_data['label_encoders']
        self.processor.feature_columns = processor_data['feature_columns']
        self.processor.numeric_columns = processor_data['numeric_columns']
        self.processor.categorical_columns = processor_data['categorical_columns']
        self.processor.target_column = processor_data['target_column']
        
        print(f"  预处理器已加载: {processor_path.name}")
        
        self.is_ready = True
        print("预测器准备就绪!")
        
        return self
    
    def predict(self, input_data):
        """
        单条或多条数据预测
        
        参数:
            input_data: dict(单条) 或 DataFrame(多条)
            
        返回:
            dict: 预测结果
        """
        if not self.is_ready:
            raise ValueError("预测器未初始化，请先调用 load()")
        
        # 转换为DataFrame
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        elif isinstance(input_data, pd.DataFrame):
            df = input_data.copy()
        else:
            raise ValueError(f"不支持的输入类型: {type(input_data)}")
        
        # 预处理
        X = self.processor.transform(df)
        
        # 预测
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        # 构建结果
        results = []
        for i in range(len(df)):
            result = {
                'customer_id': df.iloc[i].get('customer_id', f'SAMPLE_{i+1}'),
                'churn_prediction': int(predictions[i]),
                'churn_probability': float(probabilities[i][1]),
                'retain_probability': float(probabilities[i][0]),
                'risk_level': self._get_risk_level(probabilities[i][1])
            }
            results.append(result)
        
        # 单条返回字典，多条返回列表
        if len(results) == 1:
            return results[0]
        return results
    
    def predict_batch(self, df):
        """
        批量预测
        
        参数:
            df: DataFrame
            
        返回:
            DataFrame: 带预测结果的数据框
        """
        if not self.is_ready:
            raise ValueError("预测器未初始化，请先调用 load()")
        
        # 预处理
        X = self.processor.transform(df)
        
        # 预测
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        # 添加到数据框
        df_result = df.copy()
        df_result['churn_prediction'] = predictions
        df_result['churn_probability'] = probabilities[:, 1]
        df_result['risk_level'] = df_result['churn_probability'].apply(
            lambda p: self._get_risk_level(p)
        )
        
        return df_result
    
    def _get_risk_level(self, probability):
        """
        根据概率确定风险等级
        
        参数:
            probability: 流失概率
            
        返回:
            str: 风险等级
        """
        if probability < 0.3:
            return "低风险"
        elif probability < 0.6:
            return "中风险"
        elif probability < 0.8:
            return "高风险"
        else:
            return "极高风险"
    
    def explain_prediction(self, input_data):
        """
        简单解释预测结果
        
        参数:
            input_data: dict 单条数据
            
        返回:
            dict: 解释信息
        """
        result = self.predict(input_data)
        
        explanation = {
            'prediction': '流失' if result['churn_prediction'] == 1 else '留存',
            'confidence': f"{max(result['churn_probability'], result['retain_probability'])*100:.1f}%",
            'risk_level': result['risk_level'],
            'recommendation': self._get_recommendation(result['churn_probability'])
        }
        
        return explanation
    
    def _get_recommendation(self, probability):
        """
        根据概率给出建议
        
        参数:
            probability: 流失概率
            
        返回:
            str: 建议
        """
        if probability < 0.3:
            return "客户较为稳定，继续保持现有服务"
        elif probability < 0.6:
            return "建议关注客户满意度，适当提供优惠"
        elif probability < 0.8:
            return "高风险客户，建议主动联系并提供挽留方案"
        else:
            return "极高风险，立即安排客户经理跟进"


def create_predictor(model_name='random_forest'):
    """
    便捷函数：创建预配置好的预测器
    
    参数:
        model_name: 模型名称 (logistic 或 random_forest)
        
    返回:
        Predictor: 预测器实例
    """
    base_path = Path(__file__).parent.parent
    
    model_path = base_path / 'models' / f'{model_name}_model.pkl'
    processor_path = base_path / 'models' / 'processor.pkl'
    
    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    if not processor_path.exists():
        raise FileNotFoundError(f"预处理器文件不存在: {processor_path}")
    
    return Predictor(model_path, processor_path)


if __name__ == '__main__':
    # 测试预测器
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    
    # 首先训练并保存模型
    print("=" * 60)
    print("测试预测器功能")
    print("=" * 60)
    
    from generate_data import generate_customer_data
    from data_processor import DataProcessor, split_data
    from model_trainer import ModelTrainer
    
    # 生成数据
    df = generate_customer_data(n_samples=500)
    
    # 预处理
    processor = DataProcessor()
    X, y = processor.fit_transform(df)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
    
    # 训练模型
    trainer = ModelTrainer(model_type='logistic')
    trainer.train(X_train, y_train)
    
    # 保存模型和预处理器
    base_path = Path(__file__).parent.parent
    model_path = base_path / 'models' / 'test_model.pkl'
    processor_path = base_path / 'models' / 'test_processor.pkl'
    
    trainer.save(model_path)
    processor.save(processor_path)
    
    # 测试预测器
    predictor = Predictor(model_path, processor_path)
    
    # 单条预测
    sample = df.iloc[0].to_dict()
    print("\n【单条预测测试】")
    print(f"输入样本: {sample}")
    result = predictor.predict(sample)
    print(f"预测结果: {result}")
    
    # 批量预测
    print("\n【批量预测测试】")
    results = predictor.predict_batch(df.head(5))
    print(results[['customer_id', 'churn_prediction', 'churn_probability', 'risk_level']])
    
    print("\n测试通过!")
