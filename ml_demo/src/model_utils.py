"""
模型保存与加载模块
支持模型持久化和新样本预测
"""

import joblib
import os
import json
import pandas as pd
import numpy as np
from typing import Any, Dict, Optional
from datetime import datetime


class ModelManager:
    """
    模型管理类
    负责模型的保存、加载和预测
    """
    
    def __init__(self, models_dir: str = None):
        """
        初始化模型管理器
        
        Args:
            models_dir: 模型保存目录
        """
        if models_dir is None:
            models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
        self.models_dir = models_dir
        os.makedirs(self.models_dir, exist_ok=True)
        
        self.model = None
        self.data_processor = None
        self.model_info: Dict[str, Any] = {}
    
    def save_model(
        self,
        model: Any,
        model_name: str,
        data_processor: Any = None,
        metrics: Dict[str, float] = None
    ) -> str:
        """
        保存模型到本地
        
        Args:
            model: 模型对象
            model_name: 模型名称
            data_processor: 数据处理器对象
            metrics: 模型评估指标
        
        Returns:
            模型文件路径
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_filename = f"{model_name}_{timestamp}.joblib"
        model_path = os.path.join(self.models_dir, model_filename)
        
        save_data = {
            'model': model,
            'model_name': model_name,
            'timestamp': timestamp,
            'metrics': metrics or {}
        }
        
        if data_processor is not None:
            save_data['data_processor'] = data_processor
        
        joblib.dump(save_data, model_path)
        print(f"模型已保存: {model_path}")
        
        info_path = os.path.join(self.models_dir, f"{model_name}_{timestamp}_info.json")
        info_data = {
            'model_name': model_name,
            'timestamp': timestamp,
            'model_file': model_filename,
            'metrics': metrics or {},
            'created_at': datetime.now().isoformat()
        }
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(info_data, f, ensure_ascii=False, indent=2)
        
        return model_path
    
    def load_model(self, model_path: str = None, model_name: str = None) -> bool:
        """
        加载模型
        
        Args:
            model_path: 模型文件路径
            model_name: 模型名称（用于自动查找最新模型）
        
        Returns:
            是否加载成功
        """
        if model_path is None and model_name is not None:
            model_path = self._find_latest_model(model_name)
        
        if model_path is None:
            raise ValueError("请提供 model_path 或 model_name")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        save_data = joblib.load(model_path)
        
        self.model = save_data['model']
        self.model_info = {
            'model_name': save_data.get('model_name', 'unknown'),
            'timestamp': save_data.get('timestamp', ''),
            'metrics': save_data.get('metrics', {})
        }
        
        if 'data_processor' in save_data:
            self.data_processor = save_data['data_processor']
        
        print(f"模型加载成功: {model_path}")
        print(f"模型名称: {self.model_info['model_name']}")
        print(f"创建时间: {self.model_info['timestamp']}")
        
        return True
    
    def _find_latest_model(self, model_name: str) -> Optional[str]:
        """
        查找指定名称的最新模型文件
        
        Args:
            model_name: 模型名称
        
        Returns:
            最新模型文件路径
        """
        model_files = []
        for f in os.listdir(self.models_dir):
            if f.startswith(model_name) and f.endswith('.joblib'):
                model_files.append(f)
        
        if not model_files:
            return None
        
        model_files.sort(reverse=True)
        return os.path.join(self.models_dir, model_files[0])
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        使用加载的模型进行预测
        
        Args:
            X: 特征数据
        
        Returns:
            预测结果
        """
        if self.model is None:
            raise ValueError("请先加载模型")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测概率
        
        Args:
            X: 特征数据
        
        Returns:
            预测概率
        """
        if self.model is None:
            raise ValueError("请先加载模型")
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            raise AttributeError("当前模型不支持概率预测")
    
    def predict_new_sample(
        self,
        sample_data: Dict[str, Any],
        return_proba: bool = True
    ) -> Dict[str, Any]:
        """
        预测新样本
        
        Args:
            sample_data: 样本数据字典
            return_proba: 是否返回概率
        
        Returns:
            预测结果字典
        """
        if self.model is None:
            raise ValueError("请先加载模型")
        
        if self.data_processor is None:
            raise ValueError("模型中未包含数据处理器，无法处理新样本")
        
        df = pd.DataFrame([sample_data])
        
        df_clean = self.data_processor.clean_data(df)
        
        X = self.data_processor.transform(df_clean)
        
        prediction = self.model.predict(X)[0]
        
        result = {
            'prediction': int(prediction),
            'prediction_label': '流失' if prediction == 1 else '未流失'
        }
        
        if return_proba and hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(X)[0]
            result['probability'] = {
                '未流失': float(proba[0]),
                '流失': float(proba[1])
            }
        
        return result
    
    def list_saved_models(self) -> pd.DataFrame:
        """
        列出所有已保存的模型
        
        Returns:
            模型列表DataFrame
        """
        models_info = []
        
        for f in os.listdir(self.models_dir):
            if f.endswith('_info.json'):
                info_path = os.path.join(self.models_dir, f)
                with open(info_path, 'r', encoding='utf-8') as file:
                    info = json.load(file)
                    models_info.append({
                        '模型名称': info.get('model_name', ''),
                        '创建时间': info.get('timestamp', ''),
                        '模型文件': info.get('model_file', ''),
                        '准确率': info.get('metrics', {}).get('accuracy', ''),
                        'F1分数': info.get('metrics', {}).get('f1', '')
                    })
        
        if models_info:
            return pd.DataFrame(models_info)
        else:
            return pd.DataFrame(columns=['模型名称', '创建时间', '模型文件', '准确率', 'F1分数'])
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取当前模型信息
        
        Returns:
            模型信息字典
        """
        return self.model_info


if __name__ == "__main__":
    manager = ModelManager()
    
    print("已保存的模型:")
    print(manager.list_saved_models())
