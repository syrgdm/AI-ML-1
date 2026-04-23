"""
数据处理模块
包含数据读取、清洗、特征处理等功能
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple, Optional, Dict, Any


class DataProcessor:
    """
    数据处理类
    负责数据读取、清洗、特征工程等
    """
    
    def __init__(self, target_column: str = 'churn'):
        """
        初始化数据处理器
        
        Args:
            target_column: 目标列名称
        """
        self.target_column = target_column
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.numeric_columns: list = []
        self.categorical_columns: list = []
        self.feature_columns: list = []
        self._is_fitted = False
    
    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        从CSV文件加载数据
        
        Args:
            file_path: CSV文件路径
        
        Returns:
            加载的DataFrame
        """
        df = pd.read_csv(file_path)
        print(f"数据加载成功: {len(df)} 条记录, {len(df.columns)} 列")
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        数据清洗：处理空值
        
        Args:
            df: 原始数据
        
        Returns:
            清洗后的数据
        """
        df_clean = df.copy()
        
        null_counts = df_clean.isnull().sum()
        if null_counts.sum() > 0:
            print(f"\n空值统计:")
            for col, count in null_counts[null_counts > 0].items():
                print(f"  {col}: {count} ({count/len(df_clean):.1%})")
        
        for col in df_clean.columns:
            if df_clean[col].isnull().sum() > 0:
                if pd.api.types.is_numeric_dtype(df_clean[col]):
                    median_val = df_clean[col].median()
                    df_clean[col] = df_clean[col].fillna(median_val)
                    print(f"数值列 '{col}' 使用中位数 {median_val:.2f} 填充空值")
                else:
                    mode_val = df_clean[col].mode()[0]
                    df_clean[col] = df_clean[col].fillna(mode_val)
                    print(f"分类列 '{col}' 使用众数 '{mode_val}' 填充空值")
        
        print(f"\n数据清洗完成，剩余空值: {df_clean.isnull().sum().sum()}")
        return df_clean
    
    def _identify_columns(self, df: pd.DataFrame) -> None:
        """
        识别数值列和分类列
        
        Args:
            df: 数据框
        """
        exclude_cols = [self.target_column]
        all_cols = [col for col in df.columns if col not in exclude_cols]
        
        self.numeric_columns = df[all_cols].select_dtypes(
            include=['int64', 'float64']
        ).columns.tolist()
        
        self.categorical_columns = df[all_cols].select_dtypes(
            include=['object', 'category']
        ).columns.tolist()
        
        self.feature_columns = self.numeric_columns + self.categorical_columns
        
        print(f"\n特征列识别:")
        print(f"  数值特征: {self.numeric_columns}")
        print(f"  分类特征: {self.categorical_columns}")
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        拟合并转换数据（用于训练集）
        
        Args:
            df: 清洗后的数据
        
        Returns:
            特征DataFrame和目标Series
        """
        self._identify_columns(df)
        
        df_processed = df.copy()
        
        for col in self.categorical_columns:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
            self.label_encoders[col] = le
            print(f"分类列 '{col}' 编码映射: {dict(zip(le.classes_, le.transform(le.classes_)))}")
        
        if self.numeric_columns:
            df_processed[self.numeric_columns] = self.scaler.fit_transform(
                df_processed[self.numeric_columns]
            )
            print(f"\n数值列已标准化: {self.numeric_columns}")
        
        self._is_fitted = True
        
        X = df_processed[self.feature_columns]
        y = df_processed[self.target_column]
        
        return X, y
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        转换数据（用于测试集或新数据）
        
        Args:
            df: 待转换的数据
        
        Returns:
            转换后的特征DataFrame
        """
        if not self._is_fitted:
            raise ValueError("请先调用 fit_transform 方法")
        
        df_processed = df.copy()
        
        for col in self.categorical_columns:
            if col in df_processed.columns:
                le = self.label_encoders[col]
                df_processed[col] = df_processed[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )
        
        if self.numeric_columns:
            df_processed[self.numeric_columns] = self.scaler.transform(
                df_processed[self.numeric_columns]
            )
        
        return df_processed[self.feature_columns]
    
    def split_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
        random_state: int = 42,
        stratify: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        划分训练集和测试集
        
        Args:
            X: 特征数据
            y: 目标数据
            test_size: 测试集比例
            random_state: 随机种子
            stratify: 是否分层抽样
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        stratify_param = y if stratify else None
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_param
        )
        
        print(f"\n数据集划分:")
        print(f"  训练集: {len(X_train)} 样本")
        print(f"  测试集: {len(X_test)} 样本")
        print(f"  训练集正例比例: {y_train.mean():.2%}")
        print(f"  测试集正例比例: {y_test.mean():.2%}")
        
        return X_train, X_test, y_train, y_test
    
    def get_feature_info(self) -> Dict[str, Any]:
        """
        获取特征信息
        
        Returns:
            特征信息字典
        """
        return {
            'numeric_columns': self.numeric_columns,
            'categorical_columns': self.categorical_columns,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'label_encoders': {
                col: dict(zip(le.classes_, le.transform(le.classes_)))
                for col, le in self.label_encoders.items()
            }
        }


if __name__ == "__main__":
    import os
    
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_data.csv')
    
    if os.path.exists(data_path):
        processor = DataProcessor(target_column='churn')
        
        df = processor.load_data(data_path)
        df_clean = processor.clean_data(df)
        X, y = processor.fit_transform(df_clean)
        X_train, X_test, y_train, y_test = processor.split_data(X, y)
        
        print(f"\n特征信息: {processor.get_feature_info()}")
    else:
        print(f"数据文件不存在: {data_path}")
        print("请先运行 generate_data.py 生成示例数据")
