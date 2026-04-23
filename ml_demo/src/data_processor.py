"""
数据处理模块
包含数据读取、清洗、特征工程和预处理功能
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from pathlib import Path
import pickle


class DataProcessor:
    """
    数据处理器类
    负责数据清洗、特征工程和标准化
    """
    
    def __init__(self):
        """初始化数据处理器"""
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None
        self.target_column = 'churn'
        self.numeric_columns = None
        self.categorical_columns = None
        
    def identify_column_types(self, df):
        """
        识别数值型和分类型列
        
        参数:
            df: 输入数据框
            
        返回:
            tuple: (数值型列列表, 分类型列列表)
        """
        # 排除ID列和目标列
        exclude_cols = ['customer_id', self.target_column]
        
        numeric_cols = []
        categorical_cols = []
        
        for col in df.columns:
            if col in exclude_cols:
                continue
            if df[col].dtype in ['int64', 'float64']:
                numeric_cols.append(col)
            else:
                categorical_cols.append(col)
        
        return numeric_cols, categorical_cols
    
    def handle_missing_values(self, df):
        """
        处理缺失值
        - 数值型：用中位数填充
        - 分类型：用众数填充
        
        参数:
            df: 输入数据框
            
        返回:
            DataFrame: 处理后的数据框
        """
        df_cleaned = df.copy()
        
        for col in df_cleaned.columns:
            if df_cleaned[col].isnull().sum() > 0:
                missing_count = df_cleaned[col].isnull().sum()
                missing_pct = missing_count / len(df_cleaned) * 100
                
                if df_cleaned[col].dtype in ['int64', 'float64']:
                    # 数值型用中位数填充
                    fill_value = df_cleaned[col].median()
                    df_cleaned[col] = df_cleaned[col].fillna(fill_value)
                    print(f"列 '{col}': 用中位数 {fill_value:.2f} 填充 {missing_count} 个缺失值 ({missing_pct:.1f}%)")
                else:
                    # 分类型用众数填充
                    fill_value = df_cleaned[col].mode()[0] if not df_cleaned[col].mode().empty else 'Unknown'
                    df_cleaned[col] = df_cleaned[col].fillna(fill_value)
                    print(f"列 '{col}': 用众数 '{fill_value}' 填充 {missing_count} 个缺失值 ({missing_pct:.1f}%)")
        
        # 确保没有 NaN
        if df_cleaned.isnull().sum().sum() > 0:
            remaining = df_cleaned.isnull().sum()
            remaining = remaining[remaining > 0]
            print(f"  警告: 仍有缺失值: {remaining.to_dict()}")
            df_cleaned = df_cleaned.fillna(0)
        
        return df_cleaned
    
    def encode_categorical(self, df, fit=True):
        """
        编码分类型特征
        
        参数:
            df: 输入数据框
            fit: 是否拟合新的编码器
            
        返回:
            DataFrame: 编码后的数据框
        """
        df_encoded = df.copy()
        
        for col in self.categorical_columns:
            if col not in df_encoded.columns:
                continue
                
            if fit:
                # 训练模式：创建并拟合编码器
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                self.label_encoders[col] = le
            else:
                # 预测模式：使用已保存的编码器
                le = self.label_encoders.get(col)
                if le:
                    # 处理未见过的类别
                    df_encoded[col] = df_encoded[col].astype(str).apply(
                        lambda x: x if x in le.classes_ else le.classes_[0]
                    )
                    df_encoded[col] = le.transform(df_encoded[col])
        
        return df_encoded
    
    def prepare_features(self, df, fit=True):
        """
        准备特征矩阵
        
        参数:
            df: 输入数据框
            fit: 是否拟合新的标准化器
            
        返回:
            array: 特征矩阵
        """
        # 选择特征列（排除ID和目标）
        feature_cols = [col for col in df.columns 
                       if col not in ['customer_id', self.target_column]]
        
        X = df[feature_cols].values
        
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def fit_transform(self, df):
        """
        拟合并转换训练数据
        
        参数:
            df: 输入数据框
            
        返回:
            tuple: (X, y) 特征矩阵和目标向量
        """
        print("=" * 50)
        print("开始数据预处理...")
        print("=" * 50)
        
        # 1. 识别列类型
        self.numeric_columns, self.categorical_columns = self.identify_column_types(df)
        print(f"\n识别到 {len(self.numeric_columns)} 个数值型特征, {len(self.categorical_columns)} 个分类型特征")
        
        # 2. 处理缺失值
        print("\n【1/4】处理缺失值...")
        df_cleaned = self.handle_missing_values(df)
        
        # 3. 编码分类特征
        print("\n【2/4】编码分类型特征...")
        df_encoded = self.encode_categorical(df_cleaned, fit=True)
        
        # 4. 准备特征
        print("\n【3/4】标准化特征...")
        X = self.prepare_features(df_encoded, fit=True)
        
        # 5. 获取目标
        print("\n【4/4】提取目标变量...")
        y = df_encoded[self.target_column].values if self.target_column in df_encoded.columns else None
        
        self.feature_columns = [col for col in df_encoded.columns 
                               if col not in ['customer_id', self.target_column]]
        
        print(f"\n预处理完成! 特征维度: {X.shape}, 目标维度: {y.shape if y is not None else None}")
        print("=" * 50)
        
        return X, y
    
    def transform(self, df):
        """
        转换新数据（用于预测）
        
        参数:
            df: 输入数据框
            
        返回:
            array: 特征矩阵
        """
        # 处理缺失值
        df_cleaned = self.handle_missing_values(df)
        
        # 编码分类特征
        df_encoded = self.encode_categorical(df_cleaned, fit=False)
        
        # 准备特征
        X = self.prepare_features(df_encoded, fit=False)
        
        return X
    
    def save(self, path):
        """
        保存预处理器
        
        参数:
            path: 保存路径
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'label_encoders': self.label_encoders,
                'feature_columns': self.feature_columns,
                'numeric_columns': self.numeric_columns,
                'categorical_columns': self.categorical_columns,
                'target_column': self.target_column
            }, f)
        print(f"预处理器已保存到: {path}")
    
    def load(self, path):
        """
        加载预处理器
        
        参数:
            path: 加载路径
        """
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        self.scaler = data['scaler']
        self.label_encoders = data['label_encoders']
        self.feature_columns = data['feature_columns']
        self.numeric_columns = data['numeric_columns']
        self.categorical_columns = data['categorical_columns']
        self.target_column = data['target_column']
        print(f"预处理器已从 {path} 加载")


def split_data(X, y, test_size=0.2, random_state=42):
    """
    划分训练集和测试集
    
    参数:
        X: 特征矩阵
        y: 目标向量
        test_size: 测试集比例
        random_state: 随机种子
        
    返回:
        tuple: (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"\n数据集划分:")
    print(f"  训练集: {len(X_train)} 样本 ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  测试集: {len(X_test)} 样本 ({len(X_test)/len(X)*100:.1f}%)")
    print(f"  训练集流失率: {y_train.mean()*100:.1f}%")
    print(f"  测试集流失率: {y_test.mean()*100:.1f}%")
    
    return X_train, X_test, y_train, y_test


if __name__ == '__main__':
    # 测试数据处理器
    from generate_data import generate_customer_data
    
    # 生成测试数据
    df = generate_customer_data(n_samples=500)
    
    # 测试预处理流程
    processor = DataProcessor()
    X, y = processor.fit_transform(df)
    
    # 划分数据
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    print("\n测试通过!")
