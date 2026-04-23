"""
数据处理模块
包含数据生成、读取、清洗和特征处理功能
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os


def generate_sample_data(n_samples: int = 200, save_path: str = 'data/sample_data.csv') -> pd.DataFrame:
    """
    生成示例分类数据集（二分类）
    模拟客户流失预测场景，适合小样本场景
    
    参数:
        n_samples: 样本数量
        save_path: 保存路径
        
    返回:
        生成的DataFrame
    """
    np.random.seed(42)
    
    data = {
        '年龄': np.random.randint(18, 70, n_samples),
        '月消费': np.random.uniform(30, 200, n_samples).round(2),
        '在网时长': np.random.randint(1, 60, n_samples),
        '服务呼叫次数': np.random.randint(0, 20, n_samples),
        '是否使用套餐A': np.random.randint(0, 2, n_samples),
        '是否使用套餐B': np.random.randint(0, 2, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # 构造目标变量：基于特征的线性组合加噪声
    z = (0.02 * df['年龄'] - 0.005 * df['月消费'] - 0.03 * df['在网时长'] + 
         0.08 * df['服务呼叫次数'] - 0.5 + np.random.normal(0, 0.3, n_samples))
    df['是否流失'] = (z > 0).astype(int)
    
    # 人为添加一些空值（模拟真实数据）
    mask = np.random.choice([True, False], size=n_samples, p=[0.05, 0.95])
    df.loc[mask, '月消费'] = np.nan
    
    # 确保目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"示例数据已保存至: {save_path}")
    print(f"数据集大小: {df.shape}")
    print(f"正样本比例: {df['是否流失'].mean():.2%}")
    
    return df


def load_data(file_path: str = 'data/sample_data.csv') -> pd.DataFrame:
    """
    读取CSV数据文件
    
    参数:
        file_path: 数据文件路径
        
    返回:
        读取的DataFrame
    """
    if not os.path.exists(file_path):
        print(f"文件 {file_path} 不存在，正在生成示例数据...")
        return generate_sample_data(save_path=file_path)
    
    df = pd.read_csv(file_path, encoding='utf-8-sig')
    print(f"成功读取数据: {file_path}, 形状: {df.shape}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    数据清洗：处理空值、异常值
    
    参数:
        df: 原始DataFrame
        
    返回:
        清洗后的DataFrame
    """
    df_clean = df.copy()
    
    # 统计空值
    null_counts = df_clean.isnull().sum()
    if null_counts.sum() > 0:
        print("处理空值前:")
        print(null_counts[null_counts > 0])
        
        # 数值型字段用中位数填充（对小样本更稳健）
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df_clean[col].isnull().sum() > 0:
                median_val = df_clean[col].median()
                df_clean[col] = df_clean[col].fillna(median_val)
                print(f"  {col}: 用中位数 {median_val:.2f} 填充空值")
    
    print(f"数据清洗完成，剩余空值数: {df_clean.isnull().sum().sum()}")
    return df_clean


def process_features(df: pd.DataFrame, target_col: str = '是否流失', 
                     test_size: float = 0.3, random_state: int = 42) -> tuple:
    """
    特征处理：标准化、划分数据集
    
    参数:
        df: 清洗后的DataFrame
        target_col: 目标列名
        test_size: 测试集比例
        random_state: 随机种子（保证小样本结果可复现）
        
    返回:
        X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names
    """
    # 分离特征和目标
    feature_cols = [col for col in df.columns if col != target_col]
    X = df[feature_cols]
    y = df[target_col]
    
    print(f"特征列: {feature_cols}")
    print(f"目标列: {target_col}")
    
    # 分层划分训练集测试集（小样本下保证类别分布一致）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, 
        stratify=y, shuffle=True
    )
    
    print(f"训练集大小: {X_train.shape[0]}, 测试集大小: {X_test.shape[0]}")
    print(f"训练集正样本比例: {y_train.mean():.2%}")
    print(f"测试集正样本比例: {y_test.mean():.2%}")
    
    # 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("特征标准化完成")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_cols


if __name__ == '__main__':
    # 模块测试
    df = load_data()
    print("\n原始数据前5行:")
    print(df.head())
    
    df_clean = clean_data(df)
    result = process_features(df_clean)
    print("\n特征处理完成!")
