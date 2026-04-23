"""
数据生成模块
自动生成客户流失预测的示例数据集
"""

import pandas as pd
import numpy as np
from pathlib import Path


def generate_customer_data(n_samples=1000, random_state=42, output_path=None):
    """
    生成客户流失预测数据集
    
    参数:
        n_samples: 样本数量，默认1000
        random_state: 随机种子，保证可重复性
        output_path: 数据保存路径，默认保存到data目录
        
    返回:
        DataFrame: 生成的数据集
    """
    np.random.seed(random_state)
    
    # 生成客户ID
    customer_ids = [f'CUST_{i:06d}' for i in range(1, n_samples + 1)]
    
    # 生成特征数据
    data = {
        'customer_id': customer_ids,
        'tenure': np.random.randint(0, 73, n_samples),  # 客户 tenure (月)
        'monthly_charges': np.random.uniform(18, 120, n_samples).round(2),  # 月消费
        'total_charges': np.zeros(n_samples),  # 总消费，稍后计算
        'age': np.random.randint(18, 80, n_samples),  # 年龄
        'contract_months': np.random.choice([1, 12, 24], n_samples, p=[0.45, 0.35, 0.20]),  # 合同期限
        'num_support_tickets': np.random.poisson(2, n_samples),  # 支持工单数
        'num_products': np.random.randint(1, 5, n_samples),  # 产品数量
        'has_premium_support': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),  # 是否高级支持
        'payment_delay_days': np.random.exponential(5, n_samples).astype(int),  # 付款延迟天数
        'satisfaction_score': np.random.uniform(1, 10, n_samples).round(1),  # 满意度评分
    }
    
    df = pd.DataFrame(data)
    
    # 计算总消费 (tenure * monthly_charges + 随机波动)
    df['total_charges'] = (df['tenure'] * df['monthly_charges'] * 
                          (1 + np.random.normal(0, 0.1, n_samples))).round(2)
    
    # 添加类别特征
    df['gender'] = np.random.choice(['Male', 'Female'], n_samples)
    df['internet_service'] = np.random.choice(['DSL', 'Fiber', 'No'], n_samples, p=[0.35, 0.45, 0.20])
    
    # 生成目标变量 (churn) - 基于规则使其有业务逻辑
    churn_prob = (
        0.1 +  # 基础概率
        0.002 * df['payment_delay_days'] +  # 付款延迟增加流失概率
        0.003 * df['num_support_tickets'] +  # 工单多增加流失概率
        0.05 * (df['contract_months'] == 1).astype(float) +  # 月付客户更易流失
        0.02 * (10 - df['satisfaction_score']) +  # 满意度低增加流失
        0.001 * (df['tenure'] < 12).astype(float) * (12 - df['tenure'])  # 新客户更易流失
    )
    
    # 确保概率在合理范围内
    churn_prob = np.clip(churn_prob, 0.05, 0.95)
    df['churn'] = (np.random.random(n_samples) < churn_prob).astype(int)
    
    # 添加一些缺失值（模拟真实数据场景）- 约5%的缺失
    missing_cols = ['satisfaction_score', 'payment_delay_days', 'age']
    for col in missing_cols:
        mask = np.random.random(n_samples) < 0.05
        df.loc[mask, col] = np.nan
    
    # 调整列顺序
    column_order = [
        'customer_id', 'gender', 'age', 'tenure', 'contract_months',
        'monthly_charges', 'total_charges', 'num_products',
        'has_premium_support', 'internet_service', 'num_support_tickets',
        'payment_delay_days', 'satisfaction_score', 'churn'
    ]
    df = df[column_order]
    
    # 保存数据
    if output_path is None:
        output_path = Path(__file__).parent.parent / 'data' / 'customer_churn.csv'
    else:
        output_path = Path(output_path)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"数据已生成并保存到: {output_path}")
    print(f"总样本数: {len(df)}, 流失客户: {df['churn'].sum()} ({df['churn'].mean()*100:.1f}%)")
    
    return df


def load_data(data_path=None):
    """
    加载数据集，如果不存在则自动生成
    
    参数:
        data_path: 数据文件路径，默认从data目录加载
        
    返回:
        DataFrame: 数据集
    """
    if data_path is None:
        data_path = Path(__file__).parent.parent / 'data' / 'customer_churn.csv'
    else:
        data_path = Path(data_path)
    
    if data_path.exists():
        df = pd.read_csv(data_path, encoding='utf-8')
        print(f"已加载数据: {data_path}, 样本数: {len(df)}")
        return df
    else:
        print("数据文件不存在，正在生成示例数据...")
        return generate_customer_data(output_path=data_path)


if __name__ == '__main__':
    # 测试数据生成
    df = generate_customer_data(n_samples=1000)
    print("\n数据预览:")
    print(df.head())
    print("\n数据统计:")
    print(df.describe())
    print("\n流失分布:")
    print(df['churn'].value_counts())
