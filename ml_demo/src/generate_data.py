"""
生成示例数据集
用于演示客户流失预测场景
"""

import pandas as pd
import numpy as np
import os


def generate_sample_data(
    n_samples: int = 300,
    output_path: str = None,
    random_state: int = 42
) -> pd.DataFrame:
    """
    生成客户流失预测示例数据
    
    Args:
        n_samples: 样本数量
        output_path: 输出文件路径，如果为None则不保存
        random_state: 随机种子
    
    Returns:
        生成的DataFrame
    """
    np.random.seed(random_state)
    
    age = np.random.randint(18, 70, n_samples)
    income = np.random.normal(50000, 15000, n_samples)
    income = np.clip(income, 20000, 120000)
    usage_days = np.random.randint(1, 365, n_samples)
    monthly_spend = np.random.normal(100, 50, n_samples)
    monthly_spend = np.clip(monthly_spend, 10, 300)
    support_calls = np.random.poisson(2, n_samples)
    support_calls = np.clip(support_calls, 0, 15)
    
    satisfaction_score = np.random.randint(1, 11, n_samples)
    
    contract_type = np.random.choice(['月付', '年付', '两年'], n_samples, p=[0.5, 0.3, 0.2])
    
    missing_indices = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)
    satisfaction_score_with_nan = satisfaction_score.astype(float)
    satisfaction_score_with_nan[missing_indices] = np.nan
    
    churn_prob = (
        0.3 * (age < 30).astype(float) +
        0.2 * (income < 40000).astype(float) +
        0.3 * (support_calls > 3).astype(float) +
        0.25 * (satisfaction_score < 5).astype(float) +
        0.2 * (contract_type == '月付').astype(float) +
        np.random.normal(0, 0.1, n_samples)
    )
    churn_prob = np.clip(churn_prob, 0, 1)
    churn = (churn_prob > 0.5).astype(int)
    
    df = pd.DataFrame({
        'age': age,
        'income': income.round(2),
        'usage_days': usage_days,
        'monthly_spend': monthly_spend.round(2),
        'support_calls': support_calls,
        'satisfaction_score': satisfaction_score_with_nan,
        'contract_type': contract_type,
        'churn': churn
    })
    
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False, encoding='utf-8')
        print(f"数据已保存到: {output_path}")
    
    return df


if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_data.csv')
    df = generate_sample_data(n_samples=300, output_path=data_path)
    print(f"\n数据集概览:")
    print(f"样本数量: {len(df)}")
    print(f"特征数量: {len(df.columns) - 1}")
    print(f"流失率: {df['churn'].mean():.2%}")
    print(f"\n前5行数据:")
    print(df.head())
    print(f"\n数据统计:")
    print(df.describe())
