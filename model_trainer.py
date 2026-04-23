"""
模型训练与评估模块
支持逻辑回归和随机森林，包含完整评估指标和可视化
"""
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def train_logistic_regression(X_train: np.ndarray, y_train: np.ndarray,
                              random_state: int = 42) -> LogisticRegression:
    """
    训练逻辑回归模型（小样本优化版本）
    
    参数:
        X_train: 训练集特征
        y_train: 训练集标签
        random_state: 随机种子
        
    返回:
        训练好的逻辑回归模型
    """
    print("\n" + "="*50)
    print("开始训练逻辑回归模型...")
    
    # 小样本场景：使用liblinear求解器，L2正则化防止过拟合
    model = LogisticRegression(
        solver='liblinear',
        C=1.0,
        l1_ratio=0,  # l1_ratio=0 对应 L2 正则化
        class_weight='balanced',  # 处理类别不平衡
        random_state=random_state,
        max_iter=1000
    )
    
    model.fit(X_train, y_train)
    print("逻辑回归模型训练完成!")
    
    return model


def train_random_forest(X_train: np.ndarray, y_train: np.ndarray,
                        random_state: int = 42) -> RandomForestClassifier:
    """
    训练随机森林模型（小样本优化版本）
    
    参数:
        X_train: 训练集特征
        y_train: 训练集标签
        random_state: 随机种子
        
    返回:
        训练好的随机森林模型
    """
    print("\n" + "="*50)
    print("开始训练随机森林模型...")
    
    # 小样本场景：限制树深度，减少树数量，使用bootstrap采样
    model = RandomForestClassifier(
        n_estimators=50,  # 较少的树数量
        max_depth=5,      # 限制深度防止过拟合
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',
        bootstrap=True,
        random_state=random_state,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    print("随机森林模型训练完成!")
    
    return model


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, 
                   model_name: str, save_dir: str = 'results') -> dict:
    """
    模型评估：计算各项指标并生成可视化图表
    
    参数:
        model: 训练好的模型
        X_test: 测试集特征
        y_test: 测试集标签
        model_name: 模型名称
        save_dir: 结果保存目录
        
    返回:
        包含各项评估指标的字典
    """
    print(f"\n评估 {model_name} 模型...")
    print("-" * 40)
    
    os.makedirs(save_dir, exist_ok=True)
    
    # 预测
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # 计算评估指标
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0)
    }
    
    # 打印评估结果
    print(f"准确率 (Accuracy):  {metrics['accuracy']:.4f}")
    print(f"精确率 (Precision): {metrics['precision']:.4f}")
    print(f"召回率 (Recall):    {metrics['recall']:.4f}")
    print(f"F1分数:             {metrics['f1']:.4f}")
    
    # 生成混淆矩阵图
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['未流失', '已流失']
    )
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 混淆矩阵
    disp.plot(ax=ax1, cmap='Blues', values_format='d')
    ax1.set_title(f'{model_name} - 混淆矩阵')
    
    # ROC曲线
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    ax2.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC曲线 (AUC = {roc_auc:.3f})')
    ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('假阳性率')
    ax2.set_ylabel('真阳性率')
    ax2.set_title(f'{model_name} - ROC曲线')
    ax2.legend(loc="lower right")
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{model_name}_evaluation.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"评估图表已保存至: {save_dir}/{model_name}_evaluation.png")
    
    return metrics


def save_model(model, scaler, feature_names: list, model_name: str, 
               save_dir: str = 'models') -> str:
    """
    保存模型、标准化器和特征名称
    
    参数:
        model: 训练好的模型
        scaler: StandardScaler对象
        feature_names: 特征名称列表
        model_name: 模型名称
        save_dir: 保存目录
        
    返回:
        保存的模型文件路径
    """
    os.makedirs(save_dir, exist_ok=True)
    
    model_path = f'{save_dir}/{model_name}.pkl'
    
    # 打包保存所有必要信息
    model_package = {
        'model': model,
        'scaler': scaler,
        'feature_names': feature_names
    }
    
    joblib.dump(model_package, model_path)
    print(f"\n模型已保存至: {model_path}")
    
    return model_path


def load_model(model_path: str):
    """
    加载模型包
    
    参数:
        model_path: 模型文件路径
        
    返回:
        model, scaler, feature_names
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    model_package = joblib.load(model_path)
    
    print(f"成功加载模型: {model_path}")
    print(f"包含特征: {model_package['feature_names']}")
    
    return (
        model_package['model'],
        model_package['scaler'],
        model_package['feature_names']
    )


def predict_sample(model, scaler, feature_names: list, sample: dict) -> dict:
    """
    对单个样本进行预测
    
    参数:
        model: 训练好的模型
        scaler: StandardScaler对象
        feature_names: 特征名称列表
        sample: 样本特征字典
        
    返回:
        预测结果字典
    """
    # 按照特征名称顺序构造样本向量
    sample_vector = np.array([[sample[feat] for feat in feature_names]])
    
    # 标准化
    sample_scaled = scaler.transform(sample_vector)
    
    # 预测
    prediction = model.predict(sample_scaled)[0]
    probability = model.predict_proba(sample_scaled)[0]
    
    result = {
        '预测类别': int(prediction),
        '类别名称': '已流失' if prediction == 1 else '未流失',
        '未流失概率': round(float(probability[0]), 4),
        '已流失概率': round(float(probability[1]), 4)
    }
    
    return result


if __name__ == '__main__':
    # 模块测试
    from data_processor import load_data, clean_data, process_features
    
    df = load_data()
    df_clean = clean_data(df)
    X_train, X_test, y_train, y_test, scaler, features = process_features(df_clean)
    
    lr_model = train_logistic_regression(X_train, y_train)
    lr_metrics = evaluate_model(lr_model, X_test, y_test, "逻辑回归")
    
    rf_model = train_random_forest(X_train, y_train)
    rf_metrics = evaluate_model(rf_model, X_test, y_test, "随机森林")
