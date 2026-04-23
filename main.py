"""
主程序入口
完整演示机器学习流水线：数据处理 -> 训练 -> 评估 -> 保存 -> 预测
"""
from data_processor import load_data, clean_data, process_features
from model_trainer import (
    train_logistic_regression, train_random_forest,
    evaluate_model, save_model, load_model, predict_sample
)


def main():
    """
    完整机器学习流程演示
    """
    print("=" * 60)
    print("      轻量级机器学习演示项目 - 客户流失预测")
    print("=" * 60)
    
    # ========== 1. 数据读取与清洗 ==========
    print("\n【1/6】数据读取与清洗")
    print("-" * 40)
    
    df = load_data()
    print("\n原始数据概览:")
    print(df.describe().round(2))
    
    df_clean = clean_data(df)
    
    # ========== 2. 特征处理 ==========
    print("\n\n【2/6】特征工程与数据集划分")
    print("-" * 40)
    
    X_train, X_test, y_train, y_test, scaler, feature_names = process_features(df_clean)
    
    # ========== 3. 模型训练 ==========
    print("\n\n【3/6】模型训练")
    print("-" * 40)
    
    # 训练逻辑回归
    lr_model = train_logistic_regression(X_train, y_train)
    
    # 训练随机森林
    rf_model = train_random_forest(X_train, y_train)
    
    # ========== 4. 模型评估 ==========
    print("\n\n【4/6】模型评估")
    print("-" * 40)
    
    lr_metrics = evaluate_model(lr_model, X_test, y_test, "逻辑回归")
    rf_metrics = evaluate_model(rf_model, X_test, y_test, "随机森林")
    
    # 模型对比
    print("\n" + "模型性能对比:")
    print("-" * 40)
    print(f"{'指标':<10} {'逻辑回归':<12} {'随机森林':<12}")
    print("-" * 40)
    for metric in ['accuracy', 'precision', 'recall', 'f1']:
        print(f"{metric:<10} {lr_metrics[metric]:<12.4f} {rf_metrics[metric]:<12.4f}")
    
    # ========== 5. 模型保存 ==========
    print("\n\n【5/6】模型保存")
    print("-" * 40)
    
    save_model(lr_model, scaler, feature_names, "逻辑回归")
    save_model(rf_model, scaler, feature_names, "随机森林")
    
    # ========== 6. 模型加载与预测 ==========
    print("\n\n【6/6】模型加载与新样本预测")
    print("-" * 40)
    
    # 加载随机森林模型
    loaded_model, loaded_scaler, loaded_features = load_model("models/随机森林.pkl")
    
    # 新样本预测示例
    print("\n新样本预测演示:")
    print("-" * 40)
    
    test_samples = [
        {
            '年龄': 45,
            '月消费': 85.5,
            '在网时长': 12,
            '服务呼叫次数': 8,
            '是否使用套餐A': 0,
            '是否使用套餐B': 1
        },
        {
            '年龄': 28,
            '月消费': 45.0,
            '在网时长': 36,
            '服务呼叫次数': 1,
            '是否使用套餐A': 1,
            '是否使用套餐B': 0
        },
        {
            '年龄': 62,
            '月消费': 150.0,
            '在网时长': 3,
            '服务呼叫次数': 15,
            '是否使用套餐A': 0,
            '是否使用套餐B': 0
        }
    ]
    
    for i, sample in enumerate(test_samples, 1):
        result = predict_sample(loaded_model, loaded_scaler, loaded_features, sample)
        print(f"\n样本 {i}:")
        print(f"  输入: {sample}")
        print(f"  预测: {result['类别名称']} (概率: {result['已流失概率']:.1%})")
    
    print("\n" + "=" * 60)
    print("流程执行完成!")
    print("=" * 60)
    print("\n下一步操作:")
    print("1. 查看 results/ 目录下的评估图表")
    print("2. 运行 python api_server.py 启动API服务")
    print("3. 访问 http://localhost:8000/docs 查看接口文档")


def show_feature_importance():
    """
    展示随机森林特征重要性（可解释性）
    """
    print("\n\n特征重要性分析:")
    print("-" * 40)
    
    import os
    if not os.path.exists("models/随机森林.pkl"):
        print("请先运行训练程序")
        return
    
    model, scaler, feature_names = load_model("models/随机森林.pkl")
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        for name, imp in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True):
            print(f"{name:<15} {imp:.4f}")


if __name__ == "__main__":
    # 运行完整流程
    main()
    
    # 展示特征重要性
    show_feature_importance()
