"""
主程序入口
整合所有模块，提供完整的机器学习流程
"""

import os
import sys
import argparse

sys.path.append(os.path.dirname(__file__))

from src.generate_data import generate_sample_data
from src.data_processor import DataProcessor
from src.model_trainer import ModelTrainer
from src.model_utils import ModelManager


def run_full_pipeline(
    data_path: str = None,
    generate_new_data: bool = True,
    n_samples: int = 300,
    save_models: bool = True,
    start_api: bool = False
):
    """
    运行完整的机器学习流程
    
    Args:
        data_path: 数据文件路径
        generate_new_data: 是否生成新数据
        n_samples: 样本数量
        save_models: 是否保存模型
        start_api: 是否启动API服务
    """
    print("=" * 60)
    print("机器学习演示项目 - 客户流失预测")
    print("=" * 60)
    
    base_dir = os.path.dirname(__file__)
    if data_path is None:
        data_path = os.path.join(base_dir, 'data', 'sample_data.csv')
    
    models_dir = os.path.join(base_dir, 'models')
    output_dir = os.path.join(base_dir, 'output')
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("步骤 1: 数据准备")
    print("=" * 60)
    
    if generate_new_data or not os.path.exists(data_path):
        print(f"\n生成示例数据...")
        df = generate_sample_data(
            n_samples=n_samples,
            output_path=data_path,
            random_state=42
        )
    else:
        print(f"\n使用现有数据: {data_path}")
    
    print("\n" + "=" * 60)
    print("步骤 2: 数据处理")
    print("=" * 60)
    
    processor = DataProcessor(target_column='churn')
    
    df = processor.load_data(data_path)
    
    df_clean = processor.clean_data(df)
    
    X, y = processor.fit_transform(df_clean)
    
    X_train, X_test, y_train, y_test = processor.split_data(X, y)
    
    print("\n" + "=" * 60)
    print("步骤 3: 模型训练与评估")
    print("=" * 60)
    
    trainer = ModelTrainer(random_state=42)
    
    trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    print("\n" + "=" * 60)
    print("步骤 4: 结果可视化")
    print("=" * 60)
    
    for model_name in trainer.results.keys():
        cm_path = os.path.join(output_dir, f'{model_name}_confusion_matrix.png')
        trainer.plot_confusion_matrix(model_name, save_path=cm_path)
    
    comparison_path = os.path.join(output_dir, 'model_comparison.png')
    trainer.plot_metrics_comparison(save_path=comparison_path)
    
    print("\n结果摘要:")
    print(trainer.get_results_summary().to_string(index=False))
    
    print("\n" + "=" * 60)
    print("步骤 5: 选择最佳模型")
    print("=" * 60)
    
    best_name, best_model, best_result = trainer.get_best_model(metric='f1')
    print(f"\n最佳模型: {best_name}")
    print(f"F1分数: {best_result['metrics']['f1']:.4f}")
    
    if save_models:
        print("\n" + "=" * 60)
        print("步骤 6: 保存模型")
        print("=" * 60)
        
        manager = ModelManager(models_dir)
        
        model_path = manager.save_model(
            model=best_model,
            model_name=best_name,
            data_processor=processor,
            metrics=best_result['metrics']
        )
        
        print(f"\n已保存的模型列表:")
        print(manager.list_saved_models().to_string(index=False))
    
    print("\n" + "=" * 60)
    print("步骤 7: 模型预测演示")
    print("=" * 60)
    
    manager = ModelManager(models_dir)
    manager.load_model(model_path=model_path)
    
    new_sample = {
        'age': 35,
        'income': 55000.0,
        'usage_days': 180,
        'monthly_spend': 85.5,
        'support_calls': 2,
        'satisfaction_score': 7.0,
        'contract_type': '年付'
    }
    
    print(f"\n新样本数据:")
    for key, value in new_sample.items():
        print(f"  {key}: {value}")
    
    result = manager.predict_new_sample(new_sample)
    
    print(f"\n预测结果:")
    print(f"  预测类别: {result['prediction_label']}")
    if 'probability' in result:
        print(f"  预测概率: 未流失 {result['probability']['未流失']:.2%}, 流失 {result['probability']['流失']:.2%}")
    
    print("\n" + "=" * 60)
    print("流程完成!")
    print("=" * 60)
    
    if start_api:
        print("\n启动API服务...")
        from src.api import run_server
        run_server(host="127.0.0.1", port=8000)
    
    return {
        'processor': processor,
        'trainer': trainer,
        'manager': manager,
        'best_model_name': best_name,
        'best_result': best_result
    }


def predict_only(model_name: str = None, sample_file: str = None):
    """
    仅进行预测（使用已保存的模型）
    
    Args:
        model_name: 模型名称
        sample_file: 样本文件路径
    """
    base_dir = os.path.dirname(__file__)
    models_dir = os.path.join(base_dir, 'models')
    
    manager = ModelManager(models_dir)
    
    if model_name:
        manager.load_model(model_name=model_name)
    else:
        manager.load_model(model_name='随机森林')
    
    if sample_file and os.path.exists(sample_file):
        import pandas as pd
        samples = pd.read_csv(sample_file)
        
        predictions = []
        for _, row in samples.iterrows():
            sample_dict = row.to_dict()
            result = manager.predict_new_sample(sample_dict)
            predictions.append(result)
        
        print(f"\n预测结果 ({len(predictions)} 个样本):")
        for i, pred in enumerate(predictions):
            print(f"样本 {i+1}: {pred['prediction_label']}")
    else:
        sample = {
            'age': 28,
            'income': 35000.0,
            'usage_days': 30,
            'monthly_spend': 45.0,
            'support_calls': 5,
            'satisfaction_score': 4.0,
            'contract_type': '月付'
        }
        
        result = manager.predict_new_sample(sample)
        print(f"\n预测结果: {result['prediction_label']}")
        if 'probability' in result:
            print(f"概率: {result['probability']}")


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='机器学习演示项目')
    
    parser.add_argument(
        '--mode',
        type=str,
        default='train',
        choices=['train', 'predict', 'api'],
        help='运行模式: train(训练), predict(预测), api(启动服务)'
    )
    
    parser.add_argument(
        '--data',
        type=str,
        default=None,
        help='数据文件路径'
    )
    
    parser.add_argument(
        '--samples',
        type=int,
        default=300,
        help='生成样本数量'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='模型名称（用于预测模式）'
    )
    
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='不保存模型'
    )
    
    parser.add_argument(
        '--api',
        action='store_true',
        help='训练后启动API服务'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        run_full_pipeline(
            data_path=args.data,
            generate_new_data=args.data is None,
            n_samples=args.samples,
            save_models=not args.no_save,
            start_api=args.api
        )
    
    elif args.mode == 'predict':
        predict_only(model_name=args.model)
    
    elif args.mode == 'api':
        from src.api import run_server
        run_server(host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
