"""
模型训练脚本
完整的训练流程：数据加载 -> 预处理 -> 模型训练 -> 评估 -> 保存

使用方法:
    python train.py              # 使用默认参数训练
    python train.py --model random_forest --samples 2000
    python train.py --help       # 查看所有参数
"""

import argparse
import sys
from pathlib import Path

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent))
from src.generate_data import generate_customer_data
from src.data_processor import DataProcessor, split_data
from src.model_trainer import ModelTrainer, train_multiple_models
from src.model_evaluator import ModelEvaluator, compare_models


def train_single_model(model_type, n_samples, test_size, output_dir):
    """
    训练单个模型
    
    参数:
        model_type: 模型类型 (logistic/random_forest)
        n_samples: 样本数量
        test_size: 测试集比例
        output_dir: 输出目录
    """
    print("\n" + "=" * 70)
    print(f"           开始训练 {model_type} 模型")
    print("=" * 70)
    
    # 1. 生成/加载数据
    print("\n【步骤 1/5】生成训练数据...")
    df = generate_customer_data(n_samples=n_samples)
    
    # 2. 数据预处理
    print("\n【步骤 2/5】数据预处理...")
    processor = DataProcessor()
    X, y = processor.fit_transform(df)
    
    # 3. 划分训练集和测试集
    print("\n【步骤 3/5】划分数据集...")
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size)
    
    # 4. 模型训练
    print(f"\n【步骤 4/5】训练 {model_type} 模型...")
    trainer = ModelTrainer(model_type=model_type)
    trainer.train(X_train, y_train)
    
    # 5. 模型评估
    print(f"\n【步骤 5/5】评估模型性能...")
    y_pred = trainer.predict(X_test)
    y_proba = trainer.predict_proba(X_test)
    
    evaluator = ModelEvaluator(model_type.capitalize())
    evaluator.evaluate(y_test, y_pred, y_proba)
    evaluator.print_report()
    
    # 6. 可视化
    print("\n生成可视化图表...")
    evaluator.plot_all(output_dir=output_dir / 'figures')
    
    # 7. 特征重要性
    print("\n特征重要性:")
    importance = trainer.get_feature_importance(processor.feature_columns)
    for feature, score in list(importance.items())[:5]:
        print(f"  {feature}: {score:.4f}")
    
    # 8. 保存模型和预处理器
    print("\n保存模型和预处理器...")
    model_path = output_dir / 'models' / f'{model_type}_model.pkl'
    processor_path = output_dir / 'models' / 'processor.pkl'
    metrics_path = output_dir / 'results' / f'{model_type}_metrics.json'
    
    trainer.save(model_path)
    processor.save(processor_path)
    evaluator.save_metrics(metrics_path)
    
    print("\n" + "=" * 70)
    print(f"           {model_type} 模型训练完成!")
    print("=" * 70)
    print(f"模型保存路径: {model_path}")
    print(f"预处理器保存路径: {processor_path}")
    
    return trainer, evaluator


def train_all_models(n_samples, test_size, output_dir):
    """
    训练多个模型并对比
    
    参数:
        n_samples: 样本数量
        test_size: 测试集比例
        output_dir: 输出目录
    """
    print("\n" + "=" * 70)
    print("           开始训练多个模型并对比")
    print("=" * 70)
    
    # 1. 生成/加载数据
    print("\n【步骤 1/4】生成训练数据...")
    df = generate_customer_data(n_samples=n_samples)
    
    # 2. 数据预处理
    print("\n【步骤 2/4】数据预处理...")
    processor = DataProcessor()
    X, y = processor.fit_transform(df)
    
    # 3. 划分训练集和测试集
    print("\n【步骤 3/4】划分数据集...")
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size)
    
    # 4. 训练多个模型
    print("\n【步骤 4/4】训练多个模型...")
    models = train_multiple_models(X_train, y_train)
    
    # 5. 评估所有模型
    print("\n评估所有模型...")
    evaluators = []
    
    for model_name, trainer in models.items():
        y_pred = trainer.predict(X_test)
        y_proba = trainer.predict_proba(X_test)
        
        evaluator = ModelEvaluator(model_name.capitalize())
        evaluator.evaluate(y_test, y_pred, y_proba)
        evaluators.append(evaluator)
        
        # 保存模型
        model_path = output_dir / 'models' / f'{model_name}_model.pkl'
        trainer.save(model_path)
        
        # 保存评估结果
        metrics_path = output_dir / 'results' / f'{model_name}_metrics.json'
        evaluator.save_metrics(metrics_path)
        
        # 生成图表
        evaluator.plot_all(output_dir=output_dir / 'figures')
    
    # 6. 对比模型
    print("\n模型性能对比:")
    comparison_path = output_dir / 'results' / 'model_comparison.csv'
    compare_models(evaluators, save_path=comparison_path)
    
    # 7. 保存预处理器
    processor_path = output_dir / 'models' / 'processor.pkl'
    processor.save(processor_path)
    
    print("\n" + "=" * 70)
    print("           所有模型训练完成!")
    print("=" * 70)
    
    return models, evaluators


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='客户流失预测模型训练脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python train.py                          # 训练所有模型
  python train.py --model logistic         # 仅训练逻辑回归
  python train.py --model random_forest    # 仅训练随机森林
  python train.py --samples 2000           # 使用2000个样本训练
  python train.py --test-size 0.3          # 30%作为测试集
        """
    )
    
    parser.add_argument(
        '--model', '-m',
        type=str,
        choices=['logistic', 'random_forest', 'all'],
        default='all',
        help='要训练的模型类型 (默认: all)'
    )
    
    parser.add_argument(
        '--samples', '-n',
        type=int,
        default=1000,
        help='训练样本数量 (默认: 1000)'
    )
    
    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help='测试集比例 (默认: 0.2)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='.',
        help='输出目录 (默认: 当前目录)'
    )
    
    args = parser.parse_args()
    
    # 创建输出目录
    output_dir = Path(args.output)
    (output_dir / 'models').mkdir(parents=True, exist_ok=True)
    (output_dir / 'figures').mkdir(parents=True, exist_ok=True)
    (output_dir / 'results').mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 70)
    print("           客户流失预测 - 模型训练")
    print("=" * 70)
    print(f"配置参数:")
    print(f"  模型类型: {args.model}")
    print(f"  样本数量: {args.samples}")
    print(f"  测试比例: {args.test_size}")
    print(f"  输出目录: {output_dir.absolute()}")
    print("=" * 70)
    
    try:
        if args.model == 'all':
            train_all_models(args.samples, args.test_size, output_dir)
        else:
            train_single_model(args.model, args.samples, args.test_size, output_dir)
        
        print("\n[OK] 训练流程全部完成!")
        print(f"\n你可以运行以下命令启动API服务:")
        print(f"  python api.py")
        
    except Exception as e:
        print(f"\n[ERROR] 训练失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
