# 机器学习演示项目 - 客户流失预测

一个轻量级、本地可运行的机器学习演示项目，包含完整的 ML 工作流程和 Web API 服务。

## 项目特点

- **轻量级**：代码简洁，无过度工程化
- **小样本优化**：针对小样本场景进行优化
- **易解释**：使用逻辑回归和随机森林等可解释模型
- **完整流程**：数据 → 特征 → 训练 → 评估 → 部署
- **Web API**：提供 RESTful API 服务

## 技术栈

- Python 3.10+
- Pandas (数据处理)
- Scikit-learn (机器学习)
- Matplotlib/Seaborn (可视化)
- FastAPI (Web 服务)

## 项目结构

```
ml_demo/
├── api.py                 # FastAPI Web 服务入口
├── train.py               # 模型训练脚本
├── requirements.txt       # 依赖列表
├── README.md             # 项目说明
├── data/                 # 数据目录
│   └── customer_churn.csv
├── models/               # 模型保存目录
│   ├── logistic_model.pkl
│   ├── random_forest_model.pkl
│   └── processor.pkl
├── outputs/              # 输出结果目录
│   ├── figures/         # 评估图表
│   └── results/         # 评估指标
└── src/                  # 核心代码
    ├── __init__.py
    ├── generate_data.py  # 数据生成
    ├── data_processor.py # 数据处理
    ├── model_trainer.py  # 模型训练
    ├── model_evaluator.py# 模型评估
    └── predictor.py      # 预测接口
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练模型

```bash
# 训练所有模型
python train.py

# 仅训练逻辑回归
python train.py --model logistic

# 仅训练随机森林
python train.py --model random_forest

# 使用更多样本
python train.py --samples 2000

# 查看帮助
python train.py --help
```

### 3. 启动 API 服务

```bash
# 方式一：直接运行
python api.py

# 方式二：使用 uvicorn
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

服务启动后访问：
- API 文档：http://localhost:8000/docs
- 备用文档：http://localhost:8000/redoc
- 健康检查：http://localhost:8000/health

## 功能模块

### 数据处理 (src/data_processor.py)

- **数据清洗**：自动处理缺失值（数值型用中位数，分类型用众数）
- **特征编码**：Label Encoding 处理分类特征
- **标准化**：StandardScaler 标准化数值特征
- **数据划分**：分层抽样划分训练集和测试集

### 模型训练 (src/model_trainer.py)

- **逻辑回归**：L2正则化，适合小样本
- **随机森林**：限制深度防止过拟合
- **交叉验证**：5折分层交叉验证
- **类别平衡**：自动处理类别不平衡

### 模型评估 (src/model_evaluator.py)

- **评估指标**：Accuracy, Precision, Recall, F1, AUC
- **混淆矩阵**：可视化展示
- **ROC曲线**：评估模型区分能力
- **PR曲线**：评估精确率-召回率权衡

### 预测服务 (src/predictor.py)

- **单条预测**：单个客户流失预测
- **批量预测**：批量客户预测
- **风险分级**：低/中/高/极高风险
- **建议生成**：根据风险等级给出建议

## API 使用示例

### 健康检查

```bash
curl http://localhost:8000/health
```

响应：
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_type": "random_forest"
}
```

### 单客户预测

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Male",
    "age": 35,
    "tenure": 24,
    "contract_months": 12,
    "monthly_charges": 65.50,
    "total_charges": 1572.00,
    "num_products": 2,
    "has_premium_support": 0,
    "internet_service": "DSL",
    "num_support_tickets": 1,
    "payment_delay_days": 0,
    "satisfaction_score": 7.5
  }'
```

响应：
```json
{
  "customer_id": "SAMPLE_1",
  "churn_prediction": 0,
  "churn_probability": 0.2345,
  "retain_probability": 0.7655,
  "risk_level": "低风险",
  "recommendation": "客户较为稳定，继续保持现有服务"
}
```

### 批量预测

```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "customers": [
      {
        "gender": "Male",
        "tenure": 12,
        "contract_months": 1,
        "monthly_charges": 85.0,
        "num_products": 1,
        "has_premium_support": 0,
        "internet_service": "Fiber"
      },
      {
        "gender": "Female",
        "tenure": 48,
        "contract_months": 24,
        "monthly_charges": 55.0,
        "num_products": 3,
        "has_premium_support": 1,
        "internet_service": "DSL"
      }
    ]
  }'
```

### 查看特征说明

```bash
curl http://localhost:8000/features
```

## 数据说明

项目自动生成模拟的客户流失数据，包含以下特征：

| 特征 | 类型 | 说明 |
|------|------|------|
| customer_id | 字符串 | 客户唯一标识 |
| gender | 类别 | 性别 (Male/Female) |
| age | 数值 | 年龄 |
| tenure | 数值 | 客户 tenure (月) |
| contract_months | 数值 | 合同期限 (月) |
| monthly_charges | 数值 | 月消费金额 |
| total_charges | 数值 | 总消费金额 |
| num_products | 数值 | 产品数量 |
| has_premium_support | 二元 | 是否高级支持 |
| internet_service | 类别 | 网络服务类型 |
| num_support_tickets | 数值 | 支持工单数 |
| payment_delay_days | 数值 | 付款延迟天数 |
| satisfaction_score | 数值 | 满意度评分 (1-10) |
| churn | 目标 | 是否流失 (0=留存, 1=流失) |

## 模型优化策略

### 小样本优化

1. **交叉验证**：使用5折分层交叉验证评估模型稳定性
2. **正则化**：逻辑回归使用L2正则化防止过拟合
3. **限制树深度**：随机森林限制最大深度
4. **类别平衡**：使用 `class_weight='balanced'` 处理不平衡数据
5. **最小叶节点**：设置 `min_samples_leaf` 避免过拟合

### 特征工程

1. **缺失值处理**：智能填充策略
2. **标准化**：Z-score标准化
3. **编码**：Label Encoding处理分类变量
4. **特征选择**：基于特征重要性分析

## 评估指标说明

| 指标 | 说明 | 适用场景 |
|------|------|----------|
| Accuracy | 准确率 | 数据平衡时 |
| Precision | 精确率 | 关注误报成本 |
| Recall | 召回率 | 关注漏报成本 |
| F1-Score | F1分数 | 平衡Precision和Recall |
| AUC-ROC | ROC曲线下面积 | 评估模型区分能力 |

## 开发扩展

### 添加新模型

在 `src/model_trainer.py` 的 `_init_model` 方法中添加：

```python
elif self.model_type == 'xgboost':
    from xgboost import XGBClassifier
    self.model = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
```

### 自定义数据处理

在 `src/data_processor.py` 中修改：

```python
def handle_missing_values(self, df):
    # 自定义缺失值处理策略
    df_cleaned = df.copy()
    # ... 你的逻辑
    return df_cleaned
```

## 常见问题

### Q: 训练时提示模型文件不存在？
A: 请先运行 `python train.py` 训练模型。

### Q: API 启动失败？
A: 检查端口 8000 是否被占用，或修改 `api.py` 中的端口。

### Q: 如何更换数据集？
A: 将你的数据保存为 CSV 格式放入 `data/` 目录，格式与示例数据一致。

### Q: 如何调整风险阈值？
A: 修改 `src/predictor.py` 中的 `_get_risk_level` 方法。

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！
