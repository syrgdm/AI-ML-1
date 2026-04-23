# 机器学习演示项目 - 客户流失预测

一个轻量级机器学习演示项目，适合本地运行和教学演示。

## 项目说明

本项目演示了完整的机器学习工作流程，包括：
- 数据生成与读取
- 数据清洗与预处理
- 特征工程
- 模型训练与评估
- 模型持久化
- REST API 接口

**业务场景**：客户流失预测（二分类问题）

## 目录结构

```
ml_demo/
├── data/                      # 数据目录
│   └── sample_data.csv        # 示例数据（自动生成）
├── models/                    # 模型保存目录
├── output/                    # 输出目录（图表等）
├── src/                       # 源代码
│   ├── __init__.py
│   ├── generate_data.py       # 数据生成
│   ├── data_processor.py      # 数据处理
│   ├── model_trainer.py       # 模型训练与评估
│   ├── model_utils.py         # 模型保存与加载
│   └── api.py                 # FastAPI接口
├── main.py                    # 主程序入口
├── requirements.txt           # 依赖文件
└── README.md                  # 项目说明
```

## 技术栈

- Python 3.10+
- Pandas - 数据处理
- NumPy - 数值计算
- Scikit-learn - 机器学习
- Matplotlib - 数据可视化
- FastAPI - Web框架
- Uvicorn - ASGI服务器
- Joblib - 模型序列化

## 快速开始

### 1. 安装依赖

```bash
cd ml_demo
pip install -r requirements.txt
```

### 2. 运行完整流程

```bash
python main.py
```

这将执行：
1. 生成示例数据（300条样本）
2. 数据清洗与特征处理
3. 训练逻辑回归和随机森林模型
4. 输出评估指标和混淆矩阵
5. 保存最佳模型
6. 演示新样本预测

### 3. 启动API服务

```bash
python main.py --api
```

或直接运行：

```bash
python -m src.api
```

API服务启动后访问：
- API文档：http://127.0.0.1:8000/docs
- 交互式文档：http://127.0.0.1:8000/redoc

## 命令行参数

```bash
python main.py --help

# 可用参数：
--mode       运行模式: train(训练), predict(预测), api(启动服务)
--data       指定数据文件路径
--samples    生成样本数量（默认300）
--model      模型名称（预测模式使用）
--no-save    不保存模型
--api        训练后启动API服务
```

## API接口说明

### 1. 单样本预测

**POST** `/predict`

请求示例：
```json
{
    "age": 35,
    "income": 55000.0,
    "usage_days": 180,
    "monthly_spend": 85.5,
    "support_calls": 2,
    "satisfaction_score": 7.0,
    "contract_type": "年付"
}
```

响应示例：
```json
{
    "prediction": 0,
    "prediction_label": "未流失",
    "probability": {
        "未流失": 0.82,
        "流失": 0.18
    },
    "model_info": {
        "model_name": "随机森林",
        "timestamp": "20260423_101500"
    }
}
```

### 2. 批量预测

**POST** `/predict/batch`

请求示例：
```json
{
    "samples": [
        {
            "age": 35,
            "income": 55000.0,
            "usage_days": 180,
            "monthly_spend": 85.5,
            "support_calls": 2,
            "satisfaction_score": 7.0,
            "contract_type": "年付"
        },
        {
            "age": 25,
            "income": 30000.0,
            "usage_days": 30,
            "monthly_spend": 40.0,
            "support_calls": 5,
            "satisfaction_score": 3.0,
            "contract_type": "月付"
        }
    ]
}
```

### 3. 其他接口

- `GET /` - API信息
- `GET /model/info` - 获取当前模型信息
- `GET /model/list` - 列出所有已保存模型
- `POST /model/load/{model_name}` - 加载指定模型
- `GET /health` - 健康检查

## 示例输入输出

### Python调用示例

```python
import requests

# 单样本预测
response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={
        "age": 35,
        "income": 55000.0,
        "usage_days": 180,
        "monthly_spend": 85.5,
        "support_calls": 2,
        "satisfaction_score": 7.0,
        "contract_type": "年付"
    }
)
print(response.json())
```

### curl调用示例

```bash
# 单样本预测
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
         "age": 35,
         "income": 55000.0,
         "usage_days": 180,
         "monthly_spend": 85.5,
         "support_calls": 2,
         "satisfaction_score": 7.0,
         "contract_type": "年付"
     }'

# 查看模型列表
curl "http://127.0.0.1:8000/model/list"
```

## 数据字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| age | int | 客户年龄 (18-70) |
| income | float | 年收入 |
| usage_days | int | 使用天数 |
| monthly_spend | float | 月消费金额 |
| support_calls | int | 客服通话次数 |
| satisfaction_score | float | 满意度评分 (1-10) |
| contract_type | str | 合同类型：月付/年付/两年 |
| churn | int | 目标变量：0-未流失，1-流失 |

## 模型评估指标

项目输出以下评估指标：
- **Accuracy** - 准确率
- **Precision** - 精确率
- **Recall** - 召回率
- **F1 Score** - F1分数
- **交叉验证** - 5折交叉验证结果

## 小样本优化策略

针对小样本场景，项目采用以下策略：
1. 使用分层抽样划分训练集和测试集
2. 采用交叉验证评估模型稳定性
3. 使用class_weight='balanced'处理类别不平衡
4. 优先选择简单模型（逻辑回归）
5. 标准化数值特征提高数值稳定性

## 注意事项

1. 首次运行会自动生成示例数据
2. 模型文件保存在 `models/` 目录
3. 可视化图表保存在 `output/` 目录
4. API服务默认端口为8000

## License

MIT License
