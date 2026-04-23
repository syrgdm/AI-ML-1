"""
FastAPI 接口服务
提供模型预测的HTTP接口
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import os
from model_trainer import load_model, predict_sample

# 初始化FastAPI应用
app = FastAPI(
    title="轻量级机器学习预测API",
    description="客户流失预测模型接口",
    version="1.0.0"
)

# 全局变量存储已加载的模型
LOADED_MODELS = {}
DEFAULT_MODEL_PATH = 'models/随机森林.pkl'


class CustomerInput(BaseModel):
    """
    客户输入特征定义
    """
    年龄: int = Field(..., ge=18, le=100, description="客户年龄，范围18-100")
    月消费: float = Field(..., ge=0, description="月消费金额，非负数")
    在网时长: int = Field(..., ge=0, description="在网月数")
    服务呼叫次数: int = Field(..., ge=0, description="客服呼叫次数")
    是否使用套餐A: int = Field(..., ge=0, le=1, description="0=否，1=是")
    是否使用套餐B: int = Field(..., ge=0, le=1, description="0=否，1=是")

    class Config:
        schema_extra = {
            "example": {
                "年龄": 45,
                "月消费": 85.5,
                "在网时长": 12,
                "服务呼叫次数": 8,
                "是否使用套餐A": 0,
                "是否使用套餐B": 1
            }
        }


class BatchPredictionInput(BaseModel):
    """
    批量预测输入
    """
    samples: list[CustomerInput]
    
    class Config:
        schema_extra = {
            "example": {
                "samples": [
                    {
                        "年龄": 45,
                        "月消费": 85.5,
                        "在网时长": 12,
                        "服务呼叫次数": 8,
                        "是否使用套餐A": 0,
                        "是否使用套餐B": 1
                    },
                    {
                        "年龄": 28,
                        "月消费": 45.0,
                        "在网时长": 36,
                        "服务呼叫次数": 1,
                        "是否使用套餐A": 1,
                        "是否使用套餐B": 0
                    }
                ]
            }
        }


def initialize_model(model_name: str = None):
    """
    初始化加载模型
    
    参数:
        model_name: 模型名称（不带.pkl后缀）
    """
    global LOADED_MODELS
    
    models_dir = 'models'
    if not os.path.exists(models_dir):
        print("模型目录不存在，请先运行训练程序训练模型！")
        return False
    
    # 获取所有可用模型
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.pkl')]
    
    if not model_files:
        print("没有找到已训练的模型文件！")
        return False
    
    # 加载模型
    for model_file in model_files:
        model_path = os.path.join(models_dir, model_file)
        model_name_key = model_file.replace('.pkl', '')
        try:
            model, scaler, feature_names = load_model(model_path)
            LOADED_MODELS[model_name_key] = {
                'model': model,
                'scaler': scaler,
                'feature_names': feature_names
            }
            print(f"已加载模型: {model_name_key}")
        except Exception as e:
            print(f"加载模型失败 {model_file}: {e}")
    
    print(f"\n共加载 {len(LOADED_MODELS)} 个模型")
    return len(LOADED_MODELS) > 0


@app.on_event("startup")
async def startup_event():
    """
    服务启动时自动加载模型
    """
    print("\n" + "="*50)
    print("正在启动API服务，加载模型...")
    print("="*50)
    initialize_model()


@app.get("/")
async def root():
    """
    根路径，返回服务信息
    """
    return {
        "服务名称": "轻量级机器学习预测API",
        "版本": "1.0.0",
        "状态": "运行中",
        "可用模型": list(LOADED_MODELS.keys()),
        "使用说明": "访问 /docs 查看接口文档"
    }


@app.get("/models")
async def list_models():
    """
    列出所有可用模型
    """
    return {
        "可用模型": list(LOADED_MODELS.keys()),
        "模型数量": len(LOADED_MODELS)
    }


@app.post("/predict/{model_name}")
async def predict(model_name: str, customer: CustomerInput):
    """
    使用指定模型进行单样本预测
    
    参数:
        model_name: 模型名称（如: 随机森林, 逻辑回归）
        customer: 客户特征数据
    """
    if model_name not in LOADED_MODELS:
        raise HTTPException(
            status_code=404,
            detail=f"模型 '{model_name}' 不存在，可用模型: {list(LOADED_MODELS.keys())}"
        )
    
    model_info = LOADED_MODELS[model_name]
    sample_dict = customer.dict()
    
    result = predict_sample(
        model_info['model'],
        model_info['scaler'],
        model_info['feature_names'],
        sample_dict
    )
    
    return {
        "使用模型": model_name,
        "输入特征": sample_dict,
        "预测结果": result
    }


@app.post("/predict")
async def predict_default(customer: CustomerInput):
    """
    使用默认模型（随机森林）进行单样本预测
    """
    default_model = "随机森林" if "随机森林" in LOADED_MODELS else next(iter(LOADED_MODELS.keys()), None)
    
    if default_model is None:
        raise HTTPException(status_code=500, detail="没有可用的模型")
    
    return await predict(default_model, customer)


@app.post("/batch_predict/{model_name}")
async def batch_predict(model_name: str, input_data: BatchPredictionInput):
    """
    批量预测接口
    
    参数:
        model_name: 模型名称
        input_data: 多个样本数据
    """
    if model_name not in LOADED_MODELS:
        raise HTTPException(
            status_code=404,
            detail=f"模型 '{model_name}' 不存在，可用模型: {list(LOADED_MODELS.keys())}"
        )
    
    model_info = LOADED_MODELS[model_name]
    results = []
    
    for i, customer in enumerate(input_data.samples):
        sample_dict = customer.dict()
        result = predict_sample(
            model_info['model'],
            model_info['scaler'],
            model_info['feature_names'],
            sample_dict
        )
        results.append({
            "样本序号": i + 1,
            "输入特征": sample_dict,
            "预测结果": result
        })
    
    return {
        "使用模型": model_name,
        "预测样本数": len(results),
        "预测详情": results
    }


@app.get("/health")
async def health_check():
    """
    健康检查接口
    """
    return {
        "status": "healthy",
        "models_loaded": len(LOADED_MODELS),
        "model_names": list(LOADED_MODELS.keys())
    }


if __name__ == "__main__":
    import uvicorn
    print("\n启动API服务...")
    print("访问 http://localhost:8000/docs 查看接口文档")
    
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
