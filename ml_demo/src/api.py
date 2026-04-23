"""
FastAPI 接口模块
提供模型预测的REST API接口
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
import uvicorn
import os
import sys

sys.path.append(os.path.dirname(__file__))

from model_utils import ModelManager


app = FastAPI(
    title="机器学习预测API",
    description="客户流失预测模型接口",
    version="1.0.0"
)


class CustomerData(BaseModel):
    """
    客户数据输入模型
    """
    age: int = Field(..., description="客户年龄", ge=18, le=100)
    income: float = Field(..., description="年收入", ge=0)
    usage_days: int = Field(..., description="使用天数", ge=0)
    monthly_spend: float = Field(..., description="月消费金额", ge=0)
    support_calls: int = Field(..., description="客服通话次数", ge=0)
    satisfaction_score: Optional[float] = Field(None, description="满意度评分 (1-10)", ge=1, le=10)
    contract_type: str = Field(..., description="合同类型: 月付/年付/两年")
    
    class Config:
        json_schema_extra = {
            "example": {
                "age": 35,
                "income": 55000.0,
                "usage_days": 180,
                "monthly_spend": 85.5,
                "support_calls": 2,
                "satisfaction_score": 7.0,
                "contract_type": "年付"
            }
        }


class PredictionResponse(BaseModel):
    """
    预测结果响应模型
    """
    prediction: int = Field(..., description="预测结果: 0-未流失, 1-流失")
    prediction_label: str = Field(..., description="预测标签")
    probability: Optional[Dict[str, float]] = Field(None, description="各类别概率")
    model_info: Optional[Dict[str, Any]] = Field(None, description="模型信息")


class BatchPredictionRequest(BaseModel):
    """
    批量预测请求模型
    """
    samples: List[CustomerData] = Field(..., description="样本列表")


class BatchPredictionResponse(BaseModel):
    """
    批量预测响应模型
    """
    predictions: List[PredictionResponse] = Field(..., description="预测结果列表")
    total_samples: int = Field(..., description="总样本数")


class ModelInfoResponse(BaseModel):
    """
    模型信息响应模型
    """
    model_name: str = Field(..., description="模型名称")
    timestamp: str = Field(..., description="创建时间")
    metrics: Dict[str, float] = Field(..., description="评估指标")


model_manager: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    """
    获取模型管理器实例
    
    Returns:
        ModelManager实例
    """
    global model_manager
    if model_manager is None:
        model_manager = ModelManager()
    return model_manager


@app.on_event("startup")
async def startup_event():
    """
    应用启动时加载模型
    """
    global model_manager
    model_manager = ModelManager()
    
    try:
        model_manager.load_model(model_name='随机森林')
        print("模型加载成功")
    except Exception as e:
        print(f"模型加载失败: {e}")
        print("请先运行 main.py 训练并保存模型")


@app.get("/", tags=["根路径"])
async def root():
    """
    根路径，返回API信息
    """
    return {
        "message": "机器学习预测API",
        "version": "1.0.0",
        "endpoints": {
            "预测": "/predict",
            "批量预测": "/predict/batch",
            "模型信息": "/model/info",
            "模型列表": "/model/list",
            "API文档": "/docs"
        }
    }


@app.post("/predict", response_model=PredictionResponse, tags=["预测"])
async def predict_single(data: CustomerData):
    """
    单样本预测接口
    
    Args:
        data: 客户数据
    
    Returns:
        预测结果
    """
    manager = get_model_manager()
    
    if manager.model is None:
        raise HTTPException(status_code=503, detail="模型未加载，请先训练模型")
    
    try:
        sample_dict = data.model_dump()
        
        result = manager.predict_new_sample(sample_dict)
        
        result['model_info'] = manager.get_model_info()
        
        return PredictionResponse(**result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["预测"])
async def predict_batch(request: BatchPredictionRequest):
    """
    批量预测接口
    
    Args:
        request: 批量预测请求
    
    Returns:
        批量预测结果
    """
    manager = get_model_manager()
    
    if manager.model is None:
        raise HTTPException(status_code=503, detail="模型未加载，请先训练模型")
    
    try:
        predictions = []
        
        for sample in request.samples:
            sample_dict = sample.model_dump()
            result = manager.predict_new_sample(sample_dict)
            result['model_info'] = manager.get_model_info()
            predictions.append(PredictionResponse(**result))
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_samples=len(predictions)
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"批量预测失败: {str(e)}")


@app.get("/model/info", response_model=ModelInfoResponse, tags=["模型"])
async def get_model_info():
    """
    获取当前模型信息
    """
    manager = get_model_manager()
    
    if manager.model is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    
    info = manager.get_model_info()
    
    return ModelInfoResponse(
        model_name=info.get('model_name', 'unknown'),
        timestamp=info.get('timestamp', ''),
        metrics=info.get('metrics', {})
    )


@app.get("/model/list", tags=["模型"])
async def list_models():
    """
    列出所有已保存的模型
    """
    manager = get_model_manager()
    models_df = manager.list_saved_models()
    
    return {
        "models": models_df.to_dict(orient='records'),
        "total": len(models_df)
    }


@app.post("/model/load/{model_name}", tags=["模型"])
async def load_model(model_name: str):
    """
    加载指定模型
    
    Args:
        model_name: 模型名称
    """
    global model_manager
    
    try:
        model_manager.load_model(model_name=model_name)
        return {
            "message": f"模型 '{model_name}' 加载成功",
            "model_info": model_manager.get_model_info()
        }
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"模型加载失败: {str(e)}")


@app.get("/health", tags=["健康检查"])
async def health_check():
    """
    健康检查接口
    """
    manager = get_model_manager()
    
    return {
        "status": "healthy",
        "model_loaded": manager.model is not None
    }


def run_server(host: str = "127.0.0.1", port: int = 8000):
    """
    启动API服务器
    
    Args:
        host: 主机地址
        port: 端口号
    """
    print(f"\n启动API服务器: http://{host}:{port}")
    print(f"API文档: http://{host}:{port}/docs")
    print(f"交互式文档: http://{host}:{port}/redoc")
    
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
