"""
FastAPI Web 服务
提供模型预测 RESTful API 接口

运行方式:
    python api.py
    或
    uvicorn api:app --reload --host 0.0.0.0 --port 8000

API 文档:
    http://localhost:8000/docs  (Swagger UI)
    http://localhost:8000/redoc (ReDoc)
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from pathlib import Path
import uvicorn
import sys

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent))
from src.predictor import Predictor


# 创建FastAPI应用
app = FastAPI(
    title="客户流失预测 API",
    description="基于机器学习的客户流失预测服务，支持逻辑回归和随机森林模型",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== 数据模型定义 ====================

class CustomerFeatures(BaseModel):
    """客户特征输入模型"""
    customer_id: Optional[str] = Field(None, description="客户ID（可选）")
    gender: Literal["Male", "Female"] = Field(..., description="性别")
    age: Optional[float] = Field(None, ge=18, le=100, description="年龄")
    tenure: int = Field(..., ge=0, le=100, description="客户 tenure (月)")
    contract_months: int = Field(..., ge=1, le=36, description="合同期限(月)")
    monthly_charges: float = Field(..., ge=0, le=200, description="月消费金额")
    total_charges: Optional[float] = Field(None, ge=0, description="总消费金额")
    num_products: int = Field(..., ge=1, le=10, description="产品数量")
    has_premium_support: int = Field(..., ge=0, le=1, description="是否高级支持(0/1)")
    internet_service: Literal["DSL", "Fiber", "No"] = Field(..., description="网络服务类型")
    num_support_tickets: int = Field(0, ge=0, description="支持工单数")
    payment_delay_days: Optional[float] = Field(None, ge=0, description="付款延迟天数")
    satisfaction_score: Optional[float] = Field(None, ge=1, le=10, description="满意度评分(1-10)")


class PredictionResponse(BaseModel):
    """预测响应模型"""
    customer_id: str = Field(..., description="客户ID")
    churn_prediction: int = Field(..., description="流失预测(0=留存, 1=流失)")
    churn_probability: float = Field(..., ge=0, le=1, description="流失概率")
    retain_probability: float = Field(..., ge=0, le=1, description="留存概率")
    risk_level: str = Field(..., description="风险等级")
    recommendation: str = Field(..., description="建议")


class BatchPredictionRequest(BaseModel):
    """批量预测请求模型"""
    customers: List[CustomerFeatures] = Field(..., min_items=1, max_items=100, description="客户列表")


class BatchPredictionResponse(BaseModel):
    """批量预测响应模型"""
    total: int = Field(..., description="总预测数")
    predictions: List[PredictionResponse] = Field(..., description="预测结果列表")


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = Field(..., description="服务状态")
    model_loaded: bool = Field(..., description="模型是否加载")
    model_type: Optional[str] = Field(None, description="当前加载的模型类型")


# ==================== 全局变量 ====================

predictor: Optional[Predictor] = None
DEFAULT_MODEL = "random_forest"


# ==================== 生命周期事件 ====================

@app.on_event("startup")
async def startup_event():
    """应用启动时加载模型"""
    global predictor
    try:
        base_path = Path(__file__).parent
        model_path = base_path / "models" / f"{DEFAULT_MODEL}_model.pkl"
        processor_path = base_path / "models" / "processor.pkl"
        
        # 如果默认模型不存在，尝试加载其他模型
        if not model_path.exists():
            alternative_models = ["logistic", "random_forest"]
            for model_name in alternative_models:
                alt_path = base_path / "models" / f"{model_name}_model.pkl"
                if alt_path.exists():
                    model_path = alt_path
                    break
        
        if model_path.exists() and processor_path.exists():
            predictor = Predictor(str(model_path), str(processor_path))
            print(f"[OK] 模型加载成功: {model_path.name}")
        else:
            print("[WARN] 模型文件不存在，请先运行训练脚本")
            predictor = None
            
    except Exception as e:
        print(f"[ERROR] 模型加载失败: {e}")
        predictor = None


# ==================== API 路由 ====================

@app.get("/", response_model=dict)
async def root():
    """根路径 - API 信息"""
    return {
        "name": "客户流失预测 API",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "运行中"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查接口"""
    return HealthResponse(
        status="healthy" if predictor else "模型未加载",
        model_loaded=predictor is not None,
        model_type=predictor.model_type if predictor else None
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_single(customer: CustomerFeatures):
    """
    单客户流失预测
    
    输入客户特征，返回流失预测结果和风险评估
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="模型未加载，请先训练模型")
    
    try:
        # 转换输入数据
        input_data = customer.model_dump()
        
        # 预测
        result = predictor.predict(input_data)
        
        # 生成建议
        recommendation = _get_recommendation(result['churn_probability'])
        
        return PredictionResponse(
            customer_id=result['customer_id'],
            churn_prediction=result['churn_prediction'],
            churn_probability=result['churn_probability'],
            retain_probability=result['retain_probability'],
            risk_level=result['risk_level'],
            recommendation=recommendation
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    批量客户流失预测
    
    一次预测多个客户，最多支持100个
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="模型未加载，请先训练模型")
    
    try:
        predictions = []
        
        for customer in request.customers:
            input_data = customer.model_dump()
            result = predictor.predict(input_data)
            
            predictions.append(PredictionResponse(
                customer_id=result['customer_id'],
                churn_prediction=result['churn_prediction'],
                churn_probability=result['churn_probability'],
                retain_probability=result['retain_probability'],
                risk_level=result['risk_level'],
                recommendation=_get_recommendation(result['churn_probability'])
            ))
        
        return BatchPredictionResponse(
            total=len(predictions),
            predictions=predictions
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"批量预测失败: {str(e)}")


@app.get("/features", response_model=dict)
async def get_features_info():
    """获取特征说明"""
    return {
        "features": {
            "gender": {"type": "category", "values": ["Male", "Female"], "description": "性别"},
            "age": {"type": "numeric", "range": "18-100", "description": "年龄"},
            "tenure": {"type": "numeric", "range": "0-100", "description": "客户 tenure (月)"},
            "contract_months": {"type": "numeric", "range": "1-36", "description": "合同期限(月)"},
            "monthly_charges": {"type": "numeric", "range": "0-200", "description": "月消费金额"},
            "total_charges": {"type": "numeric", "range": ">=0", "description": "总消费金额"},
            "num_products": {"type": "numeric", "range": "1-10", "description": "产品数量"},
            "has_premium_support": {"type": "binary", "values": [0, 1], "description": "是否高级支持"},
            "internet_service": {"type": "category", "values": ["DSL", "Fiber", "No"], "description": "网络服务类型"},
            "num_support_tickets": {"type": "numeric", "range": ">=0", "description": "支持工单数"},
            "payment_delay_days": {"type": "numeric", "range": ">=0", "description": "付款延迟天数"},
            "satisfaction_score": {"type": "numeric", "range": "1-10", "description": "满意度评分"}
        }
    }


# ==================== 辅助函数 ====================

def _get_recommendation(probability: float) -> str:
    """根据概率生成建议"""
    if probability < 0.3:
        return "客户较为稳定，继续保持现有服务"
    elif probability < 0.6:
        return "建议关注客户满意度，适当提供优惠"
    elif probability < 0.8:
        return "高风险客户，建议主动联系并提供挽留方案"
    else:
        return "极高风险，立即安排客户经理跟进"


# ==================== 主程序 ====================

if __name__ == "__main__":
    print("=" * 60)
    print("启动客户流失预测 API 服务")
    print("=" * 60)
    print("API 文档地址: http://localhost:8000/docs")
    print("健康检查: http://localhost:8000/health")
    print("按 Ctrl+C 停止服务")
    print("=" * 60)
    
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
