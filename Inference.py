# -*- coding: utf-8 -*-
"""
FastAPI 持久化推理服务 - 使用本地 Hugging Face 模型
支持从本地缓存或自定义路径加载预训练模型
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

from keras.models import load_model
import pickle
from sentence_transformers import SentenceTransformer
from simpletransformers.language_representation import RepresentationModel

# ===== 日志配置 =====
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ===== 配置 =====
class ModelConfig:
    """模型配置"""
    
    # ===== 方法 1: 使用 Hugging Face 默认缓存 =====
    # 如果模型已下载，会自动从缓存加载，无需额外配置
    USE_DEFAULT_CACHE = True
    
    # ===== 方法 2: 指定本地模型路径 =====
    # 如果要使用自定义路径，设置 USE_DEFAULT_CACHE = False
    # 并指定以下路径
    LOCAL_MODEL_PATHS = {
        'bart': None,  # 例如: '/path/to/bart-large'
        'roberta': None,  # 例如: '/path/to/roberta-base'
    }
    
    # ===== 方法 3: 设置缓存目录 =====
    # 如果要更改缓存位置，设置此环境变量
    CACHE_DIR = os.getenv('TRANSFORMERS_CACHE', None)
    # 例如: CACHE_DIR = '/data/huggingface_cache'
    
    # Hugging Face 模型名称（如果使用在线/缓存模式）
    BART_MODEL_NAME = 'facebook/bart-large'
    ROBERTA_MODEL_NAME = 'roberta-base'
    
    # 是否使用 CUDA
    USE_CUDA = False

# ===== 数据模型 =====
class PredictRequest(BaseModel):
    """单个预测请求"""
    text: str

class BatchPredictRequest(BaseModel):
    """批量预测请求"""
    texts: List[str]

class PredictResponse(BaseModel):
    """预测响应"""
    text: str
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]

class BatchPredictResponse(BaseModel):
    """批量预测响应"""
    count: int
    results: List[Dict[str, Any]]

# ===== 模型包装器 =====
class ModelWrapper:
    """模型包装器类 - 支持本地模型加载"""
    
    def __init__(self, model_path: str, label_path: str, config: ModelConfig = None):
        """
        初始化模型
        
        Args:
            model_path: Keras 模型文件路径
            label_path: 标签映射文件路径
            config: 模型配置
        """
        if config is None:
            config = ModelConfig()
        
        self.config = config
        
        logger.info("=" * 80)
        logger.info("🚀 开始加载模型...")
        logger.info("=" * 80)
        
        # 加载 Keras 模型
        logger.info(f"📦 加载 Keras 模型: {model_path}")
        self.model = load_model(model_path)
        logger.info("✅ Keras 模型加载成功")
        
        # 加载标签映射
        logger.info(f"🏷️  加载标签映射: {label_path}")
        with open(label_path, 'rb') as f:
            self.id2label = pickle.load(f)
        logger.info(f"✅ 标签映射加载成功，共 {len(self.id2label)} 个类别")
        logger.info(f"   标签列表: {list(self.id2label.values())}")
        
        # 初始化编码器
        logger.info("\n🔧 初始化编码器...")
        self._load_encoders()
        
        logger.info("\n" + "=" * 80)
        logger.info("✅ 所有模型加载完成！服务已就绪。")
        logger.info("=" * 80 + "\n")
    
    def _load_encoders(self):
        """加载 BART 和 RoBERTa 编码器"""
        
        # 设置缓存目录（如果指定）
        if self.config.CACHE_DIR:
            os.environ['TRANSFORMERS_CACHE'] = self.config.CACHE_DIR
            os.environ['HF_HOME'] = self.config.CACHE_DIR
            logger.info(f"📁 使用自定义缓存目录: {self.config.CACHE_DIR}")
        
        # ===== 加载 BART 编码器 =====
        logger.info("📥 加载 BART 编码器...")
        
        if not self.config.USE_DEFAULT_CACHE and self.config.LOCAL_MODEL_PATHS['bart']:
            # 使用本地路径
            bart_path = self.config.LOCAL_MODEL_PATHS['bart']
            logger.info(f"   从本地路径加载: {bart_path}")
            
            if not Path(bart_path).exists():
                raise FileNotFoundError(f"BART 模型路径不存在: {bart_path}")
            
            self.bart_model = SentenceTransformer(bart_path)
        else:
            # 使用 Hugging Face 缓存或在线下载
            logger.info(f"   从 Hugging Face 加载: {self.config.BART_MODEL_NAME}")
            if self.config.CACHE_DIR:
                logger.info(f"   缓存目录: {self.config.CACHE_DIR}")
            else:
                logger.info(f"   使用默认缓存: ~/.cache/huggingface/")
            
            self.bart_model = SentenceTransformer(
                self.config.BART_MODEL_NAME,
                cache_folder=self.config.CACHE_DIR
            )
        
        logger.info("✅ BART 编码器加载成功")
        
        # ===== 加载 RoBERTa 编码器 =====
        logger.info("📥 加载 RoBERTa 编码器...")
        
        if not self.config.USE_DEFAULT_CACHE and self.config.LOCAL_MODEL_PATHS['roberta']:
            # 使用本地路径
            roberta_path = self.config.LOCAL_MODEL_PATHS['roberta']
            logger.info(f"   从本地路径加载: {roberta_path}")
            
            if not Path(roberta_path).exists():
                raise FileNotFoundError(f"RoBERTa 模型路径不存在: {roberta_path}")
            
            self.roberta_model = RepresentationModel(
                model_type="roberta",
                model_name=roberta_path,
                use_cuda=self.config.USE_CUDA
            )
        else:
            # 使用 Hugging Face 缓存或在线下载
            logger.info(f"   从 Hugging Face 加载: {self.config.ROBERTA_MODEL_NAME}")
            if self.config.CACHE_DIR:
                logger.info(f"   缓存目录: {self.config.CACHE_DIR}")
            else:
                logger.info(f"   使用默认缓存: ~/.cache/huggingface/")
            
            self.roberta_model = RepresentationModel(
                model_type="roberta",
                model_name=self.config.ROBERTA_MODEL_NAME,
                use_cuda=self.config.USE_CUDA,
                args={'cache_dir': self.config.CACHE_DIR} if self.config.CACHE_DIR else {}
            )
        
        logger.info("✅ RoBERTa 编码器加载成功")
    
    def encode_text(self, text: str):
        """对文本进行编码"""
        text_list = [text]
        
        # BART 编码
        bart_encoding = self.bart_model.encode(text_list)
        bart_encoding = bart_encoding.reshape((1, 1, bart_encoding.shape[1]))
        
        # RoBERTa 编码
        roberta_encoding = self.roberta_model.encode_sentences(text_list, combine_strategy="mean")
        roberta_encoding = roberta_encoding.reshape((1, 1, roberta_encoding.shape[1]))
        
        return bart_encoding, roberta_encoding
    
    def predict_single(self, text: str) -> Dict[str, Any]:
        """预测单个文本的类别"""
        # 编码文本
        bart_enc, roberta_enc = self.encode_text(text)
        
        # 进行预测
        predictions = self.model.predict([bart_enc, roberta_enc], verbose=0)
        
        # 获取预测结果
        predicted_id = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_id] * 100)
        predicted_label = self.id2label[predicted_id]
        
        # 获取所有类别的概率
        probabilities = {
            self.id2label[i]: float(predictions[0][i] * 100)
            for i in range(len(predictions[0]))
        }
        
        return {
            'text': text,
            'predicted_label': predicted_label,
            'confidence': round(confidence, 2),
            'probabilities': {k: round(v, 2) for k, v in probabilities.items()}
        }
    
    def predict_batch(self, texts: List[str]) -> Dict[str, Any]:
        """批量预测多个文本"""
        results = []
        for text in texts:
            try:
                result = self.predict_single(text)
                results.append(result)
            except Exception as e:
                results.append({
                    'text': text,
                    'error': str(e)
                })
        
        return {
            'count': len(results),
            'results': results
        }

# ===== FastAPI 应用 =====
app = FastAPI(
    title="MisRoBÆRTa 文本分类推理服务",
    description="支持本地模型加载的持久化推理服务",
    version="1.0.0"
)

# 全局模型实例
model_wrapper: Optional[ModelWrapper] = None

@app.on_event("startup")
async def startup_event():
    """服务启动时加载模型"""
    global model_wrapper
    
    # 获取模型和标签文件路径
    base_dir = Path(__file__).parent
    model_path = base_dir / "saved_models" / "model_20251007_123355.h5"
    label_path = base_dir / "saved_models" / "id2label_20251007_123355.pkl"
    
    # 检查文件是否存在
    if not model_path.exists():
        logger.error(f"❌ 模型文件不存在: {model_path}")
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    if not label_path.exists():
        logger.error(f"❌ 标签文件不存在: {label_path}")
        raise FileNotFoundError(f"Label file not found: {label_path}")
    
    # 配置模型
    config = ModelConfig()
    config.USE_CUDA = os.getenv('USE_CUDA', '0') == '1'
    
    # 从环境变量读取配置（可选）
    if os.getenv('BART_LOCAL_PATH'):
        config.USE_DEFAULT_CACHE = False
        config.LOCAL_MODEL_PATHS['bart'] = os.getenv('BART_LOCAL_PATH')
    
    if os.getenv('ROBERTA_LOCAL_PATH'):
        config.USE_DEFAULT_CACHE = False
        config.LOCAL_MODEL_PATHS['roberta'] = os.getenv('ROBERTA_LOCAL_PATH')
    
    if os.getenv('HF_CACHE_DIR'):
        config.CACHE_DIR = os.getenv('HF_CACHE_DIR')
    
    # 初始化模型
    model_wrapper = ModelWrapper(str(model_path), str(label_path), config)

@app.on_event("shutdown")
async def shutdown_event():
    """服务关闭时清理资源"""
    global model_wrapper
    logger.info("🛑 服务关闭，清理资源...")
    model_wrapper = None

# ===== API 端点 =====

@app.get("/")
async def root():
    """根路由"""
    return {
        "service": "MisRoBÆRTa 文本分类推理服务",
        "version": "1.0.0",
        "description": "支持本地模型的持久化推理服务",
        "endpoints": {
            "health": "GET /health",
            "predict": "POST /predict",
            "predict_batch": "POST /predict-batch",
            "cache_info": "GET /cache-info",
            "docs": "GET /docs"
        }
    }

@app.get("/health")
async def health_check():
    """健康检查"""
    if model_wrapper is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "status": "ok",
        "service": "MisRoBÆRTa 推理服务",
        "model_loaded": True,
        "use_cuda": model_wrapper.config.USE_CUDA,
        "use_local_cache": model_wrapper.config.USE_DEFAULT_CACHE,
        "message": "服务正常运行"
    }

@app.get("/cache-info")
async def cache_info():
    """查看缓存信息"""
    info = {
        "default_cache": "~/.cache/huggingface/",
        "current_cache": os.getenv('TRANSFORMERS_CACHE', '使用默认'),
        "hf_home": os.getenv('HF_HOME', '使用默认'),
    }
    
    if model_wrapper:
        info['config'] = {
            'use_default_cache': model_wrapper.config.USE_DEFAULT_CACHE,
            'cache_dir': model_wrapper.config.CACHE_DIR,
            'bart_path': model_wrapper.config.LOCAL_MODEL_PATHS['bart'],
            'roberta_path': model_wrapper.config.LOCAL_MODEL_PATHS['roberta'],
        }
    
    return info

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """预测单个文本"""
    if model_wrapper is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    try:
        result = model_wrapper.predict_single(request.text)
        return result
    except Exception as e:
        logger.error(f"预测错误: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict-batch", response_model=BatchPredictResponse)
async def predict_batch(request: BatchPredictRequest):
    """批量预测"""
    if model_wrapper is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not request.texts:
        raise HTTPException(status_code=400, detail="Texts list cannot be empty")
    
    if len(request.texts) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 texts per request")
    
    for i, text in enumerate(request.texts):
        if not text or not text.strip():
            raise HTTPException(status_code=400, detail=f"Text at index {i} is empty")
    
    try:
        result = model_wrapper.predict_batch(request.texts)
        return result
    except Exception as e:
        logger.error(f"批量预测错误: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

# ===== 主函数 =====
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='FastAPI 推理服务')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='服务监听地址')
    parser.add_argument('--port', type=int, default=8000, help='服务监听端口')
    parser.add_argument('--workers', type=int, default=1, help='工作进程数')
    parser.add_argument('--cuda', type=int, default=0, help='使用 CUDA (0=False, 1=True)')
    parser.add_argument('--cache-dir', type=str, help='Hugging Face 缓存目录')
    parser.add_argument('--bart-path', type=str, help='BART 本地模型路径')
    parser.add_argument('--roberta-path', type=str, help='RoBERTa 本地模型路径')
    
    args = parser.parse_args()
    
    # 设置环境变量
    os.environ['USE_CUDA'] = str(args.cuda)
    
    if args.cache_dir:
        os.environ['HF_CACHE_DIR'] = args.cache_dir
    
    if args.bart_path:
        os.environ['BART_LOCAL_PATH'] = args.bart_path
    
    if args.roberta_path:
        os.environ['ROBERTA_LOCAL_PATH'] = args.roberta_path
    
    logger.info(f"🚀 启动 FastAPI 服务...")
    logger.info(f"   监听地址: {args.host}:{args.port}")
    logger.info(f"   工作进程: {args.workers}")
    logger.info(f"   使用 CUDA: {bool(args.cuda)}")
    if args.cache_dir:
        logger.info(f"   缓存目录: {args.cache_dir}")
    if args.bart_path:
        logger.info(f"   BART 路径: {args.bart_path}")
    if args.roberta_path:
        logger.info(f"   RoBERTa 路径: {args.roberta_path}")
    
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level="info"
    )