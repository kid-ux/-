# 配置模块 - RAG知识库配置
import os
from typing import Dict, Any, List

# ===================== 路径配置 =====================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
documents_dir = os.path.join(CURRENT_DIR, "documents")
md5_path = os.path.join(CURRENT_DIR, "md5.text")
collection_name = "rag"
persist_directory = os.path.join(CURRENT_DIR, "chroma_db")

# ===================== 文本分割配置 =====================
chunk_size = 1000
chunk_overlap = 100
separators: List[str] = ["\n\n", "\n", ".", "!", "?", "。", "！", "？", ""]
max_spliter_char_number = 100

# ===================== 检索配置 =====================
SIMILARITY_TOP_K = 5
SIMILARITY_THRESHOLD = 0.8  

# ===================== API 密钥与模型配置 =====================

# 1. 硅基流动 (SiliconFlow) - 专用于 BGE 向量检索模型
SILICONFLOW_API_KEY = "sk-wbawxxukaycstldcriopapypniucadshswgfbgrkusncsvbp"
EMBEDDING_MODEL = "BAAI/bge-m3"  

# 2. Minimax - 专用于对话大模型
# 用户的MiniMax API密钥（sk-api-开头）
MINIMAX_API_KEY = "sk-api-uBWmRtzT-JjJFJfK4IKnkXEgRpIeMZocd_I0qkW7u7KJKY4jyDCglV24O80StpaSDIAkvl5PCA28qRpaVK9OVg0QkyLYfPLj343KemcU7OJQnd6DhQU3t-w"
# 使用正确的MiniMax模型名称
CHAT_MODEL = "abab6.5s-chat"
# temperature 应该在 0-2 之间
CHAT_TEMPERATURE = 0.7  

# ===================== 语义分割配置 =====================
SEMANTIC_CHUNKING_CONFIG = {
    "model_name": EMBEDDING_MODEL,
    "chunk_size": chunk_size,
    "chunk_overlap": chunk_overlap,
    "similarity_threshold": SIMILARITY_THRESHOLD,
    "min_sentence_length": 10,
    "max_sentence_length": 2000,
}

# ===================== 支持的文档格式 =====================
SUPPORTED_FORMATS = [".txt", ".md", ".pdf", ".docx"]

# ===================== 唯一的 load_config 函数 =====================
def load_config() -> Dict[str, Any]:
    return {
        "md5_path": str(md5_path),
        "collection_name": collection_name,
        "persist_directory": str(persist_directory),
        "documents_dir": str(documents_dir),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "separators": separators,
        "max_spliter_char_number": max_spliter_char_number,
        "similarity_top_k": SIMILARITY_TOP_K,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        
        "siliconflow_api_key": SILICONFLOW_API_KEY,
        "embedding_model": EMBEDDING_MODEL,
        "minimax_api_key": MINIMAX_API_KEY,
        # 任务3：删除minimax_group_id
        "chat_model": CHAT_MODEL,
        "chat_temperature": CHAT_TEMPERATURE,
        
        "semantic_chunking_config": SEMANTIC_CHUNKING_CONFIG,
        "supported_formats": SUPPORTED_FORMATS,
    }
