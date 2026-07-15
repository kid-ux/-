"""
系统配置模块

包含所有可配置的参数
"""

# 语音识别 (Whisper) 配置
STT_CONFIG = {
    "model_size": "base",  # tiny/base/small/medium/large
    "language": "zh",       # 识别语言
}

# 语音合成 (Edge TTS) 配置
TTS_CONFIG = {
    "voice": "zh-CN-XiaoxiaoNeural",  # 默认语音
    "rate": "+0%",                     # 语速
    "volume": "+0%",                   # 音量
    "output_format": "mp3",            # 输出格式
}

# 录音配置
AUDIO_CONFIG = {
    "sample_rate": 16000,   # 采样率
    "duration": 4.0,        # 默认录音时长(秒)
    "channels": 1,          # 声道数
}

# 对话配置
CONVERSATION_CONFIG = {
    "max_history": 100,      # 最大对话历史轮数
    "auto_listen": True,    # 是否自动监听
    "silence_threshold": 2.0,  # 静默检测阈值(秒)
}

# RAG 配置 
from pathlib import Path
RAG_CONFIG = {
    "documents_dir": Path("./documents"),  # 文档目录
    "md5_file": Path("./md5.text"),        # MD5 记录文件
    "chroma_db": Path("./chroma_db"),      # 向量数据库目录
}
