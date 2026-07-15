"""
语音交互系统

基于RAG知识库的语音对话系统，支持：
  • 语音识别 (Whisper)
  • 语音合成 (Edge TTS)
  • RAG知识库检索
  • 连续语音对话

核心模块:
  - ConversationManager: 语音对话管理器（主入口）
  - AudioRecorder: 麦克风录音
  - SpeechToText: 语音识别
  - TextToSpeech: 语音合成

快速开始:
    from voice_system import ConversationManager
    manager = ConversationManager()
    manager.run()
"""

from .settings import (
    STT_CONFIG,
    TTS_CONFIG,
    AUDIO_CONFIG,
)

from .audio_recorder import AudioRecorder
from .speech_to_text import SpeechToText
from .minimax import TextToSpeech
from .conversation import ConversationManager

# 讯飞模块（可选）
try:
    from .xunfei import XunFeiSTT, XunFeiTTS
    XUNFEI_AVAILABLE = True
except ImportError:
    XUNFEI_AVAILABLE = False

__all__ = [
    # 配置
    'STT_CONFIG',
    'TTS_CONFIG',
    'AUDIO_CONFIG',
    # 模块
    'AudioRecorder',
    'SpeechToText',
    'TextToSpeech',
    'ConversationManager',
    # 讯飞模块
    'XunFeiSTT',
    'XunFeiTTS',
    'XUNFEI_AVAILABLE',
]
