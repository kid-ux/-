#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语音识别模块

功能：将音频转换为文字

依赖：
    pip install websocket-client

使用示例:
    from speech_to_text import SpeechToText

    stt = SpeechToText()
    text = stt.recognize("audio.wav")
"""

import os
from pathlib import Path
from typing import Optional

# 优先使用讯飞云服务进行语音识别
# 如果讯飞服务不可用，尝试使用本地Whisper
try:
    from .xunfei import XunFeiSTT
    STT_AVAILABLE = True
    USE_XUNFEI = True
except ImportError:
    try:
        import whisper
        import torch
        STT_AVAILABLE = True
        USE_XUNFEI = False
    except ImportError:
        STT_AVAILABLE = False
        USE_XUNFEI = False


class SpeechToText:
    """语音识别器 - 讯飞云服务优先"""

    def __init__(
        self,
        model_size: str = "small",
        language: str = "zh",
        device: Optional[str] = None
    ):
        """
        初始化语音识别器

        Args:
            model_size: 模型大小 (仅Whisper有效: tiny/base/small/medium/large)
            language: 识别语言 (zh/en)
            device: 运行设备
        """
        self.model_size = model_size
        self.language = language
        self.model = None
        self.use_xunfei = USE_XUNFEI

        if USE_XUNFEI:
            # 使用讯飞语音识别
            print("使用讯飞云服务进行语音识别")
            self.stt = XunFeiSTT(language="zh_cn" if language == "zh" else "en_us")
        elif not STT_AVAILABLE:
            print("警告: 语音识别不可用（请安装讯飞SDK或Whisper）")
        else:
            # 使用本地Whisper
            print(f"使用本地 Whisper 进行语音识别")

            # 自动选择设备
            if device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self.device = device

            # 加载模型
            self._load_model()

    def _load_model(self):
        """加载 Whisper 模型"""
        try:
            print(f"加载 Whisper {self.model_size} 模型...")
            self.model = whisper.load_model(
                self.model_size,
                device=self.device
            )
            print(f"模型加载成功 ({self.device})")

        except Exception as e:
            print(f"模型加载失败: {e}")
            self.model = None

    def recognize(self, audio_file: str, auto_cleanup: bool = True) -> str:
        """
        识别音频文件

        Args:
            audio_file: 音频文件路径
            auto_cleanup: 是否自动删除音频文件

        Returns:
            识别到的文字
        """
        if self.use_xunfei:
            # 使用讯飞云服务识别
            return self._recognize_xunfei(audio_file, auto_cleanup)
        elif self.model:
            # 使用本地Whisper识别
            return self._recognize_whisper(audio_file, auto_cleanup)
        else:
            return ""

    def _recognize_xunfei(self, audio_file: str, auto_cleanup: bool) -> str:
        """
        使用讯飞API识别

        Args:
            audio_file: 音频文件路径
            auto_cleanup: 是否自动删除音频文件

        Returns:
            识别到的文字
        """
        try:
            text = self.stt.recognize(audio_file, auto_cleanup=auto_cleanup)
            return text if text else ""
        except Exception as e:
            print(f"讯飞识别失败: {e}")
            return ""

    def _recognize_whisper(self, audio_file: str, auto_cleanup: bool) -> str:
        """
        使用Whisper识别

        Args:
            audio_file: 音频文件路径
            auto_cleanup: 是否自动删除音频文件

        Returns:
            识别到的文字
        """
        audio_path = Path(audio_file)
        if not audio_path.exists():
            return ""

        try:
            # 识别 - 使用中文优化
            result = self.model.transcribe(
                audio_file,
                language=self.language,
                task="transcribe",
                fp16=False  # 兼容性更好
            )

            text = result["text"].strip()

            # 清理临时文件
            if auto_cleanup:
                try:
                    if audio_file.endswith(".wav"):
                        os.remove(audio_file)
                except:
                    pass

            return text

        except Exception:
            return ""


def test():
    """测试语音识别"""
    print("语音识别测试")
    stt = SpeechToText()


if __name__ == "__main__":
    test()
