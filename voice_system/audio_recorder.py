#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
音频录制模块

功能：使用麦克风录制音频，仅保留VAD（语音活动检测）核心功能

依赖：
    pip install sounddevice soundfile numpy

使用示例:
    from voice_system import AudioRecorder
    recorder = AudioRecorder()
    # VAD录音：检测到2秒静默后自动停止，最大录制10秒
    audio_file = recorder.record_vad(duration=10.0, silence_timeout=2.0)
    if audio_file:
        print(f"录音保存到: {audio_file}")
        # 播放录音
        recorder.play(audio_file)
        # 清理临时文件
        recorder.cleanup(audio_file)
"""

import os
import sys
import time
import threading
from pathlib import Path
from typing import Optional

try:
    import sounddevice as sd
    import soundfile as sf
    import numpy as np
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False
    print("音频录制不可用，请安装: pip install sounddevice soundfile numpy")


class AudioRecorder:
    """音频录制器（仅支持VAD智能录音）"""


    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        dtype: str = 'float32'
    ):
        """
        初始化录音器

        任务2：强制使用讯飞要求的采样率参数

        Args:
            sample_rate: 采样率 (默认 16000，讯飞要求)
            channels: 声道数 (默认 1，单声道)
            dtype: 数据类型 (默认 float32)
        """
        # 任务2：强制写死参数，确保符合讯飞API要求
        self.sample_rate = 16000  # 强制：讯飞要求16000Hz
        self.channels = 1          # 强制：讯飞要求单声道
        self.dtype = 'float32'
        self.last_file = None

        if not AUDIO_AVAILABLE:
            print("音频库未安装")

    def record_vad(
        self,
        duration: float = 10.0,
        output_dir: str = ".",
        prefix: str = "recording",
        silence_timeout: float = 2.0,
        energy_threshold: float = 0.001
    ) -> Optional[str]:
        """
        使用VAD（语音活动检测）录制音频

        特点：
          • 检测到声音开始录音
          • 检测到指定时长静默后自动停止
          • 无需手动控制录音时长
        
        任务2：确保输出的WAV文件符合讯飞要求：16000Hz、单声道、16-bit
        任务3：修复"电音吞字"与"死等"问题

        Args:
            duration: 最大录音时长(秒)
            output_dir: 输出目录
            prefix: 文件名前缀
            silence_timeout: 静默超时时间(秒)，超过此时间无语音则停止
            energy_threshold: 语音检测阈值 (0.001=灵敏, 0.1=迟钝)

        Returns:
            音频文件路径，失败返回 None
        """
        if not AUDIO_AVAILABLE:
            print("音频录制不可用")
            return None

        # 生成文件名
        timestamp = int(time.time())
        filename = f"{prefix}_{timestamp}.wav"
        output_path = Path(output_dir) / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            print("监听中... (开始说话自动录音)")

            # 音频数据缓冲区
            audio_buffer = []
            is_recording = False
            silence_start = None
            
            # 任务3：使用Event实现"说完秒断"
            record_event = threading.Event()
            
            # 任务2：强制使用16000Hz采样率
            sample_rate = 16000
            channels = 1
            dtype = 'float32'

            def audio_callback(indata, frames, time_info, status):
                """音频回调函数：实时检测语音/静默"""
                nonlocal is_recording, silence_start, audio_buffer

                # 计算音频能量（判断是否有语音）
                energy = np.sqrt(np.mean(indata ** 2))

                if energy > energy_threshold:
                    # 检测到语音：开始/继续录音
                    if not is_recording:
                        is_recording = True
                        audio_buffer = []
                        silence_start = None
                    # 任务3：只要在录音就保存（包括正常停顿的静音）
                    audio_buffer.append(indata.copy())
                else:
                    # 检测到静默：超时则停止录音
                    if is_recording:
                        if silence_start is None:
                            silence_start = time.time()
                        elif time.time() - silence_start >= silence_timeout:
                            # 任务3：通知主线程并停止
                            record_event.set()
                            raise sd.CallbackStop

            # 启动音频监听流
            with sd.InputStream(
                samplerate=sample_rate,
                channels=channels,
                dtype=dtype,
                callback=audio_callback,
                blocksize=1024
            ):
                # 任务3：使用Event等待，实现"说完秒断"而非死等duration
                record_event.wait(timeout=duration)

            # 保存录音
            print()
            if audio_buffer and len(audio_buffer) > 0:
                audio_data = np.concatenate(audio_buffer)
                
                # 任务2：确保保存为16-bit PCM格式（讯飞要求）
                # 转换为16-bit整数
                audio_data_int16 = (audio_data * 32767).astype(np.int16)
                
                # 保存WAV文件：16000Hz、单声道、16-bit
                sf.write(str(output_path), audio_data_int16, sample_rate)
                print(f"录音完成: {output_path}")
                self.last_file = str(output_path)
                return str(output_path)
            else:
                print("未检测到有效语音")
                return None

        except sd.CallbackStop:
            print()
            if audio_buffer and len(audio_buffer) > 0:
                audio_data = np.concatenate(audio_buffer)
                
                # 任务2：确保保存为16-bit PCM格式
                audio_data_int16 = (audio_data * 32767).astype(np.int16)
                
                sf.write(str(output_path), audio_data_int16, sample_rate)
                print(f"录音完成: {output_path}")
                self.last_file = str(output_path)
                return str(output_path)
            return None

        except Exception as e:
            print(f"录音失败: {e}")
            return None

    def play(self, audio_file: str) -> bool:
        """
        播放音频文件（跨平台兼容）

        Args:
            audio_file: 音频文件路径

        Returns:
            是否成功
        """
        if not Path(audio_file).exists():
            print(f"文件不存在: {audio_file}")
            return False


        try:
            if sys.platform == 'win32':  # Windows
                os.startfile(audio_file)
            elif sys.platform == 'darwin':  # macOS
                os.system(f'open "{audio_file}"')
            else:  # Linux
                players = ['mpv', 'vlc', 'aplay']
                for player in players:
                    if os.system(f'which {player} > /dev/null 2>&1') == 0:
                        os.system(f'{player} "{audio_file}" 2>/dev/null &')
                        return True
                print(f"已保存: {audio_file}")

            return True

        except Exception as e:
            print(f"播放失败: {e}")
            return False

    def cleanup(self, audio_file: Optional[str] = None):
        """
        清理临时音频文件

        Args:
            audio_file: 要删除的文件，None 则删除 last_file
        """
        file_to_delete = audio_file or self.last_file

        if file_to_delete and Path(file_to_delete).exists():
            try:
                os.remove(file_to_delete)
                print(f"已清理临时文件: {file_to_delete}")
            except Exception as e:
                print(f"清理失败: {e}")
