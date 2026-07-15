#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语音合成模块 (Text-to-Speech) - MiniMax API 版本

功能：将文字转换为语音

依赖：
    pip install websockets aiohttp

使用示例:
    from voice_system import TextToSpeech

    tts = TextToSpeech()
    tts.speak("你好世界")
"""

import asyncio
import json
import os
import ssl
import subprocess
import sys
import time
import aiohttp
from typing import Optional, Union

try:
    import websockets
    WEBSOCKETS_AVAILABLE = True
except ImportError:
    WEBSOCKETS_AVAILABLE = False
    print("⚠️  WebSocket 不可用，请安装: pip install websockets")

try:
    import aiohttp
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False
    print("⚠️  aiohttp 不可用，请安装: pip install aiohttp")


class StreamAudioPlayer:
    """流式音频播放器"""

    def __init__(self):
        self.mpv_process = None

    def start_mpv(self):
        """启动 MPV 播放器"""
        try:
            mpv_command = ["mpv", "--no-cache", "--no-terminal", "--", "fd://0"]
            self.mpv_process = subprocess.Popen(
                mpv_command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print("✓ MPV 播放器已启动")
            return True
        except FileNotFoundError:
            print("✗ 错误: 未找到 mpv，请安装 mpv")
            return False
        except Exception as e:
            print(f"✗ 启动 mpv 失败: {e}")
            return False

    def play_audio_chunk(self, hex_audio: str) -> bool:
        """播放音频片段"""
        try:
            if self.mpv_process and self.mpv_process.stdin:
                audio_bytes = bytes.fromhex(hex_audio)
                self.mpv_process.stdin.write(audio_bytes)
                self.mpv_process.stdin.flush()
                return True
        except Exception as e:
            print(f"✗ 播放失败: {e}")
            return False
        return False

    def stop(self):
        """停止播放器"""
        if self.mpv_process:
            if self.mpv_process.stdin and not self.mpv_process.stdin.closed:
                self.mpv_process.stdin.close()
            try:
                self.mpv_process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.mpv_process.terminate()


class TextToSpeech:
    """语音合成器 - MiniMax API 版本"""


    # 可用的语音列表
    VOICES = {
        "male-qn-qingse": "男声-青涩",
        "male-qn-jingying": "男声-精英",
        "male-qn-badao": "男声-霸道",
        "male-qn-yuwen": "男声-语文",
        "female-shaonv": "女声-少女",
        "female-yujie": "女声-御姐",
        "female-xiaoqiang": "女声-小乔",
        "female-baiyang": "女声-白杨",
    }


    def __init__(
        self,
        voice: str = "male-qn-qingse",
        speed: int = 1,
        vol: int = 1,
        pitch: int = 0,
        model: str = "speech-2.8-hd",
        file_format: str = "wav"
    ):
        """
        初始化语音合成器

        Args:
            voice: 语音ID
            speed: 语速 (0.5-2.0)
            vol: 音量 (0.1-10.0)
            pitch: 音调 (-12-12)
            model: 使用的模型
            file_format: 音频格式 (mp3/wav)
        """
        self.voice = voice
        self.speed = speed
        self.vol = vol
        self.pitch = pitch
        self.model = model
        self.file_format = file_format
        
        # 任务3：保存播放器实例以便停止
        self.player = StreamAudioPlayer()

        if not WEBSOCKETS_AVAILABLE:
            print("⚠️  WebSocket 不可用，请安装: pip install websockets")

    async def _establish_connection(self, api_key: str, app_id: str = None):
        """建立 WebSocket 连接（已移除App-ID）"""
        # 使用 HTTP API 代替 WebSocket（更稳定）
        url = "https://api.minimax.chat/v1/t2a_v2"
        
        # 任务3：移除App-ID字段传递
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        return url, headers

    async def _synthesize_http(self, api_key: str, text: str):
        """使用 HTTP API 合成语音（已增加超时和容错）"""
        url = "https://api.minimax.chat/v1/t2a_v2"


        payload = {
            "model": self.model,
            "text": text,
            "voice_setting": {
                "voice_id": self.voice,
                "speed": self.speed,
                "vol": self.vol,
                "pitch": self.pitch,
                "english_normalization": False
            },
            "audio_setting": {
                "sample_rate": 32000,
                "bitrate": 128000,
                "format": self.file_format,
                "channel": 1
            }
        }


        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }


        try:
            # 任务5：增加超时配置
            timeout = aiohttp.ClientTimeout(total=15)  # 15秒超时
            
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(url, json=payload, headers=headers) as response:
                    # 获取原始响应
                    raw_data = await response.read()

                    # 尝试解析为 JSON
                    try:
                        json_data = json.loads(raw_data.decode('utf-8'))

                        # 检查是否有错误
                        if "base_resp" in json_data:
                            err_code = json_data.get("base_resp", {}).get("status_code", 0)
                            err_msg = json_data.get("base_resp", {}).get("status_msg", "未知错误")
                            if err_code != 0 and err_code != 1000:
                                print(f"✗ API 错误 {err_code}: {err_msg}")
                                return None


                        # 检查是否有音频数据（在 data.audio 字段中，是十六进制编码）
                        if "data" in json_data and "audio" in json_data["data"]:
                            hex_audio = json_data["data"]["audio"]
                            if hex_audio:
                                # 将十六进制转换为二进制
                                audio_data = bytes.fromhex(hex_audio)
                                print(f"✓ 音频合成成功: {len(audio_data)} bytes")
                                return audio_data


                        print(f"⚠️  API 返回 JSON 但无音频: {json_data}")
                        return None


                    except json.JSONDecodeError:
                        # 不是 JSON，可能是直接的音频数据
                        pass


                    # 检查是否是直接的音频数据
                    content_type = response.headers.get('Content-Type', '')


                    if response.status == 200 and len(raw_data) > 1000:
                        print(f"✓ 音频合成成功: {len(raw_data)} bytes, 类型: {content_type}")
                        return raw_data
                    else:
                        print(f"✗ 错误: 状态={response.status}, 大小={len(raw_data)}, 类型={content_type}")
                        print(f"✗ 返回内容预览: {raw_data[:200]}")
                        return None
        
        # 任务5：增加超时和容错处理
        except asyncio.TimeoutError:
            print("✗ 请求超时: 语音合成服务响应超时")
            return None
        except aiohttp.ClientError as e:
            print(f"✗ 网络错误: {str(e)}")
            return None
        except Exception as e:
            print(f"✗ 请求错误: {str(e)}")
            return None


    async def _start_task(self, websocket, text: str):
        """发送任务开始请求并接收音频流（WebSocket 方式，保留备用）"""
        # 发送任务开始
        start_msg = {
            "event": "task_start",
            "model": self.model,
            "voice_setting": {
                "voice_id": self.voice,
                "speed": self.speed,
                "vol": self.vol,
                "pitch": self.pitch,
                "english_normalization": False
            },
            "audio_setting": {
                "sample_rate": 32000,
                "bitrate": 128000,
                "format": self.file_format,
                "channel": 1
            }
        }
        await websocket.send(json.dumps(start_msg))
        response = json.loads(await websocket.recv())


        if response.get("event") != "task_started":
            return None, 0


        # 发送文本
        await websocket.send(json.dumps({
            "event": "task_continue",
            "text": text
        }))


        # 接收音频数据
        chunk_counter = 0
        total_audio_size = 0
        audio_data = b""


        while True:
            try:
                response = json.loads(await websocket.recv())


                if "data" in response and "audio" in response["data"]:
                    audio = response["data"]["audio"]
                    if audio:
                        chunk_counter += 1
                        audio_bytes = bytes.fromhex(audio)
                        total_audio_size += len(audio_bytes)
                        audio_data += audio_bytes


                if response.get("is_final"):
                    print(f"✓ 音频合成完成: {chunk_counter} 个片段")
                    return audio_data, total_audio_size


            except Exception as e:
                print(f"✗ 错误: {e}")
                break


        return audio_data, total_audio_size


    async def _close_connection(self, websocket):
        """关闭连接"""
        if websocket:
            try:
                await websocket.send(json.dumps({"event": "task_finish"}))
                await websocket.close()
            except Exception:
                pass


    def speak(
        self,
        text: str,
        output_file: Optional[str] = None,
        play: bool = False,  # 任务4：默认不播放，由前端控制
        cleanup: bool = True
    ) -> Optional[str]:
        """
        将文字转换为语音

        任务4：默认play=False，只返回音频文件路径，由前端SocketIO发送

        Args:
            text: 要转换的文字
            output_file: 输出文件路径，None 则自动生成
            play: 是否播放（默认False，避免服务器端强行播放）
            cleanup: 是否删除临时文件

        Returns:
            音频文件路径，失败返回 None
        """
        if not AIOHTTP_AVAILABLE:
            print("提示: aiohttp 不可用，请安装: pip install aiohttp")
            return None


        if not text or not text.strip():
            print("提示: 输入文字为空")
            return None


        # 获取 API Key - 优先从环境变量，其次从配置文件
        api_key = os.getenv("MINIMAX_API_KEY")
        if not api_key:
            # 从配置文件加载
            try:
                from RAG.config import load_config
                config = load_config()
                api_key = config.get('minimax_api_key', '')
            except:
                pass
        
        if not api_key:
            print("提示: 请设置环境变量 MINIMAX_API_KEY 或在 RAG/config.py 中配置")
            return None


        # 生成文件名
        if output_file is None:
            output_file = f"tts_output_{int(time.time())}.{self.file_format}"


        player = StreamAudioPlayer()
        audio_data = b""


        try:
            # 使用 HTTP API 合成
            async def run_synthesis():
                nonlocal audio_data
                audio_data = await self._synthesize_http(api_key, text)
                return audio_data


            audio_data = asyncio.run(run_synthesis())

            if not audio_data:
                print("✗ 语音合成失败")
                return None


            # 保存到文件
            with open(output_file, "wb") as f:
                f.write(audio_data)
            print(f"✓ 音频已保存: {output_file}")

            # 任务4：只在play=True时播放（保留本地测试备用）
            if play:
                try:
                    if os.name == 'nt':  # Windows
                        import winsound
                        winsound.PlaySound(output_file, winsound.SND_FILENAME)
                        print("✓ 播放完成")
                    elif sys.platform == 'darwin':  # macOS
                        subprocess.run(['afplay', output_file], timeout=60, check=False)
                        print("✓ 播放完成")
                    else:  # Linux
                        subprocess.run(['mpv', '--no-cache', output_file], timeout=60, check=False)
                        print("✓ 播放完成")
                except Exception as e:
                    print(f"⚠️ 播放失败: {e}")
                    print(f"音频已保存到: {output_file}")

            # 任务4：清理临时文件（如果需要）
            if cleanup:
                try:
                    time.sleep(0.5)
                    if os.path.exists(output_file):
                        os.remove(output_file)
                except:
                    pass

            # 任务4：稳定返回音频文件的绝对路径
            return os.path.abspath(output_file)


        except Exception as e:
            print(f"✗ 语音合成失败: {e}")
            player.stop()
            return None

    def stop(self):
        """
        任务3：停止当前音频播放
        """
        if hasattr(self, 'player') and self.player:
            self.player.stop()
            print("✓ TTS 播放已停止")


    def speak_with_bytes(
        self,
        text: str
    ) -> Optional[bytes]:
        """
        任务4：新接口 - 直接返回音频二进制数据，供SocketIO发送到前端

        Args:
            text: 要转换的文字

        Returns:
            音频二进制数据，失败返回 None
        """
        if not AIOHTTP_AVAILABLE:
            print("提示: aiohttp 不可用，请安装: pip install aiohttp")
            return None

        if not text or not text.strip():
            print("提示: 输入文字为空")
            return None

        # 获取 API Key
        api_key = os.getenv("MINIMAX_API_KEY")
        if not api_key:
            try:
                from RAG.config import load_config
                config = load_config()
                api_key = config.get('minimax_api_key', '')
            except:
                pass
        
        if not api_key:
            print("提示: 请设置环境变量 MINIMAX_API_KEY 或在 RAG/config.py 中配置")
            return None

        try:
            # 使用 HTTP API 合成
            async def run_synthesis():
                return await self._synthesize_http(api_key, text)

            audio_data = asyncio.run(run_synthesis())

            if audio_data:
                print(f"✓ 音频合成成功: {len(audio_data)} bytes")
                return audio_data
            else:
                print("✗ 语音合成失败")
                return None

        except Exception as e:
            print(f"✗ 语音合成失败: {e}")
            return None


    def speak_async(self, text: str, output_file: Optional[str] = None) -> Optional[str]:
        """
        异步合成语音（不阻塞）

        Args:
            text: 要转换的文字
            output_file: 输出文件路径

        Returns:
            音频文件路径
        """
        import threading

        def _synthesize_background():
            self.speak(text, output_file=output_file, play=False, cleanup=False)

        thread = threading.Thread(target=_synthesize_background, daemon=True)
        thread.start()

        return "正在后台合成..."


    def play(self, audio_file: str, wait: bool = True) -> bool:
        """
        播放音频文件

        Args:
            audio_file: 音频文件路径
            wait: 是否等待播放完成

        Returns:
            是否成功
        """
        import subprocess
        import sys

        if not os.path.exists(audio_file):
            return False

        try:
            if sys.platform == 'darwin':
                subprocess.run(['afplay', audio_file], check=True, timeout=300)
            elif sys.platform == 'win32':
                subprocess.run([
                    'powershell', '-c',
                    f'(New-Object Media.SoundPlayer "{audio_file}").PlaySync()'
                ], check=True, timeout=300)
            else:
                players = ['mpv', 'vlc', 'paplay', 'aplay']
                for player in players:
                    if subprocess.run(['which', player], capture_output=True).returncode == 0:
                        if wait:
                            subprocess.run([player, audio_file], check=True, timeout=300)
                        else:
                            subprocess.run([player, audio_file, '&'], check=False)
                        return True
            return True
        except Exception:
            return False


    def set_voice(self, voice: str):
        """
        设置语音

        Args:
            voice: 语音ID
        """
        if voice in self.VOICES:
            self.voice = voice
        else:
            print(f"⚠️  未知的语音: {voice}")
            print(f"可用语音: {', '.join(self.VOICES.keys())}")


    def list_voices(self) -> dict:
        """
        列出可用语音

        Returns:
            语音字典
        """
        return self.VOICES


    @staticmethod
    def get_recommended_voice() -> str:
        """获取推荐的语音"""
        return "male-qn-qingse"
