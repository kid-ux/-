#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
讯飞语音服务封装模块（新版API）

提供语音识别（STT）和语音合成（TTS）功能，基于讯飞开放平台API

依赖：
    pip install websocket-client aiohttp

使用示例:
    # 语音识别
    from xunfei import XunFeiSTT
    stt = XunFeiSTT()
    text = stt.recognize("audio.wav")

    # 语音合成
    from xunfei import XunFeiTTS
    tts = XunFeiTTS()
    audio_file = tts.speak("你好世界")
"""

import os
import json
import base64
import hashlib
import hmac
import time
import threading
import uuid
import urllib.parse
import ssl
import wave
from datetime import datetime, timezone, timedelta
from typing import Optional

try:
    import websocket
    WEBSOCKET_AVAILABLE = True
except ImportError:
    WEBSOCKET_AVAILABLE = False
    print("警告: websocket-client 未安装，请运行: pip install websocket-client")


# ============================================================================
# 讯飞语音识别 (STT) - 新版API
# ============================================================================

class RTASRClient:
    """讯飞实时语音识别客户端（新版本API）"""

    # 固定参数
    FIXED_PARAMS = {
        "audio_encode": "pcm_s16le",
        "lang": "autodialect",
        "samplerate": "16000",
        "vad_eos": "10000"  # 依然保持宽容度
    }
    AUDIO_FRAME_SIZE = 1280  # 每帧音频字节数
    FRAME_INTERVAL_MS = 40    # 每帧发送间隔（毫秒）


    # 讯飞API配置
    APP_ID = "c93a8019"
    ACCESS_KEY_ID = "8ba38dc848fbb71d458e5571c7b38c06"
    ACCESS_KEY_SECRET = "MzI3YjMyNjVmMDc1NWI1MjQyM2EzYWZk"

    # API地址
    BASE_WS_URL = "wss://office-api-ast-dx.iflyaisol.com/ast/communicate/v1"


    def __init__(self, audio_path: str):
        self.audio_path = audio_path
        self.ws = None
        self.is_connected = False
        self.recv_thread = None
        self.session_id = None
        self.is_sending_audio = False
        self.audio_file_size = 0
        self.result_text = ""  # 这里存放拼接后的完整句子


    def _get_audio_file_size(self) -> int:
        """获取音频文件大小"""
        try:
            with open(self.audio_path, "rb") as f:
                f.seek(0, 2)
                return f.tell()
        except Exception as e:
            print(f"【获取文件大小失败】{str(e)}")
            return 0


    def _get_utc_time(self) -> str:
        """生成UTC时间格式"""
        beijing_tz = timezone(timedelta(hours=8))
        now = datetime.now(beijing_tz)
        return now.strftime("%Y-%m-%dT%H:%M:%S%z")


    def _generate_auth_params(self) -> dict:
        """生成鉴权参数（严格按字典序排序）"""
        auth_params = {
            "accessKeyId": self.ACCESS_KEY_ID,
            "appId": self.APP_ID,
            "uuid": uuid.uuid4().hex,
            "utc": self._get_utc_time(),
            **self.FIXED_PARAMS
        }

        # 过滤空值 → 字典序排序 → URL编码
        sorted_params = dict(sorted([
            (k, v) for k, v in auth_params.items()
            if v is not None and str(v).strip() != ""
        ]))
        
        base_str = "&".join([
            f"{urllib.parse.quote(k, safe='')}={urllib.parse.quote(str(v), safe='')}"
            for k, v in sorted_params.items()
        ])

        # HMAC-SHA1 加密 + Base64编码
        signature = hmac.new(
            self.ACCESS_KEY_SECRET.encode("utf-8"),
            base_str.encode("utf-8"),
            hashlib.sha1
        ).digest()
        auth_params["signature"] = base64.b64encode(signature).decode("utf-8")
        return auth_params


    def connect(self) -> bool:
        """建立WebSocket连接"""
        try:
            auth_params = self._generate_auth_params()
            params_str = urllib.parse.urlencode(auth_params)
            full_ws_url = f"{self.BASE_WS_URL}?{params_str}"

            # 保持 60 秒长连接，不轻易断开
            self.ws = websocket.create_connection(full_ws_url, timeout=60)
            self.is_connected = True
            time.sleep(0.5)

            self.recv_thread = threading.Thread(target=self._recv_msg, daemon=True)
            self.recv_thread.start()
            return True
        except Exception as e:
            print(f"【连接失败】{str(e)}")
            return False


    def _recv_msg(self):
        """接收服务端消息"""
        import socket
        while self.is_connected and self.ws:
            try:
                self.ws.settimeout(10)
                msg = self.ws.recv()
                if not msg:
                    break

                if isinstance(msg, str):
                    try:
                        msg_json = json.loads(msg)
                        if msg_json.get('msg_type') == 'result':
                            data = msg_json.get('data', {})
                            
                            try:
                                st_data = data.get('cn', {}).get('st', {})
                                result_type = st_data.get('type', '1')
                                
                                # type='0' 表示讯飞判定一个单句说完了
                                if result_type == '0':
                                    sentence_text = ""
                                    rt_list = st_data.get('rt', [])
                                    for rt_item in rt_list:
                                        ws_list = rt_item.get('ws', [])
                                        for ws in ws_list:
                                            cw_list = ws.get('cw', [])
                                            for cw in cw_list:
                                                if 'w' in cw:
                                                    sentence_text += cw['w']
                                    
                                    # 🌟 核心修复 1：把单句追加到总文本中，绝对不能清空！
                                    self.result_text += sentence_text
                                    print(f"【接收到单句】: {sentence_text}")
                                    
                                    # 🌟 核心修复 2：绝对不能在这里写 break！必须继续监听后面的句子！
                                    
                            except Exception as e:
                                pass

                        # 更新会话ID
                        if (msg_json.get('msg_type') == 'action' 
                            and 'sessionId' in msg_json.get('data', {})):
                            self.session_id = msg_json['data']['sessionId']
                    except json.JSONDecodeError:
                        pass
            except socket.timeout:
                continue
            except Exception as e:
                err_str = str(e)
                if "lost" in err_str.lower() or "closed" in err_str.lower() or "close" in err_str.lower():
                    print(f"【接收】服务端已处理完毕并断开连接。")
                    self.is_connected = False
                elif "timed out" in err_str.lower() or "timeout" in err_str.lower():
                    continue
                else:
                    print(f"【接收异常】{err_str}")
                break
        
        print("【接收线程结束】")


    def send_audio(self) -> bool:
        """发送音频数据"""
        if not self.is_connected or not self.ws:
            print("【发送】连接已断开，尝试重连...")
            if not self.connect():
                print("【发送】重连失败")
                return False

        self.is_sending_audio = True
        frame_index = 0
        self.audio_file_size = self._get_audio_file_size()

        try:
            with open(self.audio_path, "rb") as f:
                while True:
                    chunk = f.read(self.AUDIO_FRAME_SIZE)
                    if not chunk:
                        break

                    if not self.is_connected:
                        break

                    self.ws.send_binary(chunk)
                    frame_index += 1
                    time.sleep(0.005)

                # 🌟 发送结束标记，告诉讯飞“文件传完了，你算完最后一句就可以挂电话了”
                end_msg = {"end": True}
                if self.session_id:
                    end_msg["sessionId"] = self.session_id
                self.ws.send(json.dumps(end_msg))

            return True
        except Exception as e:
            print(f"【发送失败】{str(e)}")
            return False
        finally:
            self.is_sending_audio = False


    def close(self):
        """关闭连接"""
        if self.is_connected and self.ws:
            self.is_connected = False
            try:
                self.ws.close()
            except:
                pass


class XunFeiSTT:
    """讯飞语音识别器 - 新版API"""

    # 讯飞API配置
    APP_ID = "c93a8019"
    ACCESS_KEY_ID = "8ba38dc848fbb71d458e5571c7b38c06"
    ACCESS_KEY_SECRET = "MzI3YjMyNjVmMDc1NWI1MjQyM2EzYWZk"

    def __init__(self, language: str = "zh_cn"):
        self.language = language
        self.result_text = ""


    def recognize(self, audio_file: str, auto_cleanup: bool = True) -> str:
        if not WEBSOCKET_AVAILABLE:
            print("错误: websocket-client 未安装")
            return ""

        pcm_file = self._convert_to_pcm(audio_file)
        if not pcm_file:
            return ""

        max_retries = 3
        temp_pcm_file = pcm_file
        temp_auto_cleanup = auto_cleanup
        temp_audio_file = audio_file
        
        try:
            for attempt in range(max_retries):
                try:
                    print(f"【尝试 {attempt + 1}/{max_retries}】连接讯飞服务...")
                    
                    client = RTASRClient(temp_pcm_file)
                    
                    if not client.connect():
                        print(f"【尝试 {attempt + 1}】连接失败")
                        if attempt < max_retries - 1:
                            time.sleep(1)
                            continue
                        return ""

                    if not client.send_audio():
                        print(f"【尝试 {attempt + 1}】音频发送失败")
                        client.close()
                        if attempt < max_retries - 1:
                            time.sleep(1)
                            continue
                        return ""

                    # 🌟 核心修复 3：耐心等待服务端处理完毕断开连接，不能一有结果就提前断开！
                    estimated_duration = (client.audio_file_size // 1280) * 40 / 1000
                    wait_time = int(estimated_duration) + 3
                    print(f"【等待结果】预估文件时长 {estimated_duration:.1f} 秒，最高耐心等待 {wait_time} 秒...")

                    for i in range(wait_time * 10):
                        # 如果讯飞处理完所有音频并主动断开了连接，说明彻底结束了
                        if not client.is_connected:
                            break
                        # 绝对不要再用 if len(client.result_text) > 0: break 这个愚蠢的早产逻辑了！
                        time.sleep(0.1)

                    print(f"【最终拼装识别结果】: {client.result_text}")
                    client.close()
                    self.result_text = client.result_text
                    
                    return self.result_text

                except Exception as e:
                    print(f"【尝试 {attempt + 1}】识别错误: {str(e)}")
                    if attempt < max_retries - 1:
                        time.sleep(1)
                        continue
                    return ""
        finally:
            if temp_auto_cleanup and temp_pcm_file != temp_audio_file:
                try:
                    if os.path.exists(temp_pcm_file):
                        os.remove(temp_pcm_file)
                except:
                    pass


    def _convert_to_pcm(self, audio_file: str) -> str:
        try:
            if audio_file.endswith('.pcm'):
                return audio_file

            if audio_file.endswith('.wav'):
                pcm_file = audio_file.replace('.wav', '.pcm')
                with wave.open(audio_file, 'rb') as wav:
                    frames = wav.readframes(wav.getnframes())
                    with open(pcm_file, 'wb') as pcm:
                        pcm.write(frames)
                return pcm_file

            return audio_file

        except Exception as e:
            print(f"【转换错误】{str(e)}")
            return audio_file


# ============================================================================
# 讯飞语音合成 (TTS) - 保持不变
# ============================================================================

class XunFeiTTS:
    """讯飞语音合成器 - 在线语音合成（流式版）"""

    APPID = "c93a8019"
    API_SECRET = "MzI3YjMyNjVmMDc1NWI1MjQyM2EzYWZk"
    API_KEY = "8ba38dc848fbb71d458e5571c7b38c06"

    HOST = "tts-api.xfyun.cn"
    PATH = "/v2/tts"
    URL = f"wss://{HOST}{PATH}"

    VOICES = {
        "xiaoyan": "青年女声",
        "xiaoyuan": "青年女声",
        "aisjiuxu": "讯飞小旭",
        "aisxping": "讯飞小萍",
        "aisjinger": "讯飞京儿",
        "aisbabyxu": "讯飞宝旭",
    }

    def __init__(self, voice="xiaoyan", speed=50, volume=50, pitch=50, output_format="mp3"):
        self.voice = voice
        self.speed = speed
        self.volume = volume
        self.pitch = pitch
        self.output_format = output_format


    def _get_auth_url(self) -> str:
        now = datetime.now()
        date = now.strftime("%a, %d %b %Y %H:%M:%S GMT")
        signature_origin = f"host: {self.HOST}\ndate: {date}\nGET {self.PATH} HTTP/1.1"
        signature_sha = hmac.new(
            self.API_SECRET.encode('utf-8'),
            signature_origin.encode('utf-8'),
            digestmod=hashlib.sha256
        ).digest()
        signature_sha_base64 = base64.b64encode(signature_sha).decode('utf-8')
        authorization_origin = (
            f'api_key="{self.API_KEY}", algorithm="hmac-sha256", '
            f'headers="host date request-line", signature="{signature_sha_base64}"'
        )
        authorization = base64.b64encode(authorization_origin.encode('utf-8')).decode('utf-8')
        params = {"authorization": authorization, "date": date, "host": self.HOST}
        return f"{self.URL}?{urllib.parse.urlencode(params)}"


    def speak(self, text: str, output_file: Optional[str] = None, play: bool = True, cleanup: bool = True) -> Optional[str]:
        if not WEBSOCKET_AVAILABLE:
            print("错误: websocket-client 未安装")
            return None
        if not text or not text.strip():
            return None
        if output_file is None:
            output_file = f"xunfei_tts_{int(time.time())}.{self.output_format}"

        audio_chunks = []
        audio_lock = threading.Lock()

        def on_message(ws, message):
            try:
                data = json.loads(message)
                if data.get("code", 0) != 0:
                    ws.close()
                    return
                if "data" in data:
                    status = data["data"].get("status", 0)
                    audio = data["data"].get("audio", "")
                    if audio:
                        audio_bytes = base64.b64decode(audio)
                        with audio_lock:
                            audio_chunks.append(audio_bytes)
                    if status == 2:
                        ws.close()
            except Exception: pass

        def on_error(ws, error): pass
        def on_close(ws, close_status_code, close_msg): pass

        def on_open(ws):
            def send_text():
                try:
                    aue = "lame" if self.output_format == "mp3" else "pcm"
                    params = {
                        "common": {"app_id": self.APPID},
                        "business": {
                            "aue": aue, "auf": "audio/L16;rate=16000",
                            "vcn": self.voice, "speed": self.speed,
                            "volume": self.volume, "pitch": self.pitch,
                            "tte": "utf8"
                        },
                        "data": {
                            "status": 2,
                            "text": base64.b64encode(text.encode('utf-8')).decode('utf-8')
                        }
                    }
                    ws.send(json.dumps(params))
                except Exception:
                    ws.close()
            threading.Thread(target=send_text, daemon=True).start()

        try:
            ws = websocket.WebSocketApp(
                self._get_auth_url(),
                on_message=on_message,
                on_error=on_error,
                on_close=on_close
            )
            ws.on_open = on_open
            ws.run_forever(sslopt={"cert_reqs": ssl.CERT_NONE})
        except Exception:
            return None

        if audio_chunks:
            full_audio = b"".join(audio_chunks)
            aue = "lame" if self.output_format == "mp3" else "pcm"
            if self.output_format == "wav" or aue == "pcm":
                import numpy as np
                audio_array = np.frombuffer(full_audio, dtype=np.int16)
                with wave.open(output_file, 'wb') as wav_file:
                    wav_file.setnchannels(1)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(16000)
                    wav_file.writeframes(audio_array.tobytes())
            else:
                with open(output_file, 'wb') as f:
                    f.write(full_audio)

            if play:
                self._play_audio(output_file)

            if cleanup:
                try:
                    time.sleep(1)
                    if os.path.exists(output_file): os.remove(output_file)
                except: pass
            return output_file
        return None

    def _play_audio(self, audio_file: str):
        import subprocess
        import sys
        if not os.path.exists(audio_file): return
        try:
            if sys.platform == 'win32':
                subprocess.run(['powershell', '-c', f'(New-Object Media.SoundPlayer "{audio_file}").PlaySync()'], check=True, timeout=60)
            elif sys.platform == 'darwin':
                subprocess.run(['afplay', audio_file], check=True, timeout=60)
        except Exception: pass

    def set_voice(self, voice: str):
        if voice in self.VOICES: self.voice = voice

    def list_voices(self) -> dict:
        return self.VOICES


def recognize_audio(audio_file: str) -> str:
    stt = XunFeiSTT()
    return stt.recognize(audio_file)

def synthesize_speech(text: str, output_file: Optional[str] = None) -> Optional[str]:
    tts = XunFeiTTS()
    return tts.speak(text, output_file=output_file)