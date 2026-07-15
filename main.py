#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
健康陪伴系统 - 中央控制枢纽
功能：统一管理语音对话、知识库、记忆库的后台服务，集成AD静默多轮监测、文本/语音双交互及健康数据看板
"""

import os
import sys
import json
import threading
import tempfile
import time
from datetime import datetime
from pathlib import Path
from functools import wraps

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from flask import Flask, render_template, request, jsonify, send_file, session, redirect, url_for
    from flask_socketio import SocketIO, emit
    from werkzeug.utils import secure_filename
    from werkzeug.security import check_password_hash, generate_password_hash
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "flask", "flask-socketio", "eventlet", "werkzeug"])
    from flask import Flask, render_template, request, jsonify, session, redirect, url_for
    from flask_socketio import SocketIO, emit
    from werkzeug.utils import secure_filename

try:
    from flask_httpauth import HTTPBasicAuth
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "flask-httpauth"])
    from flask_httpauth import HTTPBasicAuth

from voice_system.conversation import ConversationManager
from voice_system.acoustic_analyzer import AcousticFeatureExtractor
from RAG.rag_service import RagService

try:
    import sounddevice as sd
    import numpy as np
    import soundfile as sf
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "sounddevice", "numpy", "soundfile"])
    import sounddevice as sd
    import numpy as np
    import soundfile as sf

try:
    from pydub import AudioSegment
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pydub"])
    from pydub import AudioSegment

try:
    from apscheduler.schedulers.background import BackgroundScheduler
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "apscheduler"])
    from apscheduler.schedulers.background import BackgroundScheduler

app = Flask(
    __name__,
    template_folder='templates',
    static_folder='static'
)

# Session密钥持久化 - 从文件读取，不存在则生成
SESSION_SECRET_FILE = os.path.join(PROJECT_ROOT, '.session_secret')
if os.path.exists(SESSION_SECRET_FILE):
    with open(SESSION_SECRET_FILE, 'rb') as f:
        app.config['SECRET_KEY'] = f.read()
else:
    secret_key = os.urandom(24)
    with open(SESSION_SECRET_FILE, 'wb') as f:
        f.write(secret_key)
    app.config['SECRET_KEY'] = secret_key

app.config['SESSION_TYPE'] = 'filesystem'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Dashboard 认证配置
auth = HTTPBasicAuth()
USERS = {
    "admin": generate_password_hash("123456")
}

# SOS 紧急状态
sos_active = False
sos_trigger_time = None

# 最后交互时间（用于智能防打扰）
last_interaction_time = datetime.now()

# 定时提醒配置
scheduler = BackgroundScheduler()
reminder_interval_minutes = 30  # 默认30分钟提醒一次

# 系统配置路径
SYSTEM_CONFIG_FILE = os.path.join(PROJECT_ROOT, 'system_config.json')

USER_PROFILE_FILE = os.path.join(PROJECT_ROOT, 'user_profile.json')
CHAT_LOGS_FILE = os.path.join(PROJECT_ROOT, 'chat_logs.json')
HEALTH_LOGS_FILE = os.path.join(PROJECT_ROOT, 'health_logs.json')
FAMILY_MESSAGES_FILE = os.path.join(PROJECT_ROOT, 'family_messages.json')

conversation_manager = None
rag_service = None
is_recording = False
record_stop_event = threading.Event()

chat_log_lock = threading.Lock()
profile_lock = threading.Lock()
health_log_lock = threading.Lock()
family_messages_lock = threading.Lock()  # 家属留言文件读写锁
config_lock = threading.Lock()
ad_buffer_lock = threading.Lock()
history_lock = threading.Lock()  # conversation_manager.history 读写锁
interaction_lock = threading.Lock()  # last_interaction_time 读写锁

ad_audio_buffer = []
ad_text_buffer = []


# ==================== 认证相关 ====================
def require_auth(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get('authenticated'):
            return jsonify({'status': 'error', 'message': '请先登录'}), 401
        return f(*args, **kwargs)
    return decorated_function


# ==================== 定时提醒 ====================
def send_periodic_reminder():
    """智能情境感知主动关怀引擎"""
    global sos_active, last_interaction_time, conversation_manager, rag_service, is_recording
    
    # 如果处于紧急状态、服务未就绪，或长辈正在录音，绝对禁止主动打扰
    if sos_active or not conversation_manager or not rag_service or is_recording:
        return
    
    config = load_system_config()
    
    # 1. 检查免打扰时间 (DND)
    try:
        now = datetime.now()
        start_time = datetime.strptime(config.get('dnd_start', '22:00'), '%H:%M').time()
        end_time = datetime.strptime(config.get('dnd_end', '08:00'), '%H:%M').time()
        current_time = now.time()
        
        # 判断是否在免打扰区间 (支持跨天，如 22:00 到 08:00)
        if start_time <= end_time:
            if start_time <= current_time <= end_time:
                return
        else:  # 跨天
            if current_time >= start_time or current_time <= end_time:
                return
    except Exception:
        pass

    # 2. 检查绝对静默期 (Idle Detection)
    # 如果长辈在设定的间隔周期内 (如 30 分钟) 刚刚交互过，则跳过本次提醒，不造成骚扰
    interval_mins = config.get('proactive_interval_minutes', 30)
    idle_time = (datetime.now() - last_interaction_time).total_seconds() / 60.0
    if idle_time < (interval_mins * 0.8):  # 如果静默时间还不到周期的 80%，跳过
        return
        
    # 3. 触发大模型动态生成情境关怀
    def _trigger_llm():
        try:
            socketio.emit('status', {'state': 'thinking', 'msg': '正在关心长辈...'})
            conversation_manager.interrupt_speaking()
            
            # 调用 rag_service 生成智能话术
            smart_greeting = rag_service.generate_smart_reminder()
            
            socketio.emit('subtitle', {'role': 'ai', 'text': smart_greeting})
            conversation_manager.speak(smart_greeting)
            append_chat_log('ai', f"[系统主动关怀] {smart_greeting}")
            
            # 更新交互时间，防止紧接着又触发
            global last_interaction_time
            last_interaction_time = datetime.now()
            socketio.emit('status', {'state': 'idle', 'msg': '准备就绪'})
        except Exception:
            pass
            
    threading.Thread(target=_trigger_llm, daemon=True).start()


def start_scheduler():
    """启动定时提醒调度器"""
    global scheduler, reminder_interval_minutes
    if not scheduler.running:
        scheduler.add_job(func=send_periodic_reminder, trigger='interval', minutes=reminder_interval_minutes, id='health_reminder')
        scheduler.start()


def stop_scheduler():
    """停止定时提醒调度器"""
    global scheduler
    if scheduler.running:
        scheduler.shutdown()


# ==================== SOS 紧急响应 ====================
@socketio.on('trigger_sos')
def handle_sos():
    """触发SOS紧急求助"""
    global sos_active, sos_trigger_time
    sos_active = True
    sos_trigger_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    sos_message = "检测到紧急求助信号！正在通知家属..."
    socketio.emit('sos_status', {'active': True, 'trigger_time': sos_trigger_time})
    socketio.emit('sos_alarm', to=None)  # 广播给dashboard
    socketio.emit('subtitle', {'role': 'ai', 'text': sos_message})
    
    # 将语音播报放到独立后台线程，防止阻塞WebSocket
    def _sos_speak():
        if conversation_manager:
            conversation_manager.interrupt_speaking()
            conversation_manager.speak("检测到紧急求助！已通知家属和看护人员，请稍等，马上有人来帮助您！")
            
    threading.Thread(target=_sos_speak, daemon=True).start()


@socketio.on('cancel_sos')
def handle_cancel_sos():
    """取消SOS紧急求助"""
    global sos_active
    sos_active = False
    socketio.emit('sos_status', {'active': False})
    socketio.emit('subtitle', {'role': 'ai', 'text': "已取消紧急求助，系统已恢复正常。"})


@socketio.on('mark_message_read')
def handle_mark_message_read(data):
    """标记留言为已读"""
    # 这里可以扩展实现真正的标记逻辑
    pass


# ==================== 远程广播 API ====================
@app.route('/api/broadcast', methods=['POST'])
@require_auth
def handle_broadcast():
    """家属远程强打断广播"""
    data = request.get_json()
    message = data.get('message', '').strip()
    if not message or not conversation_manager:
        return jsonify({'status': 'error', 'message': '数据无效或服务未启动'})
    
    def _execute_broadcast():
        conversation_manager.interrupt_speaking()
        socketio.emit('status', {'state': 'speaking', 'msg': '家属远程提醒中...'})
        socketio.emit('subtitle', {'role': 'ai', 'text': f"📢 【家属提醒】 {message}"})
        conversation_manager.speak(f"爷爷奶奶，收到家属提醒：{message}")
        append_chat_log('system', f"远程广播: {message}")
        socketio.emit('status', {'state': 'idle', 'msg': '🟢 准备就绪，请按住麦克风或打字'})
    
    threading.Thread(target=_execute_broadcast, daemon=True).start()
    return jsonify({'status': 'success'})


# ==================== AI照护简报 API ====================
@app.route('/api/report', methods=['GET'])
@require_auth
def generate_care_report():
    """大模型照护评估简报生成"""
    if not rag_service:
        return jsonify({'status': 'error', 'message': '大模型服务未启动'})
    
    try:
        logs = []
        if os.path.exists(CHAT_LOGS_FILE):
            with open(CHAT_LOGS_FILE, 'r', encoding='utf-8') as f:
                logs = json.load(f)[-50:]
        
        if not logs:
            return jsonify({'status': 'error', 'message': '暂无足够的对话数据用于评估'})
        
        context = "\n".join([f"{l['timestamp']} - {l['role']}: {l['text']}" for l in logs])
        
        config = load_system_config()
        status_map = {
            'normal': '身体健康，认知正常',
            'mci': '轻度认知障碍(MCI)',
            'mild_ad': '轻度阿尔茨海默病',
            'severe_ad': '中重度认知症'
        }
        cog_status = status_map.get(config.get('cognitive_status', 'normal'), '身体健康')
        
        prompt = f"""你是一名资深的老年健康与照护专家。当前长辈的健康阶段评估为：【{cog_status}】。
请根据以下老人最近的 50 轮对话记录，生成一份结构化的【智能照护评估简报】。
如果老人认知正常，请侧重于情绪陪伴与日常防跌倒/慢病提醒；如果是认知障碍，请侧重于精神行为症状(BPSD)分析与专业干预。
必须包含以下三个模块：
1. 情绪状态评估（客观分析老人近期的情绪波动）
2. 近期核心需求（提炼老人的生活或心理诉求）
3. 专业照护建议（给家属的具体执行建议）
请用严肃、专业的医学语境，字数控制在 400 字以内。
【近期对话记录】：
{context}"""
        
        response = rag_service.chat_model.invoke([
            ("system", "你是一个医学评估分析系统。"),
            ("user", prompt)
        ])
        report_content = response.content if hasattr(response, 'content') else str(response)
        
        return jsonify({'status': 'success', 'data': report_content})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})


def append_chat_log(role: str, text: str):
    with chat_log_lock:
        try:
            logs = []
            if os.path.exists(CHAT_LOGS_FILE):
                try:
                    with open(CHAT_LOGS_FILE, 'r', encoding='utf-8') as f:
                        logs = json.load(f)
                except:
                    logs = []
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            logs.append({'timestamp': timestamp, 'role': role, 'text': text})
            with open(CHAT_LOGS_FILE, 'w', encoding='utf-8') as f:
                json.dump(logs, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


def append_health_log(mmse: float, ad_prob: float, a_ratio: float = None, t_ratio: float = None, acoustic_radar: dict = None):
    """追加健康日志
    
    Args:
        mmse: MMSE评分
        ad_prob: AD风险概率
        a_ratio: 声学归因比例
        t_ratio: 语义归因比例
        acoustic_radar: 声学特征雷达图数据 {speaking_rate, pause_duration, pitch_variability, jitter, shimmer}
    """
    with health_log_lock:
        try:
            logs = []
            if os.path.exists(HEALTH_LOGS_FILE):
                try:
                    with open(HEALTH_LOGS_FILE, 'r', encoding='utf-8') as f:
                        raw_data = json.load(f)
                        # 兼容 { "value": [...] } 或直接是数组
                        if isinstance(raw_data, dict) and 'value' in raw_data:
                            logs = raw_data['value']
                        elif isinstance(raw_data, list):
                            logs = raw_data
                except:
                    logs = []
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            log_entry = {'timestamp': timestamp, 'mmse': mmse, 'ad_prob': ad_prob}
            if a_ratio is not None:
                log_entry['a_ratio'] = round(a_ratio, 4)
            if t_ratio is not None:
                log_entry['t_ratio'] = round(t_ratio, 4)
            if acoustic_radar is not None:
                log_entry['acoustic_radar'] = acoustic_radar
            logs.append(log_entry)
            with open(HEALTH_LOGS_FILE, 'w', encoding='utf-8') as f:
                json.dump(logs, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[健康日志] 写入失败: {e}")


def load_user_profile():
    if os.path.exists(USER_PROFILE_FILE):
        try:
            with open(USER_PROFILE_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {'name': '', 'medical_history': '', 'personality': '', 'latest_mmse': None}


def load_system_config():
    """加载系统配置"""
    default_config = {
        'ad_analyze_turns': 3,
        'proactive_interval_minutes': 30,
        'llm_temperature': 0.7,
        'memory_sensitivity': 0.3,
        'ai_persona': 'family',
        'custom_therapy': '',
        'cognitive_status': 'normal',
        'dnd_start': '22:00',
        'dnd_end': '08:00'
    }
    if os.path.exists(SYSTEM_CONFIG_FILE):
        try:
            with open(SYSTEM_CONFIG_FILE, 'r', encoding='utf-8') as f:
                config = json.load(f)
                return {**default_config, **config}
        except Exception:
            pass
    return default_config


def save_system_config(config_updates: dict):
    """保存系统配置并执行全局热更新"""
    global conversation_manager, rag_service, scheduler, reminder_interval_minutes
    with config_lock:
        try:
            current_config = load_system_config()
            current_config.update(config_updates)
            with open(SYSTEM_CONFIG_FILE, 'w', encoding='utf-8') as f:
                json.dump(current_config, f, ensure_ascii=False, indent=2)
            
            if rag_service and hasattr(rag_service, 'reload_system_config'):
                try: rag_service.reload_system_config()
                except Exception: pass
            
            # 打破TTS缓存壁垒
            if conversation_manager and hasattr(conversation_manager, 'tts'):
                try:
                    tts_class = conversation_manager.tts.__class__
                    new_voice = current_config.get('tts_voice', 'male-qn-qingse')
                    new_speed = float(current_config.get('tts_speed', 1.0))
                    try:
                        conversation_manager.tts = tts_class(voice=new_voice, speed=new_speed)
                    except TypeError:
                        conversation_manager.tts = tts_class(voice=new_voice)
                except Exception as e:
                    print(f"⚠️ TTS重载失败: {e}")

            # 刷新定时任务
            if 'reminder_interval' in config_updates or 'reminder_enabled' in config_updates:
                enabled = current_config.get('reminder_enabled', True)
                interval = int(current_config.get('reminder_interval', 30))
                reminder_interval_minutes = interval
                if scheduler.running and scheduler.get_job('health_reminder'):
                    scheduler.remove_job('health_reminder')
                if enabled:
                    scheduler.add_job(func=send_periodic_reminder, trigger='interval', minutes=interval, id='health_reminder')
            return True
        except Exception as e:
            import traceback
            traceback.print_exc()
            return False


def save_user_profile(profile_updates: dict):
    with profile_lock:
        try:
            current_profile = {}
            if os.path.exists(USER_PROFILE_FILE):
                with open(USER_PROFILE_FILE, 'r', encoding='utf-8') as f:
                    current_profile = json.load(f)
            
            current_profile.update(profile_updates)
            
            with open(USER_PROFILE_FILE, 'w', encoding='utf-8') as f:
                json.dump(current_profile, f, ensure_ascii=False, indent=2)
            return True
        except Exception:
            return False


def init_services():
    global conversation_manager, rag_service
    try:
        # 从系统配置读取TTS设置
        sys_config = load_system_config()
        tts_voice = sys_config.get('tts_voice', 'male-qn-qingse')
        tts_speed = sys_config.get('tts_speed', 1)
        
        conversation_manager = ConversationManager(
            tts_voice=tts_voice,
            tts_speed=tts_speed
        )
        if not conversation_manager.init_services():
            return False
        
        rag_service = conversation_manager.rag_service
        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
        return False


@app.route('/api/status', methods=['GET'])
def system_status_check():
    """系统状态探针 - 服务健康检查"""
    status = {
        'conversation_manager': conversation_manager is not None,
        'rag_service': rag_service is not None,
        'stt': conversation_manager.stt is not None if conversation_manager else False,
        'tts': conversation_manager.tts is not None if conversation_manager else False,
    }
    all_ok = all(status.values())
    return jsonify({
        'status': 'ok' if all_ok else 'error',
        'services': status
    })


@app.route('/')
def index():
    return render_template('elder.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'GET':
        return render_template('login.html')
    
    username = request.form.get('username', '')
    password = request.form.get('password', '')
    
    if username == 'admin' and password == '123456':
        session['authenticated'] = True
        session['username'] = username
        return redirect(url_for('dashboard'))
    
    return render_template('login.html', error='账号或密码错误，请重试')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if not session.get('authenticated'):
        return redirect(url_for('login'))
    return render_template('dashboard.html')


# ==================== 系统配置 API (热更新) ====================
@app.route('/api/system_config', methods=['GET', 'POST'])
@require_auth
def handle_system_config():
    """系统配置读取/更新 API"""
    if request.method == 'GET':
        config = load_system_config()
        return jsonify({'status': 'success', 'data': config})
    
    data = request.get_json()
    if not data:
        return jsonify({'status': 'error', 'message': '无效的请求数据'}), 400
    
    # 验证并更新配置
    valid_keys = ['ad_analyze_turns', 'proactive_interval_minutes', 'llm_temperature', 'memory_sensitivity', 'ai_persona', 'custom_therapy', 'tts_speed', 'tts_voice', 'reminder_enabled', 'reminder_interval', 'cognitive_status', 'dnd_start', 'dnd_end']
    updates = {k: v for k, v in data.items() if k in valid_keys}
    
    if 'llm_temperature' in updates:
        temp = updates['llm_temperature']
        if not isinstance(temp, (int, float)) or temp < 0 or temp > 2:
            return jsonify({'status': 'error', 'message': 'llm_temperature 必须在 0-2 之间'}), 400
    
    if 'memory_sensitivity' in updates:
        sensitivity = updates['memory_sensitivity']
        if not isinstance(sensitivity, (int, float)) or sensitivity < 0.1 or sensitivity > 0.5:
            return jsonify({'status': 'error', 'message': 'memory_sensitivity 必须在 0.1-0.5 之间'}), 400
    
    if 'ad_analyze_turns' in updates:
        turns = updates['ad_analyze_turns']
        if not isinstance(turns, int) or turns < 1 or turns > 10:
            return jsonify({'status': 'error', 'message': 'ad_analyze_turns 必须在 1-10 之间'}), 400
    
    if save_system_config(updates):
        return jsonify({'status': 'success', 'message': '配置已更新并热生效'})
    return jsonify({'status': 'error', 'message': '保存配置失败'}), 500


# ==================== AI 照护副驾 API ====================
@app.route('/api/copilot/chat', methods=['POST'])
@require_auth
def copilot_chat():
    """AI 照护副驾对话接口"""
    global rag_service
    
    if not rag_service:
        return jsonify({'status': 'error', 'message': '大模型服务未启动'}), 500
    
    data = request.get_json()
    question = data.get('question', '').strip()
    if not question:
        return jsonify({'status': 'error', 'message': '问题不能为空'}), 400
    
    try:
        # 加载对话日志和健康数据
        logs_context = ""
        
        # 获取最近100条对话记录
        if os.path.exists(CHAT_LOGS_FILE):
            with open(CHAT_LOGS_FILE, 'r', encoding='utf-8') as f:
                chat_logs = json.load(f)[-100:]
            if chat_logs:
                logs_context += "【近期对话记录】\n"
                for log in chat_logs:
                    role_name = "长辈" if log.get('role') == 'user' else "助手"
                    logs_context += f"{log.get('timestamp', '')} - {role_name}: {log.get('text', '')}\n"
        
        # 获取最新健康数据
        if os.path.exists(HEALTH_LOGS_FILE):
            with open(HEALTH_LOGS_FILE, 'r', encoding='utf-8') as f:
                health_logs = json.load(f)[-10:]
            if health_logs:
                logs_context += "\n【近期健康监测数据】\n"
                for log in health_logs:
                    logs_context += f"{log.get('timestamp', '')} - MMSE: {log.get('mmse', 'N/A')}, AD风险: {log.get('ad_prob', 'N/A')}\n"
        
        # 获取用户档案
        profile = load_user_profile()
        if profile.get('name') or profile.get('medical_history'):
            logs_context += "\n【用户档案】\n"
            if profile.get('name'):
                logs_context += f"称呼: {profile.get('name')}\n"
            if profile.get('medical_history'):
                logs_context += f"病史: {profile.get('medical_history')}\n"
        
        # 调用照护副驾
        answer = rag_service.ask_copilot(question, logs_context)
        
        return jsonify({'status': 'success', 'answer': answer})
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


# ==================== SOS API ====================
@app.route('/api/sos', methods=['GET', 'POST'])
def handle_sos_api():
    """SOS状态查询API"""
    global sos_active, sos_trigger_time
    
    if request.method == 'POST':
        data = request.get_json()
        action = data.get('action', '')
        
        if action == 'trigger':
            sos_active = True
            sos_trigger_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            socketio.emit('sos_status', {'active': True, 'trigger_time': sos_trigger_time})
            return jsonify({'status': 'success', 'message': 'SOS已触发'})
        elif action == 'cancel':
            sos_active = False
            socketio.emit('sos_status', {'active': False})
            return jsonify({'status': 'success', 'message': 'SOS已取消'})
    
    return jsonify({'status': 'success', 'active': sos_active, 'trigger_time': sos_trigger_time})


# ==================== 定时提醒 API ====================
@app.route('/api/reminder', methods=['GET', 'POST'])
def handle_reminder():
    """定时提醒配置API"""
    global reminder_interval_minutes, scheduler
    
    if request.method == 'GET':
        return jsonify({'status': 'success', 'interval_minutes': reminder_interval_minutes, 'running': scheduler.running})
    
    data = request.get_json()
    interval = data.get('interval_minutes', 30)
    enabled = data.get('enabled', True)
    
    if interval < 5:
        interval = 5
    if interval > 120:
        interval = 120
    
    reminder_interval_minutes = interval
    
    # 先判断任务是否存在，避免重复删除导致崩溃
    if scheduler.running and scheduler.get_job('health_reminder'):
        scheduler.remove_job('health_reminder')
    
    if enabled:
        scheduler.add_job(func=send_periodic_reminder, trigger='interval', minutes=reminder_interval_minutes, id='health_reminder')
    
    return jsonify({'status': 'success', 'interval_minutes': reminder_interval_minutes, 'enabled': enabled})


# ==================== 家属留言 API ====================
def load_family_messages():
    """加载家属留言"""
    if os.path.exists(FAMILY_MESSAGES_FILE):
        try:
            with open(FAMILY_MESSAGES_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return []


def save_family_message(message: str):
    """保存家属留言（线程安全）"""
    with family_messages_lock:
        try:
            messages = []
            if os.path.exists(FAMILY_MESSAGES_FILE):
                try:
                    with open(FAMILY_MESSAGES_FILE, 'r', encoding='utf-8') as f:
                        messages = json.load(f)
                except:
                    messages = []
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            messages.append({
                'timestamp': timestamp,
                'message': message,
                'read': False
            })
            with open(FAMILY_MESSAGES_FILE, 'w', encoding='utf-8') as f:
                json.dump(messages, f, ensure_ascii=False, indent=2)
            return True
        except Exception:
            return False


def mark_message_as_read(index: int):
    """标记留言为已读（线程安全）"""
    with family_messages_lock:
        try:
            messages = []
            if os.path.exists(FAMILY_MESSAGES_FILE):
                try:
                    with open(FAMILY_MESSAGES_FILE, 'r', encoding='utf-8') as f:
                        messages = json.load(f)
                except:
                    messages = []
            if 0 <= index < len(messages):
                messages[index]['read'] = True
                with open(FAMILY_MESSAGES_FILE, 'w', encoding='utf-8') as f:
                    json.dump(messages, f, ensure_ascii=False, indent=2)
            return True
        except Exception:
            return False


@app.route('/api/family_message', methods=['GET'])
def get_family_messages():
    """获取留言列表（老人端和家属都可访问）"""
    messages = load_family_messages()
    messages = sorted(messages, key=lambda x: x['timestamp'], reverse=True)[:20]
    return jsonify({'status': 'success', 'data': messages})


@app.route('/api/family_message', methods=['POST'])
@require_auth
def handle_family_message():
    """家属发送留言 API"""
    data = request.get_json()
    message = data.get('message', '').strip()
    if not message:
        return jsonify({'status': 'error', 'message': '留言内容不能为空'}), 400
    
    if save_family_message(message):
        # 通知老人端有新留言
        socketio.emit('new_message', {'from': 'family', 'message': message}, namespace='/')
        return jsonify({'status': 'success', 'message': '留言已送达'})
    return jsonify({'status': 'error', 'message': '保存失败'}), 500


@app.route('/api/family_message/unread', methods=['GET'])
def get_unread_messages():
    """获取未读留言（老人端调用）"""
    messages = load_family_messages()
    unread = [msg for msg in messages if not msg.get('read', False)]
    return jsonify({'status': 'success', 'data': unread, 'count': len(unread)})


@app.route('/api/elder_message', methods=['POST'])
def elder_send_message():
    """老人发送消息给家属（线程安全）"""
    data = request.get_json()
    message = data.get('message', '').strip()
    if not message:
        return jsonify({'status': 'error', 'message': '消息不能为空'}), 400
    
    with family_messages_lock:
        try:
            messages = []
            if os.path.exists(FAMILY_MESSAGES_FILE):
                try:
                    with open(FAMILY_MESSAGES_FILE, 'r', encoding='utf-8') as f:
                        messages = json.load(f)
                except:
                    messages = []
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            messages.append({
                'timestamp': timestamp,
                'message': message,
                'from': 'elder',  # 标记来自老人
                'read': True  # 老人发送的消息默认已读
            })
            with open(FAMILY_MESSAGES_FILE, 'w', encoding='utf-8') as f:
                json.dump(messages, f, ensure_ascii=False, indent=2)
            
            # 通知Dashboard有新消息
            socketio.emit('new_message', {'timestamp': timestamp, 'message': message}, namespace='/')
            
            return jsonify({'status': 'success', 'message': '消息已送达'})
        except Exception as e:
            return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/family_message/read', methods=['POST'])
def mark_message_read():
    """标记单条留言为已读（线程安全）"""
    data = request.get_json()
    index = data.get('index', -1)
    
    with family_messages_lock:
        messages = []
        if os.path.exists(FAMILY_MESSAGES_FILE):
            try:
                with open(FAMILY_MESSAGES_FILE, 'r', encoding='utf-8') as f:
                    messages = json.load(f)
            except:
                messages = []
        
        if 0 <= index < len(messages):
            messages[index]['read'] = True
            try:
                with open(FAMILY_MESSAGES_FILE, 'w', encoding='utf-8') as f:
                    json.dump(messages, f, ensure_ascii=False, indent=2)
                return jsonify({'status': 'success'})
            except Exception:
                pass
        return jsonify({'status': 'error', 'message': '标记失败'}), 400


@app.route('/api/family_message/read_all', methods=['POST'])
def mark_all_messages_read():
    """标记所有家属留言为已读（老人端查看时调用，线程安全）"""
    with family_messages_lock:
        messages = []
        if os.path.exists(FAMILY_MESSAGES_FILE):
            try:
                with open(FAMILY_MESSAGES_FILE, 'r', encoding='utf-8') as f:
                    messages = json.load(f)
            except:
                messages = []
        
        for msg in messages:
            if msg.get('from') != 'elder':
                msg['read'] = True
        
        try:
            with open(FAMILY_MESSAGES_FILE, 'w', encoding='utf-8') as f:
                json.dump(messages, f, ensure_ascii=False, indent=2)
            return jsonify({'status': 'success'})
        except Exception:
            return jsonify({'status': 'error', 'message': '标记失败'}), 500


@app.route('/api/profile', methods=['GET', 'POST'])
@require_auth
def handle_profile():
    if request.method == 'GET':
        return jsonify(load_user_profile())
    
    data = request.get_json()
    profile = {
        'name': data.get('name', ''),
        'medical_history': data.get('medical_history', ''),
        'personality': data.get('personality', '')
    }
    if save_user_profile(profile):
        return jsonify({'status': 'success'})
    return jsonify({'status': 'error'}), 500


@app.route('/api/health', methods=['GET'])
@require_auth
def get_health_data():
    """健康数据查询 - 读取HEALTH_LOGS_FILE真实数据"""
    try:
        if os.path.exists(HEALTH_LOGS_FILE):
            with open(HEALTH_LOGS_FILE, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
                # 兼容两种格式：{ "value": [...] } 或直接是数组
                if isinstance(raw_data, dict) and 'value' in raw_data:
                    return jsonify({'status': 'success', 'data': raw_data['value']})
                elif isinstance(raw_data, list):
                    return jsonify({'status': 'success', 'data': raw_data})
                else:
                    return jsonify({'status': 'success', 'data': raw_data.get('data', [])})
        return jsonify({'status': 'success', 'data': []})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/weather', methods=['GET'])
def get_weather():
    """获取天气信息（老人端调用）"""
    try:
        import urllib.request
        import urllib.parse
        
        # 使用wttr.in免费天气API（无需API key）
        url = "https://wttr.in/%E5%8C%97%E4%BA%AC?format=j1"
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=5) as response:
                data = json.loads(response.read().decode('utf-8'))
                
                current = data.get('current_condition', [{}])[0]
                temp = current.get('temp_C', '--')
                weather = current.get('weatherDesc', [{}])[0].get('value', '未知')
                humidity = current.get('humidity', '--')
                
                return jsonify({
                    'status': 'success',
                    'data': {
                        'temp': temp,
                        'weather': weather,
                        'humidity': humidity
                    }
                })
        except Exception as e:
            # 天气API失败时返回默认值
            return jsonify({
                'status': 'success',
                'data': {
                    'temp': '--',
                    'weather': '未知',
                    'humidity': '--'
                }
            })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/memories', methods=['GET', 'DELETE'])
@require_auth
def handle_memories():
    global rag_service
    if not rag_service: return jsonify({'status': 'error'}), 500
    
    if request.method == 'GET':
        try:
            memories = rag_service.vector_service.memory_store.get()
            if not memories or not memories.get('ids'): return jsonify({'status': 'success', 'data': []})
            
            ids = memories.get('ids', [])
            documents = memories.get('documents', [])
            metadatas = memories.get('metadatas', [])
            
            data = [{'id': mem_id, 'content': doc, 'metadata': meta} for mem_id, doc, meta in zip(ids, documents, metadatas)]
            return jsonify({'status': 'success', 'data': data})
        except Exception as e:
            return jsonify({'status': 'error', 'message': str(e)}), 500
    
    try:
        memory_id = request.args.get('id')
        if not memory_id: return jsonify({'status': 'error'}), 400
        rag_service.vector_service.memory_store.delete(ids=[memory_id])
        return jsonify({'status': 'success'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/knowledge', methods=['POST'])
@require_auth
def upload_knowledge():
    global rag_service
    if not rag_service: return jsonify({'status': 'error', 'message': 'RAG 服务未初始化'}), 500
    if 'file' not in request.files: return jsonify({'status': 'error', 'message': '没有上传文件'}), 400
    
    file = request.files['file']
    if file.filename == '': return jsonify({'status': 'error', 'message': '文件名为空'}), 400
    
    allowed_extensions = {'.txt', '.md'}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_extensions: return jsonify({'status': 'error', 'message': '仅支持上传 txt/md'}), 400
    
    try:
        temp_dir = os.path.join(PROJECT_ROOT, 'RAG', 'documents')
        os.makedirs(temp_dir, exist_ok=True)
        
        import hashlib
        
        safe_filename = secure_filename(file.filename) or f"upload_{int(time.time())}.txt"
        temp_path = os.path.join(temp_dir, safe_filename)
        file.save(temp_path)
        
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        content = file.read().decode('utf-8', errors='ignore')
        
        if content:
            # 内容hash用于去重
            content_hash = hashlib.md5(content.encode('utf-8')).hexdigest()
            
            splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            chunks = splitter.split_text(content)
            # metadata包含content_hash用于去重校验
            rag_service.vector_service.knowledge_store.add_texts(
                texts=chunks, 
                metadatas=[{'source': safe_filename, 'content_hash': content_hash} for _ in chunks]
            )
            return jsonify({'status': 'success', 'message': f'成功导入 {len(chunks)} 个片段', 'source': safe_filename, 'count': len(chunks)})
        return jsonify({'status': 'error', 'message': '文档处理失败'}), 500
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'处理失败: {str(e)}'}), 500


@app.route('/api/knowledge/text', methods=['POST'])
@require_auth
def submit_text_knowledge():
    global rag_service
    if not rag_service: return jsonify({'status': 'error', 'message': 'RAG 服务未初始化'}), 500
    
    data = request.get_json()
    title = data.get('title', '').strip()
    content = data.get('content', '').strip()
    if not content: return jsonify({'status': 'error', 'message': '内容不能为空'}), 400
    
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        import hashlib
        
        # 检查是否已存在相同内容（去重校验）
        content_hash = hashlib.md5(content.encode('utf-8')).hexdigest()
        
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_text(content)
        if not chunks: return jsonify({'status': 'error', 'message': '文本切分失败'}), 500
        
        source_name = title if title else f"文本录入_{int(time.time())}"
        
        # 添加内容hash到metadata用于去重校验
        rag_service.vector_service.knowledge_store.add_texts(
            texts=chunks, 
            metadatas=[{'source': source_name, 'content_hash': content_hash} for _ in chunks]
        )
        return jsonify({'status': 'success', 'message': f'成功导入 {len(chunks)} 个片段', 'count': len(chunks), 'source': source_name})
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'处理失败: {str(e)}'}), 500

@app.route('/api/knowledge/list', methods=['GET'])
@require_auth
def handle_knowledge_list():
    """知识库文档级管理接口 - 返回聚合后的文档列表"""
    global rag_service
    if not rag_service: return jsonify({'status': 'error', 'message': 'RAG 服务未初始化'}), 500
    
    try:
        knowledge_data = rag_service.vector_service.knowledge_store.get()
        if not knowledge_data or not knowledge_data.get('ids'):
            return jsonify({'status': 'success', 'data': [], 'documents': []})
        
        documents = knowledge_data.get('documents', [])
        metadatas = knowledge_data.get('metadatas', [])
        
        # 按 source 聚合文档
        doc_map = {}  # {source: {'count': N, 'chunks': []}}
        for i, meta in enumerate(metadatas):
            source = meta.get('source', '未知来源') if meta else '未知来源'
            if source not in doc_map:
                doc_map[source] = {'count': 0, 'chunks': []}
            doc_map[source]['count'] += 1
            doc_map[source]['chunks'].append({
                'id': knowledge_data['ids'][i],
                'content': documents[i] if i < len(documents) else '',
                'content_hash': meta.get('content_hash', '') if meta else ''
            })
        
        # 转换为列表格式
        documents_list = [
            {'source': source, 'chunk_count': data['count'], 'chunks': data['chunks']}
            for source, data in doc_map.items()
        ]
        
        return jsonify({'status': 'success', 'documents': documents_list, 'total_chunks': len(documents)})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/knowledge/chunks', methods=['GET'])
@require_auth
def handle_knowledge_chunks():
    """获取指定文档的切片列表"""
    global rag_service
    if not rag_service: return jsonify({'status': 'error', 'message': 'RAG 服务未初始化'}), 500
    
    source = request.args.get('source', '')
    if not source: return jsonify({'status': 'error', 'message': '缺少source参数'}), 400
    
    try:
        knowledge_data = rag_service.vector_service.knowledge_store.get()
        if not knowledge_data or not knowledge_data.get('ids'):
            return jsonify({'status': 'success', 'data': []})
        
        ids = knowledge_data.get('ids', [])
        documents = knowledge_data.get('documents', [])
        metadatas = knowledge_data.get('metadatas', [])
        
        chunks = []
        for i, meta in enumerate(metadatas):
            if meta and meta.get('source') == source:
                chunks.append({
                    'id': ids[i],
                    'content': documents[i] if i < len(documents) else ''
                })
        
        return jsonify({'status': 'success', 'data': chunks, 'source': source})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/knowledge', methods=['DELETE'])
@require_auth
def handle_knowledge_delete():
    """删除知识切片 - 支持按source批量删除"""
    global rag_service
    if not rag_service: return jsonify({'status': 'error', 'message': 'RAG 服务未初始化'}), 500
    
    try:
        chunk_id = request.args.get('id')
        source = request.args.get('source')
        
        if source:
            # 按source删除所有切片（一键删除同文档）
            knowledge_data = rag_service.vector_service.knowledge_store.get()
            if knowledge_data and knowledge_data.get('ids'):
                ids_to_delete = []
                metadatas = knowledge_data.get('metadatas', [])
                for i, meta in enumerate(metadatas):
                    if meta and meta.get('source') == source:
                        ids_to_delete.append(knowledge_data['ids'][i])
                
                if ids_to_delete:
                    rag_service.vector_service.knowledge_store.delete(ids=ids_to_delete)
                    return jsonify({'status': 'success', 'message': f'已删除文档「{source}」下的 {len(ids_to_delete)} 个切片', 'deleted_count': len(ids_to_delete)})
                else:
                    return jsonify({'status': 'error', 'message': '未找到匹配的切片'}), 404
            else:
                return jsonify({'status': 'error', 'message': '知识库为空'}), 404
        
        elif chunk_id:
            # 删除单个切片
            rag_service.vector_service.knowledge_store.delete(ids=[chunk_id])
            return jsonify({'status': 'success', 'message': '切片已删除'})
        
        else:
            return jsonify({'status': 'error', 'message': '缺少 id 或 source 参数'}), 400
            
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/chat', methods=['POST'])
def chat():
    global conversation_manager
    if not conversation_manager: return jsonify({'status': 'error', 'message': '对话服务未初始化'}), 500
    
    data = request.get_json()
    message = data.get('message', '')
    if not message: return jsonify({'status': 'error', 'message': '消息为空'}), 400
    
    try:
        response = conversation_manager.get_answer(message)
        conversation_manager.add_to_history('user', message)
        conversation_manager.add_to_history('assistant', response)
        return jsonify({'status': 'success', 'response': response})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/history', methods=['GET', 'DELETE'])
@require_auth
def get_chat_history():
    if request.method == 'DELETE':
        try:
            data = request.get_json() if request.is_json else {}
            index = data.get('index')
            
            if os.path.exists(CHAT_LOGS_FILE):
                with open(CHAT_LOGS_FILE, 'r', encoding='utf-8') as f:
                    logs = json.load(f)
                
                if index is not None and 0 <= index < len(logs):
                    # 删除单条
                    logs.pop(index)
                    message = '单条记录已删除'
                else:
                    # 清空全部
                    logs = []
                    message = '对话记录已清空'
                
                with open(CHAT_LOGS_FILE, 'w', encoding='utf-8') as f:
                    json.dump(logs, f, ensure_ascii=False, indent=2)
                
                return jsonify({'status': 'success', 'message': message})
            return jsonify({'status': 'error', 'message': '文件不存在'}), 400
        except Exception as e:
            return jsonify({'status': 'error', 'message': str(e)}), 500
    
    try:
        date_filter = request.args.get('date', '')
        if os.path.exists(CHAT_LOGS_FILE):
            with open(CHAT_LOGS_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if date_filter:
                    data = [log for log in data if log.get('timestamp', '').startswith(date_filter)]
                return jsonify({'status': 'success', 'data': data})
        return jsonify({'status': 'success', 'data': []})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/activity', methods=['GET'])
@require_auth
def get_activity_data():
    """获取近30天对话活跃度数据"""
    try:
        # 获取近30天的对话记录
        from datetime import timedelta
        thirty_days_ago = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
        
        if os.path.exists(CHAT_LOGS_FILE):
            with open(CHAT_LOGS_FILE, 'r', encoding='utf-8') as f:
                all_logs = json.load(f)
            
            # 过滤近30天的记录
            recent_logs = [log for log in all_logs if log.get('timestamp', '') >= thirty_days_ago]
            
            # 按日期统计对话次数
            activity_by_date = {}
            for log in recent_logs:
                date = log.get('timestamp', '')[:10]
                if date:
                    activity_by_date[date] = activity_by_date.get(date, 0) + 1
            
            # 生成近30天的完整数据
            result = []
            for i in range(30):
                d = (datetime.now() - timedelta(days=29-i)).strftime('%Y-%m-%d')
                result.append({
                    'date': d,
                    'count': activity_by_date.get(d, 0)
                })
            
            return jsonify({'status': 'success', 'data': result})
        return jsonify({'status': 'success', 'data': []})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@socketio.on('connect')
def handle_connect():
    emit('connected', {'status': 'ok'})


@socketio.on('disconnect')
def handle_disconnect(sid=None):
    global is_recording, record_stop_event, conversation_manager, rag_service
    if is_recording:
        record_stop_event.set()
        is_recording = False
    
    # 线程安全地处理断开时的记忆归档
    history_to_save = []
    if conversation_manager and rag_service:
        with history_lock:
            if conversation_manager.history:
                history_to_save = conversation_manager.history.copy()
                conversation_manager.history.clear()
        
        if history_to_save:
            def backup_memory():
                try:
                    rag_service.extract_and_store_memory(history_to_save)
                except Exception:
                    pass
            threading.Thread(target=backup_memory, daemon=True).start()


def background_memory_archive():
    """独立异步记忆归档线程 - 自动判断并执行归档（线程安全）"""
    def _archive():
        try:
            if not conversation_manager or not rag_service:
                return
            
            # 线程安全地复制 history
            with history_lock:
                history = conversation_manager.history.copy() if conversation_manager.history else []
            
            if not history or len(history) < 6:
                return
            print(f"[记忆归档] 检测到 {len(history)} 条历史，开始归档...")
            rag_service.extract_and_store_memory(history)
            
            # 线程安全地截断历史，保留最近2条（上下文连贯）
            with history_lock:
                if len(history) > 2:
                    conversation_manager.history = history[-2:]
                else:
                    conversation_manager.history.clear()
            print("[记忆归档] 归档完成")
        except Exception as e:
            print(f"[记忆归档] 归档异常: {e}")
    threading.Thread(target=_archive, daemon=True).start()


def check_exit_and_archive(question):
    exit_words = ['再见', '退出', '拜拜', '不聊了']
    if any(word in question.lower() for word in exit_words):
        farewell = "再见啦！有事您随时喊我～"

        socketio.emit('subtitle', {'role': 'ai', 'text': farewell})
        conversation_manager.speak(farewell)
        
        # 退出时立即触发一次完整归档
        if conversation_manager.history and rag_service:
            def _exit_archive():
                try:
                    rag_service.extract_and_store_memory(conversation_manager.history.copy())
                    conversation_manager.history.clear()
                except Exception:
                    pass
            threading.Thread(target=_exit_archive, daemon=False).start()
        return True
    return False


@socketio.on('send_text')
def handle_send_text(data):
    text = data.get('text', '')
    if not text: return
    if conversation_manager:
        conversation_manager.interrupt_speaking()
    threading.Thread(target=process_text_chat, args=(text,), daemon=True).start()


def process_text_chat(question):
    """文本聊天处理流（加入溯源追踪）"""
    global last_interaction_time
    last_interaction_time = datetime.now()
    
    try:
        socketio.emit('status', {'state': 'thinking', 'msg': '正在思考...'})
        append_chat_log('user', question)

        if check_exit_and_archive(question): return

        socketio.emit('status', {'state': 'speaking', 'msg': '正在回答...'})
        def subtitle_callback(sentence): socketio.emit('subtitle_chunk', {'text': sentence})
        
        answer = conversation_manager.get_answer(question, stream_callback=subtitle_callback)

        conversation_manager.add_to_history("user", question)
        conversation_manager.add_to_history("assistant", answer)
        append_chat_log('ai', answer)
        
        socketio.emit('status', {'state': 'idle', 'msg': '准备就绪'})
        
        # 非阻塞触发记忆归档检查
        background_memory_archive()
    except Exception as e:
        import traceback
        traceback.print_exc() # 强制暴露报错
        socketio.emit('status', {'state': 'idle', 'msg': '生成回答时发生了错误'})


@socketio.on('start_record')
def handle_start_record():
    global is_recording
    print(f"[DEBUG] start_record received, is_recording={is_recording}")
    if is_recording: return
    is_recording = True
    if conversation_manager:
        conversation_manager.interrupt_speaking()
    record_stop_event.clear()
    # 清空前端音频缓冲区
    global web_audio_buffer
    web_audio_buffer = []

@socketio.on('stop_record')
def handle_stop_record():
    print("[DEBUG] stop_record received")
    record_stop_event.set()

# 🌟 WebRTC 前端录音接收 🌟
web_audio_buffer = []
web_audio_meta = {'totalChunks': 0, 'received': 0, 'sampleRate': 16000}

@socketio.on('audio_start')
def handle_audio_start(data):
    global web_audio_buffer, web_audio_meta
    web_audio_buffer = []
    web_audio_meta = {
        'totalChunks': data.get('totalChunks', 0),
        'received': 0,
        'sampleRate': data.get('sampleRate', 16000)
    }
    print(f"[WebRTC] 开始接收音频，共 {web_audio_meta['totalChunks']} 个分块")

@socketio.on('audio_chunk')
def handle_audio_chunk(data):
    global web_audio_buffer, web_audio_meta
    chunk = data.get('chunk', [])
    if chunk:
        web_audio_buffer.extend(chunk)
    web_audio_meta['received'] += 1

@socketio.on('audio_end')
def handle_audio_end(data):
    global web_audio_meta
    print(f"[WebRTC] 音频接收完成，共 {web_audio_meta['received']}/{web_audio_meta['totalChunks']} 个分块")
    threading.Thread(target=process_web_audio, daemon=True).start()

def convert_webm_to_pcm(webm_path: str, pcm_path: str) -> bool:
    """将WebM音频转换为PCM格式（讯飞需要）"""
    import shutil
    import subprocess
    import os
    
    # 优先使用pydub（更可靠）
    try:
        from pydub import AudioSegment
        audio = AudioSegment.from_file(webm_path, format="webm")
        audio = audio.set_channels(1).set_frame_rate(16000).set_sample_width(2)
        with open(pcm_path, 'wb') as f:
            f.write(audio.raw_data)
        print(f"[音频转换] pydub转换成功")
        return True
    except ImportError:
        print("[音频转换] pydub未安装")
    except Exception as e:
        print(f"[音频转换] pydub失败: {e}")
    
    # 备用：使用ffmpeg转换
    try:
        # 使用wav作为中间格式再转pcm
        wav_path = pcm_path.replace('.pcm', '.wav')
        result = subprocess.run([
            'ffmpeg', '-i', webm_path,
            '-acodec', 'pcm_s16le',
            '-ac', '1',
            '-ar', '16000',
            '-f', 'wav',
            '-y', wav_path
        ], capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0 and os.path.exists(wav_path):
            print(f"[音频转换] ffmpeg wav转换成功")
            # 读取wav并转为纯PCM
            try:
                import wave
                with wave.open(wav_path, 'rb') as wav_file:
                    pcm_data = wav_file.readframes(wav_file.getnframes())
                with open(pcm_path, 'wb') as f:
                    f.write(pcm_data)
                os.remove(wav_path)  # 删除临时wav
                print(f"[音频转换] ffmpeg pcm转换成功")
                return True
            except Exception as e:
                print(f"[音频转换] PCM提取失败: {e}")
                # 返回wav路径作为备选
                if os.path.exists(wav_path):
                    return True
        else:
            print(f"[音频转换] ffmpeg失败: {result.stderr[:200]}")
    except FileNotFoundError:
        print("[音频转换] ffmpeg未找到")
    except Exception as e:
        print(f"[音频转换] ffmpeg异常: {e}")
    
    return False

def process_web_audio():
    """处理前端WebRTC录制的音频（已修复崩溃Bug）"""
    global is_recording, last_interaction_time, web_audio_buffer, web_audio_meta

    with interaction_lock:
        last_interaction_time = datetime.now()

    temp_webm = None
    temp_pcm = None
    temp_audio_path = None
    audio_to_recognize = None

    try:
        if len(web_audio_buffer) < 1000:
            socketio.emit('status', {'state': 'idle', 'msg': '录音太短，请重新按住说话'})
            return

        audio_bytes = bytes(web_audio_buffer)
        timestamp = int(time.time())
        temp_webm = os.path.join(tempfile.gettempdir(), f"web_record_{timestamp}.webm")
        temp_pcm = os.path.join(tempfile.gettempdir(), f"web_record_{timestamp}.pcm")

        with open(temp_webm, 'wb') as f:
            f.write(audio_bytes)

        print(f"[WebRTC] 音频文件已保存，大小: {len(audio_bytes)} bytes")

        # 转换为真正能用的 PCM 格式
        convert_success = convert_webm_to_pcm(temp_webm, temp_pcm)
        audio_to_recognize = temp_pcm

        if not convert_success:
            print("[WebRTC] 音频转换失败，尝试直接使用wav格式")
            try:
                import shutil
                wav_path = temp_pcm.replace('.pcm', '.wav')
                shutil.copy(temp_webm, wav_path)
                audio_to_recognize = wav_path
                convert_success = True
            except Exception as e:
                print(f"[WebRTC] wav复制失败: {e}")
                audio_to_recognize = None

        if not convert_success or audio_to_recognize is None:
            socketio.emit('status', {'state': 'idle', 'msg': '音频格式不支持，请检查系统配置'})
            return

        socketio.emit('status', {'state': 'thinking', 'msg': '正在识别...'})

        if not conversation_manager or not conversation_manager.stt:
            socketio.emit('status', {'state': 'idle', 'msg': '服务未就绪'})
            return

        # 🌟 【核心修复 1】：从真正解码后的 PCM/WAV 文件中提取波形，绝对不能直接用压缩包的 byte 流！
        audio_data = np.array([], dtype=np.float32)
        try:
            if audio_to_recognize.endswith('.pcm'):
                with open(audio_to_recognize, 'rb') as f:
                    pcm_bytes = f.read()
                # 将 16-bit PCM 解码为标准的 float32 波形
                audio_data = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            elif audio_to_recognize.endswith('.wav'):
                audio_data, _ = sf.read(audio_to_recognize)
                if audio_data.ndim > 1:  # 如果是双声道，强制转单声道
                    audio_data = audio_data[:, 0]
        except Exception as e:
            print(f"[AD音频提取] 提取失败: {e}")

        # 🌟 【核心修复 2】：关闭 auto_cleanup，否则文件被识别完删了，AD引擎就读不到了
        print(f"[WebRTC] 使用音频文件识别: {audio_to_recognize}")
        question = conversation_manager.stt.recognize(audio_to_recognize, auto_cleanup=False)

        if not question or not question.strip():
            socketio.emit('status', {'state': 'idle', 'msg': '没听清，请重新按住说话'})
            return

        socketio.emit('subtitle', {'role': 'user', 'text': question})
        append_chat_log('user', question)

        # 静默收集语音数据用于AD检测
        try:
            if len(audio_data) > 0:
                accumulate_ad_audio(audio_data, question)

                # 实时声学特征分析（至少1秒语音）
                if len(audio_data) > 16000:
                    temp_audio_path = os.path.join(tempfile.gettempdir(), f"acoustic_{int(time.time())}.wav")
                    sf.write(temp_audio_path, audio_data, 16000)

                    try:
                        extractor = AcousticFeatureExtractor(sample_rate=16000)
                        acoustic_radar = extractor.analyze_audio(temp_audio_path)
                        print(f"🎤 [实时声学分析] {acoustic_radar}")
                    except Exception as e:
                        print(f"⚠️ [声学分析] 失败: {e}")
        except Exception as e:
            print(f"[AD收集] 音频处理异常: {e}")

        if check_exit_and_archive(question):
            socketio.emit('status', {'state': 'idle', 'msg': '准备就绪'})
            return

        socketio.emit('status', {'state': 'speaking', 'msg': '正在回答...'})
        def subtitle_callback(sentence): socketio.emit('subtitle_chunk', {'text': sentence})
        answer = conversation_manager.get_answer(question, stream_callback=subtitle_callback)

        conversation_manager.add_to_history("user", question)
        conversation_manager.add_to_history("assistant", answer)
        append_chat_log('ai', answer)

        socketio.emit('status', {'state': 'idle', 'msg': '准备就绪'})
        background_memory_archive()

    except Exception as e:
        import traceback
        traceback.print_exc()
        socketio.emit('status', {'state': 'idle', 'msg': '系统出错了'})
    finally:
        # 🌟 【核心修复 3】：在所有 AI 流程彻底走完后，安全、统一地清理所有临时文件
        for f_path in [temp_webm, temp_pcm, temp_audio_path, audio_to_recognize]:
            if f_path and os.path.exists(f_path):
                try: os.remove(f_path)
                except: pass
        is_recording = False
        web_audio_buffer = []


def record_audio_from_mic(sample_rate=16000, max_duration=15):
    audio_buffer = []
    def callback(indata, frames, time_info, status):
        audio_buffer.append(indata.copy())
    try:
        with sd.InputStream(samplerate=sample_rate, channels=1, dtype='float32', callback=callback):
            # 🌟 核心防死锁：强制加上超时时间
            record_stop_event.wait(timeout=max_duration)
        return np.concatenate(audio_buffer, axis=0) if audio_buffer else None
    except Exception as e:
        print(f"❌ 录音设备错误: {e}")
        return None


def accumulate_ad_audio(audio_data, question_text):
    """静默收集语音数据，但不自动触发检测"""
    global ad_audio_buffer, ad_text_buffer
    with ad_buffer_lock:
        ad_audio_buffer.append(audio_data)
        ad_text_buffer.append(question_text)
        # 防爆保护：仅保留最近的 10 段语音（约1-2分钟），防止内存溢出
        if len(ad_audio_buffer) > 10:
            ad_audio_buffer.pop(0)
            ad_text_buffer.pop(0)

@app.route('/api/trigger_ad', methods=['POST'])
@require_auth
def api_trigger_ad():
    """后台手动触发 AD 认知检测"""
    global ad_audio_buffer, ad_text_buffer, conversation_manager
    
    if not hasattr(conversation_manager, 'ad_monitor') or not conversation_manager.ad_monitor:
        return jsonify({'status': 'error', 'message': 'AD引擎未加载'})

    with ad_buffer_lock:
        if not ad_audio_buffer:
            return jsonify({'status': 'error', 'message': '老人暂未说话，无语音数据可供分析'})
        
        merged_audio = np.concatenate(ad_audio_buffer, axis=0)
        merged_text = "，".join(ad_text_buffer)
        audio_duration = len(merged_audio) / 16000
        
        # 提取后立刻清空，准备收集下一批次
        ad_audio_buffer.clear()
        ad_text_buffer.clear()

    def async_analyze():
        import torch
        import gc
        sample_rate = 16000
        temp_wav = os.path.join(tempfile.gettempdir(), f"ad_manual_{int(time.time())}.wav")
        sf.write(temp_wav, merged_audio, sample_rate)
        
        print(f"\n🚀 [后台手动触发] 截获近期语音记录({audio_duration:.1f}秒)，开始深度病理分析...")
        
        # 声学特征分析
        acoustic_radar = None
        try:
            extractor = AcousticFeatureExtractor(sample_rate=sample_rate)
            acoustic_radar = extractor.analyze_audio(temp_wav)
            print(f"🎤 [声学分析] 雷达图数据: {acoustic_radar}")
        except Exception as e:
            print(f"⚠️ [声学分析] 失败: {e}")
        
        try:
            mmse, ad_prob, a_ratio, t_ratio = conversation_manager.ad_monitor.analyze_utterance(temp_wav, merged_text)
            if mmse is not None:
                # 注入声学特征数据到健康日志
                append_health_log(mmse, ad_prob, a_ratio, t_ratio, acoustic_radar)
                save_user_profile({"latest_mmse": mmse, "last_mmse_update": datetime.now().strftime('%Y-%m-%d %H:%M:%S')})
                socketio.emit('mmse_update', {
                    'mmse': mmse, 
                    'ad_prob': ad_prob, 
                    'a_ratio': a_ratio, 
                    't_ratio': t_ratio,
                    'acoustic_radar': acoustic_radar
                })
                print(f"✅ [手动诊断完成] MMSE={mmse}, 患病概率={ad_prob}%, 声学特征={acoustic_radar}")
            else:
                print(f"⚠️ [手动诊断] 未能生成有效结果")
        except Exception as e:
            print(f"❌ [AD引擎异常] 分析失败: {e}")
        finally:
            if os.path.exists(temp_wav): os.remove(temp_wav)
            try:
                if torch.cuda.is_available(): torch.cuda.empty_cache()
                gc.collect()
            except: pass

    threading.Thread(target=async_analyze, daemon=True).start()
    return jsonify({'status': 'success', 'message': 'AD检测已在后台启动！请稍后查看数据面板。'})


def process_manual_record():
    """手动录音处理流（防死锁与强 UI 释放）"""
    global is_recording, last_interaction_time
    
    # 线程安全更新最后交互时间
    with interaction_lock:
        last_interaction_time = datetime.now()
    
    try:
        audio_data = record_audio_from_mic()
        
        # 强制释放 UI：录音失败或太短
        if audio_data is None or len(audio_data) < 8000: 
            socketio.emit('status', {'state': 'idle', 'msg': '录音太短，请长按按钮说话'})
            return

        temp_wav = os.path.join(tempfile.gettempdir(), f"ptt_{int(time.time())}.wav")
        sf.write(temp_wav, audio_data, 16000)

        socketio.emit('status', {'state': 'thinking', 'msg': '正在识别...'})
        
        if not conversation_manager or not conversation_manager.stt:
            socketio.emit('status', {'state': 'idle', 'msg': '服务未就绪'})
            return
            
        question = conversation_manager.stt.recognize(temp_wav, auto_cleanup=True)

        if not question or not question.strip():
            socketio.emit('status', {'state': 'idle', 'msg': '没听清，请重新按住说话'})
            return

        socketio.emit('subtitle', {'role': 'user', 'text': question})
        append_chat_log('user', question)

        # 静默收集语音数据用于后台手动AD检测
        accumulate_ad_audio(audio_data, question)

        if check_exit_and_archive(question): 
            socketio.emit('status', {'state': 'idle', 'msg': '准备就绪'})
            return

        socketio.emit('status', {'state': 'speaking', 'msg': '正在回答...'})
        def subtitle_callback(sentence): socketio.emit('subtitle_chunk', {'text': sentence})
        answer = conversation_manager.get_answer(question, stream_callback=subtitle_callback)

        conversation_manager.add_to_history("user", question)
        conversation_manager.add_to_history("assistant", answer)
        append_chat_log('ai', answer)
        
        socketio.emit('status', {'state': 'idle', 'msg': '准备就绪'})
        
        # 非阻塞触发记忆归档检查
        background_memory_archive()

    except Exception as e:
        import traceback
        traceback.print_exc()
        socketio.emit('status', {'state': 'idle', 'msg': '系统出错了'})
    finally:
        is_recording = False
        record_stop_event.clear()


def main():
    if not init_services():
        sys.exit(1)
    
    # 启动定时提醒调度器
    start_scheduler()
    
    print("")
    print("=" * 50)
    print("  健康陪伴系统 启动成功！")
    print("=" * 50)
    print("")
    print("  👴 老人端:   http://localhost:5000/")
    print("  ⚙️  管理后台: http://localhost:5000/dashboard")
    print("     (账号: admin  密码: 123456)")
    print("")
    print("  🔔 定时提醒: 已启用 (每30分钟)")
    print("")
    print("  按 Ctrl+C 停止服务")
    print("=" * 50)
    print("")
    
    try:
        socketio.run(
            app,
            host='0.0.0.0',
            port=5000,
            debug=False,
            allow_unsafe_werkzeug=True
        )
    finally:
        stop_scheduler()


if __name__ == '__main__':
    main()