"""
声学特征提取器 - 用于AD认知障碍检测 (纯 Numpy 安全版 - 精度终极校准)
评分说明（0-100，分数越高代表衰退/异常越严重）：
- speaking_rate: 语速迟缓度 (低于 2.0音节/秒 报警)
- pause_duration: 异常停顿率 (停顿占比高于 35% 报警)
- pitch_variability: 语调僵硬度 (音调起伏低于 12% 报警)
- jitter: 基频微扰 (高于 5% 报警)
- shimmer: 振幅微扰 (高于 15% 报警)
"""

import numpy as np
import warnings
import os

try:
    import soundfile as sf
except ImportError:
    raise ImportError("必须安装依赖: pip install numpy soundfile")

warnings.filterwarnings('ignore')

class AcousticFeatureExtractor:
    
    def __init__(self, sample_rate=16000):
        self.sr = sample_rate
    
    def analyze_audio(self, file_path: str) -> dict:
        try:
            if not os.path.exists(file_path):
                return self._get_default_radar()
            
            y, sr = sf.read(file_path)
            if y.ndim > 1: y = y[:, 0]
            y = np.nan_to_num(y, copy=False)
            
            if len(y) < sr * 0.5 or np.max(np.abs(y)) < 1e-4:
                return self._get_default_radar()
                
            # ========== 1. 动态端点检测 (去除首尾静音) ==========
            frame_length = 512
            energy = np.array([np.sum(y[i:i+frame_length]**2) for i in range(0, len(y), frame_length)])
            threshold = np.max(energy) * 0.05  # 使用最大能量的5%作为语音判定阈值
            
            active_indices = np.where(energy > threshold)[0]
            if len(active_indices) < 5:
                return self._get_default_radar()
                
            # 截取真正的说话区间，剔除按住按钮没说话前的时间
            start_frame = active_indices[0]
            end_frame = active_indices[-1]
            active_energy = energy[start_frame:end_frame+1]
            
            total_active_frames = len(active_energy)
            speech_frames = np.sum(active_energy > threshold)
            
            # ========== 2. 停顿异常度 ==========
            # 停顿率：在说话开始到结束之间的静音占比
            pause_ratio = 1.0 - (speech_frames / total_active_frames if total_active_frames > 0 else 0)
            # 老年人正常句间停顿可达 35%。超过 35% 才算病理迟缓
            pause_score = min(100.0, max(0.0, (pause_ratio - 0.35) * 200.0))
            
            # ========== 3. 语速迟缓度 ==========
            window = np.ones(5) / 5.0
            smoothed = np.convolve(active_energy, window, mode='same')
            peaks = 0
            for i in range(1, len(smoothed)-1):
                if smoothed[i] > threshold and smoothed[i] > smoothed[i-1] and smoothed[i] > smoothed[i+1]:
                    peaks += 1
            
            active_duration = total_active_frames * frame_length / sr
            speaking_rate = peaks / active_duration if active_duration > 0 else 0
            # 正常语速 > 2.0 音节/秒。低于 2.0 开始扣分
            rate_score = min(100.0, max(0.0, (2.0 - speaking_rate) * 50.0))
            
            # ========== 4. 基频 (F0) 提取 ==========
            f0 = []
            rms_list = []
            step = 1024
            
            # 仅在有效语音段提取基频
            for i in range(start_frame * frame_length, end_frame * frame_length, step):
                frame = y[i:i+step]
                if len(frame) == step and np.sum(frame**2) > threshold:
                    rms_list.append(np.sqrt(np.mean(frame**2)))
                    corr = np.correlate(frame, frame, mode='full')
                    corr = corr[len(corr)//2:]
                    min_lag = sr // 500
                    max_lag = sr // 50
                    if max_lag < len(corr):
                        segment = corr[min_lag:max_lag]
                        if len(segment) > 0:
                            peak_idx = np.argmax(segment)
                            peak_lag = peak_idx + min_lag
                            if corr[peak_lag] > corr[0] * 0.3:
                                f0.append(sr / peak_lag)
            
            # ========== 5. 语调僵硬度 (音调扁平) ==========
            if len(f0) > 5:
                f0_arr = np.array(f0)
                pitch_cv = np.std(f0_arr) / (np.mean(f0_arr) + 1e-6)
                # 正常人CV > 0.12。低于 0.12 说明声音极度平铺直叙
                pitch_score = min(100.0, max(0.0, (0.12 - pitch_cv) * 800.0))
                
                # ========== 6. 频率微扰 (Jitter) ==========
                f0_diff = np.abs(np.diff(f0_arr))
                jitter = np.mean(f0_diff) / (np.mean(f0_arr) + 1e-6)
                # 消除 Numpy 算法自带的 5% 量化误差底噪
                jitter_score = min(100.0, max(0.0, (jitter - 0.05) * 1000.0))
            else:
                pitch_score = 0.0
                jitter_score = 0.0
                
            # ========== 7. 振幅微扰 (Shimmer) ==========
            if len(rms_list) > 5:
                rms_arr = np.array(rms_list)
                rms_diff = np.abs(np.diff(rms_arr))
                shimmer = np.mean(rms_diff) / (np.mean(rms_arr) + 1e-6)
                # 消除正常人呼吸和算法的 15% 振幅底噪
                shimmer_score = min(100.0, max(0.0, (shimmer - 0.15) * 400.0))
            else:
                shimmer_score = 0.0
                
            result = {
                "speaking_rate": round(float(rate_score), 1),
                "pause_duration": round(float(pause_score), 1),
                "pitch_variability": round(float(pitch_score), 1),
                "jitter": round(float(jitter_score), 1),
                "shimmer": round(float(shimmer_score), 1)
            }
            print(f"🎤 [声学引擎] 自研算法分析完毕, 结果: {result}")
            return result
            
        except Exception as e:
            print(f"[声学分析] 错误: {e}")
            return self._get_default_radar()
    
    def _get_default_radar(self) -> dict:
        return {"speaking_rate": 0.0, "pause_duration": 0.0, "pitch_variability": 0.0, "jitter": 0.0, "shimmer": 0.0}
    
    def analyze_from_bytes(self, audio_bytes: bytes) -> dict:
        import tempfile
        try:
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                tmp_path = tmp.name
                sf.write(tmp_path, np.frombuffer(audio_bytes, dtype=np.float32), self.sr)
            result = self.analyze_audio(tmp_path)
        finally:
            try: os.unlink(tmp_path)
            except: pass
        return result