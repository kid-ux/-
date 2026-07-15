# 覆盖 整合性项目/cognitive_bridge.py
import os

# 🌟 必须在导入 transformers 之前强制开启完全离线模式
# 这将阻止库进行任何网络嗅探或元数据校验
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import torch
import librosa
import numpy as np
import gc
from transformers import Wav2Vec2FeatureExtractor, XLMRobertaTokenizer
from model import AdvancedADModel 

class CognitiveMonitor:
    def __init__(self, model_path="calibrated_best_model.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🚀 [AD Engine] 初始化检测引擎 ({self.device})...")
        
        self.model = AdvancedADModel().to(self.device)
        try:
            # 优先检查当前目录下是否存在权重文件
            if os.path.exists(model_path):
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                self.model.eval()
                print(f"✅ [AD Engine] 黄金权重载入成功: {model_path}")
            else:
                print(f"⚠️ [AD Engine] 未找到权重文件 {model_path}，请检查文件位置。")
        except Exception as e:
            print(f"❌ [AD Engine] 权重载入失败: {e}")

        # 🌟 使用 try-except 包裹加载过程，并确保 local_files_only 严格执行
        try:
            # 加载特征提取器
            self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(
                "facebook/wav2vec2-large-xlsr-53", 
                local_files_only=True
            )
            # 加载分词器
            self.tokenizer = XLMRobertaTokenizer.from_pretrained(
                "xlm-roberta-base", 
                local_files_only=True
            )
            print("✅ [AD Engine] 本地模型组件加载完毕（强制离线模式）")
        except Exception as e:
            print(f"❌ [AD Engine] 本地模型加载失败。请确保模型已下载到缓存中: {e}")

        # 🌟 校准常数（针对中文场景）
        self.AD_BIAS = 4.0
        self.MMSE_BASE_PENALTY = -4.0
        self.MMSE_SCALE_PENALTY = -6.0

    def analyze_utterance(self, audio_path, text):
        """核心分析：执行强耦合双重校准算法"""
        
        if not audio_path or not os.path.exists(audio_path) or not text:
            return None, None, None, None
            
        try:
            # 载入音频并限制时长
            speech, _ = librosa.load(audio_path, sr=16000, duration=15.0)
            
            # 特征提取
            a_pt = self.extractor(speech, sampling_rate=16000, return_tensors="pt").input_values.to(self.device)
            t_pt = self.tokenizer(str(text), return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.device)
            
            with torch.no_grad():
                out = self.model(a_pt, t_pt['input_ids'], t_pt['attention_mask'])
            
            # --- 🌟 物理校准核心 ---
            logits = out["ad_logits"][0]
            calibrated_logits = logits.clone()
            calibrated_logits[1] += self.AD_BIAS # 补强中文病理信号
            ad_prob = torch.softmax(calibrated_logits, dim=-1)[1].item()
            
            raw_mmse = out["mmse_pred"].item()
            
            # 强耦合补偿：AD 样本产生阶跃式跌落
            if ad_prob > 0.5:
                penalty = self.MMSE_BASE_PENALTY + (self.MMSE_SCALE_PENALTY * (ad_prob ** 2))
                calibrated_mmse = raw_mmse + penalty
            else:
                calibrated_mmse = raw_mmse - (1.0 * ad_prob)

            calibrated_mmse = max(min(calibrated_mmse, 30.0), 0.0)
            
            # 提取比率数据
            a_ratio = out['a_ratio'].item() if 'a_ratio' in out else 0.5
            t_ratio = out['t_ratio'].item() if 't_ratio' in out else 0.5
            
            # 提前保存结果，释放显存
            final_mmse = round(calibrated_mmse, 2)
            final_prob = round(ad_prob * 100, 2)
            
            return final_mmse, final_prob, a_ratio, t_ratio
            
        except Exception as e:
            print(f"⚠️ [AD Engine] 分析异常: {e}")
            return None, None, None, None
        finally:
            # 彻底清理资源防止 OOM
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()