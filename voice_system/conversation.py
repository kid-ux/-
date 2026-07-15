#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语音对话管理器

功能：实现基于RAG检索的人机语音交互

特性：  
  • 自动语音活动检测（VAD）
  • 智能RAG/LLM自动切换
  • 自然流畅的回答（适配老年人）
  • 任务3：流式分句播报，实现秒级响应
"""

import sys
import time
import queue
import re
import threading
from pathlib import Path

# 修复路径导入问题，确保跨平台兼容
parent_dir = str(Path(__file__).resolve().parent.parent)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from .audio_recorder import AudioRecorder
    from .speech_to_text import SpeechToText
    from .minimax import TextToSpeech
except ImportError:
    # 兼容直接运行的情况
    from voice_system.audio_recorder import AudioRecorder
    from voice_system.speech_to_text import SpeechToText
    from voice_system.minimax import TextToSpeech

from RAG.rag_service import RagService
# 🌟 核心集成：导入认知监测桥梁
from cognitive_bridge import CognitiveMonitor 


class ConversationManager:
    """语音对话管理器（适配老年人使用）"""


    def __init__(
        self,
        record_duration: float = 15,
        stt_model: str = "small",
        tts_voice: str = "male-qn-qingse",
        tts_speed: int = 1,
        energy_threshold: float = 0.025,
        silence_timeout: float = 1.5
    ):
        # 语音相关配置
        self.record_duration = record_duration
        self.energy_threshold = energy_threshold
        self.silence_timeout = silence_timeout
        self.is_running = False

        # 初始化语音模块
        print("🔊 加载语音识别模型...")
        self.stt = SpeechToText(model_size=stt_model)

        print("🗣️  初始化语音合成引擎...")
        self.tts = TextToSpeech(voice=tts_voice, speed=tts_speed)

        # 🌟 核心集成：初始化 AD 静默监测引擎 (权重文件需放在项目根目录)
        print("🧠 启动 AD 静默监测引擎...")
        self.ad_monitor = CognitiveMonitor(model_path="calibrated_best_model.pth")

        # 录音器实例
        self.recorder = AudioRecorder()
        # RAG服务实例（延迟初始化）
        self.rag_service = None
        # 对话历史（最多保留10轮，适配老年人短期记忆）
        self.history = []
        
        # 任务3：生产者-消费者模式：语音播放队列
        self.speak_queue = queue.Queue()
        self.speak_event = threading.Event()  # 使用 Event 替代布尔值
        self.speak_thread = None
        self._start_speak_thread()
        
        # 任务1：新增取消生成事件（用于阻断大模型流式生成）
        self.cancel_generation = threading.Event()

    def init_services(self) -> bool:
        """初始化RAG/LLM服务，增加详细的错误提示"""
        try:
            # 直接初始化云端RAG服务（不再检查本地Ollama）
            self.rag_service = RagService()
            print("✅ RAG服务初始化成功")

            # 检查知识库状态
            try:
                count = self.rag_service.vector_service.vector_store._collection.count()
                print(f"📚 知识库文档数量: {count}")
                if count == 0:
                    print("⚠️  知识库为空，回答将仅依赖通用LLM，请先上传文档!")
            except Exception as e:
                print(f"⚠️  无法获取知识库状态: {str(e)}")

            return True
        except Exception as e:
            print(f"❌ 服务初始化失败: {str(e)}")
            return False


    def optimize_user_query(self, raw_query: str) -> str:
        """
        优化用户查询 - 将老年人口语化提问转换为精准的医学/照护关键词
        
        处理流程：
        1. 去除语气词和填充词
        2. 去除重复词句
        3. 转化为适合向量检索的精准表述
        """
        import re
        
        if not raw_query or not raw_query.strip():
            return raw_query
        
        # 去除常见的口语填充词和语气词
        fillers = [r'(那个|这个|就是|呃|嗯|啊|呀|嘛|呢|吧)', 
                   r'(我想问一下|我想问问|我想知道)',
                   r'\s+']
        
        optimized = raw_query
        for pattern in fillers:
            optimized = re.sub(pattern, '', optimized)
        
        # 处理重复词
        optimized = re.sub(r'(\w+)\s+\1', r'\1', optimized)
        
        # 去除首尾空白
        optimized = optimized.strip()
        
        if len(optimized) <= 30:
            return optimized
        
        print(f"[Query优化] 原始: {raw_query} -> 优化后: {optimized}")
        return optimized


    def add_to_history(self, role: str, content: str):
        """添加到对话历史，限制长度避免上下文溢出"""
        self.history.append({"role": role, "content": content})
        # 滑动窗口：保留最近10轮对话（20条消息），防止Token溢出
        if len(self.history) > 20:
            self.history = self.history[-20:]


    def get_answer(self, question: str, stream_callback=None) -> str:
        """
        获取回答 - 智能切换RAG/LLM（任务1+3：流式分句播报+阻断生成）
        
        实现逻辑：
        1. 使用流式输出，边生成边播报
        2. 按标点符号分句，遇到完整句子立即推入队列播放
        3. 实现"秒级响应"：不等完整回答，边生成边播
        4. 任务1：支持用户按键打断，阻断大模型后台生成
        
        Args:
            question: 用户问题
            stream_callback: 可选的流式回调函数，用于实时推送文本片段
        """
        # 任务1：清除取消标志，允许本次生成
        self.cancel_generation.clear()
        
        if not self.rag_service:
            return "抱歉呀，我的服务还没准备好，您稍等一下再问好不好？"

        # 优化用户查询（先进行query优化，提高检索命中率）
        optimized_question = self.optimize_user_query(question)

        # 检查知识库和记忆库是否有相关内容
        try:
            # 1. 检索通用医学/照护知识库
            knowledge_retriever = self.rag_service.vector_service.get_knowledge_retriever()
            k_docs = knowledge_retriever.invoke(optimized_question)
            
            # 2. 检索用户的个人记忆库
            m_docs = []
            try:
                memory_retriever = self.rag_service.vector_service.get_memory_retriever()
                m_docs = memory_retriever.invoke(optimized_question)
            except Exception as e:
                print(f"[检索] 记忆库暂无数据或尚未初始化: {e}")
                
            # 3. 双轨融合：将知识与记忆合并
            docs = m_docs + k_docs

            # 用于累积流式输出的文本
            full_answer = ""
            buffer = ""  # 当前句子缓冲区
            
            # 标点符号列表（用于分句）
            # 句末标点：。！？；  句内逗号：，
            sentence_end_punct = set('。！？')  # 句末标点，遇到就播
            inside_punct = set('，；')  # 句内分隔符，也可触发播报（可选）
            
            if docs:
                # 任务1+3：使用流式接口，边生成边播报
                print(f"[RAG] 找到 {len(docs)} 个相关文档，使用流式输出")
                for chunk in self.rag_service.ask_with_context_stream(
                    question=question,
                    docs=docs,
                    chat_history=self.history[-4:]
                ):
                    # 任务1：检测用户打断，立刻终止大模型后台生成
                    if self.cancel_generation.is_set():
                        print("⚠️ 检测到用户按键打断，立刻终止大模型后台生成")
                        break
                    
                    if chunk:
                        full_answer += chunk
                        buffer += chunk
                        
                        # 检查是否遇到句末或句内标点符号
                        while buffer:
                            # 查找最后一个标点符号的位置
                            last_punct_idx = -1
                            punct_type = None
                            for i, char in enumerate(buffer):
                                if char in sentence_end_punct:
                                    last_punct_idx = i
                                    punct_type = 'end'
                                    break
                                elif char in inside_punct and last_punct_idx == -1:
                                    last_punct_idx = i
                                    punct_type = 'inside'
                            
                            if last_punct_idx >= 0:
                                # 找到完整句子，推入队列播放
                                sentence = buffer[:last_punct_idx + 1]
                                buffer = buffer[last_punct_idx + 1:]
                                
                                if sentence.strip():
                                    self._push_to_queue(sentence)
                                    # 任务2：如果传入了回调函数，实时推送文本片段
                                    if stream_callback:
                                        stream_callback(sentence)
                                    print(f"[流式播报] {sentence}")
                            else:
                                # 没有完整句子，继续累积
                                break
                
                # 处理剩余的缓冲区内容
                if buffer.strip():
                    self._push_to_queue(buffer)
                    if stream_callback:
                        stream_callback(buffer)
                    print(f"[流式播报] {buffer}")
                    
                final_answer = full_answer if full_answer else "抱歉呀，我没找到和您问题相关的信息呢"
            else:
                # 没有找到相关内容，使用适配老年人的LLM直接回答（带历史）
                print("[LLM] 知识库无相关内容，使用老年友好型流式问答")
                for chunk in self.rag_service.ask_stream(question, chat_history=self.history[-4:]):
                    # 任务1：检测用户打断，立刻终止大模型后台生成
                    if self.cancel_generation.is_set():
                        print("⚠️ 检测到用户按键打断，立刻终止大模型后台生成")
                        break
                    
                    if chunk:
                        full_answer += chunk
                        buffer += chunk
                        
                        # 按标点分句
                        while buffer:
                            last_punct_idx = -1
                            for i, char in enumerate(buffer):
                                if char in sentence_end_punct:
                                    last_punct_idx = i
                                    break
                                elif char in inside_punct and last_punct_idx == -1:
                                    last_punct_idx = i
                            
                            if last_punct_idx >= 0:
                                sentence = buffer[:last_punct_idx + 1]
                                buffer = buffer[last_punct_idx + 1:]
                                
                                if sentence.strip():
                                    self._push_to_queue(sentence)
                                    # 任务2：如果传入了回调函数，实时推送文本片段
                                    if stream_callback:
                                        stream_callback(sentence)
                                    print(f"[流式播报] {sentence}")
                            else:
                                break
                
                # 处理剩余的缓冲区
                if buffer.strip():
                    self._push_to_queue(buffer)
                    if stream_callback:
                        stream_callback(buffer)
                    print(f"[流式播报] {buffer}")
                    
                final_answer = full_answer

            # 确保回答不为空且符合老年友好风格
            if not final_answer or final_answer.strip() == "":
                final_answer = "抱歉呀，我没太理解您的问题，您可以再说一遍吗？"

            return final_answer

        except Exception as e:
            error_msg = str(e)
            # 打印详细错误信息，便于排查
            print(f"❌ 回答生成错误: {error_msg}")
            
            # 如果是API错误，打印更详细信息
            if "20015" in error_msg:
                print("⚠️  MiniMax API参数错误，可能的原因：")
                print("   - 模型名称不正确")
                print("   - API密钥问题")
                print("   - 请求格式问题")
            
            return "抱歉呀，我现在有点小问题，您稍等一会儿再问好不好？"


    def ask_llm(self, question: str) -> str:
        """直接问LLM - 适配老年人提问的回复风格（带历史对话）"""
        try:
            # 针对老年人的专属系统Prompt
            system_prompt = """你是一位有耐心、说话亲切的老年服务助手，专门解答老年人的问题，回复必须满足：
1. 语言：用日常口语，避免专业词、网络词，句子短、容易懂；
2. 语气：像和长辈聊天一样温和，比如开头可以说"您好呀""您别着急"；
3. 解释：遇到医疗、科技类内容，用生活化例子说，别讲复杂原理；
4. 长度：最多说3-5句话，先讲核心答案，别长篇大论；
5. 关怀：结尾可以加一句"有不清楚的您再问""慢慢来不着急"；
6. 主题适配：优先解答健康、生活常识、智能设备使用、阿尔茨海默病照护相关问题。"""

            # 任务1：使用rag_service的新接口，支持历史对话
            # 直接调用ask_with_history，传入历史对话
            response = self.rag_service.ask_with_history(
                question=question,
                chat_history=self.history[-4:]  # 传入最近4条历史对话
            )
            
            # 确保回复不为空
            if not response or response.strip() == "":
                return "抱歉呀，我没太听明白您的问题，您可以再说一遍吗？"
            
            return response
        
        except Exception as e:
            print(f"❌ LLM调用错误: {str(e)}")
            return "抱歉呀，我现在有点小问题暂时没法回答您的问题，您稍等一会儿再问好不好？"


    def voice_input(self) -> str:
        """获取语音输入，增加降噪和容错"""
        
        # ====== 优雅的事件等待：防止麦克风录到喇叭声音 ======
        # 等待 AI 说完话（队列空且 Event 未设置）
        while not self.speak_queue.empty() or self.speak_event.is_set():
            time.sleep(0.1)
        # 防止微小时间差，加一个轻量级间隙
        time.sleep(0.1)
        # ==================================================================
        
        try:
            audio_file = self.recorder.record_vad(
                duration=self.record_duration,
                silence_timeout=self.silence_timeout,
                energy_threshold=self.energy_threshold
            )
            if not audio_file:
                return None
            # 语音识别，增加异常捕获
            text = self.stt.recognize(audio_file, auto_cleanup=True)
            return text.strip() if text else None
        except Exception as e:
            print(f"❌ 语音识别错误: {str(e)}")
            return None


    def speak(self, text: str):
        """语音播报，适配老年人听力（语速稍慢）"""
        if text and text.strip():
            # 任务1：恢复本地音频播放
            print(f"🗣️  语音播报: {text}")
            # 设置play=True，恢复本地播放
            audio_path = self.tts.speak(text, play=True, cleanup=True)
            if audio_path:
                print(f"✓ 音频已生成: {audio_path}")
            return audio_path

    def _start_speak_thread(self):
        """任务3：启动后台语音播放线程"""
        def speak_worker():
            """后台工作线程：从队列中获取文本并播放"""
            while True:
                try:
                    # 阻塞等待队列中的文本
                    text = self.speak_queue.get(timeout=1)
                    
                    # 收到退出信号
                    if text == "__STOP__":
                        break
                    
                    # 播放文本（使用 Event 标记播放状态，防止麦克风录入AI声音）
                    if text and text.strip():
                        self.speak_event.set()  # 标记正在说话
                        try:
                            self.tts.speak(text, play=True, cleanup=True)
                        finally:
                            self.speak_event.clear()  # 标记说话结束
                            
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"⚠️ 播放异常: {e}")
                    self.speak_event.clear()  # 确保异常时也清除状态
                    continue
        
        self.speak_thread = threading.Thread(target=speak_worker, daemon=True)
        self.speak_thread.start()
        print("✓ 语音播放线程已启动")

    def _push_to_queue(self, text: str):
        """任务2：将文本推入播放队列（已净化Markdown符号）"""
        if text and text.strip():
            # 任务2：清洗 Markdown 加粗、斜体等符号
            clean_text = re.sub(r'[*#_`~]', '', text)
            # 去除类似 "1. " "2) " "- " 的列表前缀
            clean_text = re.sub(r'^\s*(\d+[\.\)]|-)\s*', '', clean_text).strip()
            if clean_text:
                self.speak_queue.put(clean_text)

    def interrupt_speaking(self):
        """
        任务1+3：物理级音频打断 + 阻断大模型生成
        - 清空 speak_queue
        - 停止当前播放的音频
        - 清除 speak_event 状态
        - 阻断大模型流式生成
        """
        # 1. 清空播放队列
        with self.speak_queue.mutex:
            self.speak_queue.queue.clear()
        
        # 2. 尝试停止当前播放的音频
        try:
            if hasattr(self.tts, 'stop'):
                self.tts.stop()
            # 如果TTS没有stop方法，尝试通过其他方式停止
            # 杀死当前播放进程/线程
            import threading
            if self.speak_thread and self.speak_thread.is_alive():
                # 不杀死线程，而是让它下次检查队列为空
                pass
        except Exception as e:
            print(f"⚠️ 停止音频时出错: {e}")
        
        # 3. 清除 speak_event 状态，允许录音
        self.speak_event.clear()
        
        # 任务1：设置取消生成标志，阻断大模型流式输出
        self.cancel_generation.set()
        print("✓ 音频已打断，录音已解锁，大模型生成已阻断")

    def stop_speak_thread(self):
        """任务3：停止播放线程"""
        self.speak_queue.put("__STOP__")
        if self.speak_thread:
            self.speak_thread.join(timeout=2)


    def run(self):
        """运行对话主循环（优化交互体验）"""
        if not self.init_services():
            print("❌ 服务初始化失败，无法启动语音助手")
            return


        self.is_running = True

        print("\n" + "=" * 50)
        print("  老年友好型智能语音助手")
        print("=" * 50)
        print("💡 提示：请直接说话，退出请说「再见」或「退出」")
        print("💡 支持问：健康常识、生活问题、阿尔茨海默病照护等\n")


        while self.is_running:
            try:
                # 等待AI说完再录音（使用 Event 优雅等待）
                while not self.speak_queue.empty() or self.speak_event.is_set():
                    time.sleep(0.1)
                
                print("  [正在听您说话...]  ", end="\r")
                sys.stdout.flush()


                question = self.voice_input()

                if question:
                    # 清空监听提示
                    print(" " * 40 + "\r", end="")

                    # 退出指令（适配老年人的口语表达）
                    exit_words = ['再见', '退出', 'quit', 'exit', 'bye', '拜拜', '不聊了']
                    if any(word in question.lower() for word in exit_words):
                        farewell = "再见啦！您有任何问题随时都可以再来问我～"
                        print(f"\n{farewell}")
                        self.speak(farewell)
                        
                        # 任务3：后台静默触发记忆归档（非守护线程，等待完成）
                        if self.history and self.rag_service:
                            def archive_memory():
                                print("[记忆归档] 开始提炼对话记忆...")
                                self.rag_service.extract_and_store_memory(self.history)
                                print("[记忆归档] 记忆归档完成")
                            
                            archive_thread = threading.Thread(target=archive_memory, daemon=False)
                            archive_thread.start()
                            # 等待记忆归档完成后再退出
                            archive_thread.join()
                            print("[主循环] 记忆归档已完成，正常退出")
                        
                        break

                    print(f"\n👤 您说：{question}")

                    # 获取回答并播报（任务3：流式分句播报已在get_answer中通过队列完成）
                    answer = self.get_answer(question)
                    print(f"🤖 回答：{answer}\n")

                    # 不需要再调用self.speak(answer)，流式播报已在get_answer中完成
                    # self.speak(answer)  # 注释掉：避免重复播报
                    
                    # 记录对话历史（确保历史记录完整）
                    self.add_to_history("user", question)
                    self.add_to_history("assistant", answer)

                time.sleep(0.1)


            except KeyboardInterrupt:
                farewell = "再见啦！您有任何问题随时都可以再来问我～"
                print(f"\n{farewell}")
                self.speak(farewell)
                
                # 任务3：后台静默触发记忆归档
                if self.history and self.rag_service:
                    def archive_memory():
                        print("[记忆归档] 开始提炼对话记忆...")
                        self.rag_service.extract_and_store_memory(self.history)
                        print("[记忆归档] 记忆归档完成")
                    
                    archive_thread = threading.Thread(target=archive_memory, daemon=True)
                    archive_thread.start()
                
                break
            except Exception as e:
                print(f"\n❌ 运行错误: {str(e)}")
                self.speak("抱歉呀，我出了点小差错，您再试一次好不好？")
                time.sleep(1)


        self.is_running = False

def main():
    """主函数"""
    print("\n🚀 启动系统...\n")
    manager = ConversationManager()
    manager.run()

if __name__ == "__main__":
    main()