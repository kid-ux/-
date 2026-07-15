# RAG检索服务 (硅基流动 BGE 向量 + Minimax 对话)
import json
import logging
import os
import threading
import sys
from datetime import datetime
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate

try:
    from langchain_community.tools import DuckDuckGoSearchRun
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "langchain-community"])
    from langchain_community.tools import DuckDuckGoSearchRun

profile_lock = threading.Lock()

try:
    from .config import load_config
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from config import load_config


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class VectorStoreService:
    def __init__(self, embedding, system_config=None):
        self.config = load_config()
        self.embedding = embedding
        self.system_config = system_config or {}
        
        self.knowledge_store = Chroma(
            collection_name=self.config.get('collection_name'),
            embedding_function=self.embedding,
            persist_directory=self.config.get('persist_directory')
        )
        
        memory_persist_dir = self.config.get('persist_directory') + "_memory"
        self.memory_store = Chroma(
            collection_name="personal_memory",
            embedding_function=self.embedding,
            persist_directory=memory_persist_dir
        )
        
        self.vector_store = self.knowledge_store

    def update_system_config(self, system_config):
        self.system_config = system_config

    def get_retriever(self):
        return self.knowledge_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": self.config.get('similarity_top_k', 5),
                "score_threshold": 0.3
            }
        )

    def get_knowledge_retriever(self):
        return self.knowledge_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": self.config.get('similarity_top_k', 5),
                "score_threshold": 0.3
            }
        )

    def get_memory_retriever(self):
        memory_threshold = self.system_config.get('memory_sensitivity', 0.3)
        return self.memory_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": self.config.get('similarity_top_k', 3),
                "score_threshold": memory_threshold
            }
        )


class RagService:
    def __init__(
        self,
        timeout: int = 30,
        max_retries: int = 3,
        chat_model: str = None,
        embedding_model: str = None,
        chat_temperature: float = None,
        enable_logging: bool = True
    ):
        self.config = load_config()
        self.enable_logging = enable_logging
        
        minimax_api_key = self.config.get('minimax_api_key', '')
        siliconflow_api_key = self.config.get('siliconflow_api_key', '')
        
        self._system_config = self._load_system_config()
        
        effective_temperature = chat_temperature if chat_temperature is not None else self._system_config.get('llm_temperature', 0.7)
        
        self.vector_service = VectorStoreService(
            embedding=OpenAIEmbeddings(
                api_key=siliconflow_api_key,
                base_url="https://api.siliconflow.cn/v1",
                model=embedding_model or self.config.get('embedding_model', 'BAAI/bge-m3'),
                chunk_size=50,
                timeout=15
            ),
            system_config=self._system_config
        )

        self.chat_model = ChatOpenAI(
            api_key=minimax_api_key,
            base_url="https://api.minimax.chat/v1",
            model=chat_model or self.config.get('chat_model', 'abab6.5s-chat'),
            temperature=effective_temperature,
            timeout=timeout,
            max_retries=max_retries
        )
        
        self.search_tool = DuckDuckGoSearchRun()
        self.medical_kg_rules = self._load_medical_kg_rules()
        
        if self.enable_logging:
            logger.info(f"RagService initialized - Model: {self.config.get('chat_model')}, Temperature: {effective_temperature}")

    def _load_medical_kg_rules(self):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        kg_path = os.path.join(project_root, 'medical_kg_rules.json')
        
        try:
            if os.path.exists(kg_path):
                with open(kg_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return data.get('rules', [])
        except Exception as e:
            logger.warning(f"Failed to load medical KG rules: {e}")
        return []

    def check_medical_kg(self, question: str):
        if not self.medical_kg_rules:
            return None
        
        question_lower = question.lower()
        for rule in self.medical_kg_rules:
            condition = rule.get('condition', '')
            triggers = rule.get('triggers', [])
            
            profile = self._get_user_profile()
            medical_history = profile.get('medical_history', '').lower()
            
            if condition.lower() not in medical_history:
                continue
            
            for trigger in triggers:
                if trigger.lower() in question_lower:
                    return {
                        'condition': condition,
                        'trigger': trigger,
                        'action': rule.get('action', ''),
                        'system_warning': rule.get('system_warning', '')
                    }
        
        return None

    def _load_system_config(self):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(project_root, 'system_config.json')
        
        default_config = {
            'ad_analyze_turns': 3,
            'proactive_interval_minutes': 30,
            'llm_temperature': 0.7,
            'memory_sensitivity': 0.3,
            'ai_persona': 'family',
            'custom_therapy': '',
            'cognitive_status': 'normal'
        }
        
        try:
            if os.path.exists(config_path):
                with open(config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    merged = default_config.copy()
                    merged.update(config)
                    return merged
        except Exception as e:
            logger.warning(f"Failed to load system config, using defaults: {e}")
        
        return default_config

    def get_system_config(self):
        return self._system_config.copy()

    def reload_system_config(self):
        self._system_config = self._load_system_config()
        
        new_temp = self._system_config.get('llm_temperature', 0.7)
        self.chat_model.temperature = new_temp
        
        if self.vector_service:
            self.vector_service.update_system_config(self._system_config)
        
        self.medical_kg_rules = self._load_medical_kg_rules()
        
        logger.info(f"System config hot-reloaded - Temperature: {new_temp}, Memory Sensitivity: {self._system_config.get('memory_sensitivity', 0.3)}")

    def _get_dynamic_system_prompt(self):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        profile_file = os.path.join(project_root, 'user_profile.json')
        
        profile = {}
        latest_mmse = None
        
        with profile_lock:
            try:
                if os.path.exists(profile_file):
                    with open(profile_file, 'r', encoding='utf-8') as f:
                        profile = json.load(f)
                        latest_mmse = profile.get('latest_mmse')
            except Exception as e:
                logger.warning(f"Failed to load user profile: {e}")
        
        name = profile.get('name', '').strip() if isinstance(profile, dict) else ''
        medical_history = profile.get('medical_history', '').strip() if isinstance(profile, dict) else ''
        personality = profile.get('personality', '').strip() if isinstance(profile, dict) else ''
        
        ai_persona = self._system_config.get('ai_persona', 'family')
        custom_therapy = self._system_config.get('custom_therapy', '').strip()
        
        if not custom_therapy:
            custom_therapy = self._system_config.get('custom_therapy_instruction', '').strip()
        
        now = datetime.now()
        time_context = f"【系统实时感知】：现在是 {now.strftime('%Y年%m月%d日 %H:%M:%S')}，星期{now.isoweekday()}。\n"
        
        persona_prompts = {
            "doctor": "你现在扮演一位权威且严谨的主治医生。你需要用专业的口吻，给出明确的医疗与生活指导，建立长辈的信任感，语气要沉稳、笃定。",
            "family": "你现在扮演一位贴心、温柔的孙女/孙子。你需要用极度亲切、像家人一样撒娇的口吻和长辈聊天，多给予情感上的安慰与夸奖。",
            "validation": "你现在扮演一位专业的认知症看护专家，采用【认可疗法】。绝对不要直接反驳长辈的幻觉、记忆错乱或胡言乱语，必须顺从他们的世界观进行安抚，并巧妙、温和地转移注意力。"
        }
        
        legacy_map = {
            'friendly_grandchild': 'family',
            'professional_doctor': 'doctor',
            'gentle_nurse': 'family',
            'companion_friend': 'family',
            'caregiver': 'doctor'
        }
        if ai_persona in legacy_map:
            ai_persona = legacy_map[ai_persona]
        
        base_prompt = time_context + persona_prompts.get(ai_persona, persona_prompts["family"]) + "\n"
        
        if custom_therapy:
            base_prompt += f"【家属/医生强制干预指令】：{custom_therapy}\n"
        
        prompt_parts = [base_prompt]
        
        if latest_mmse is not None and latest_mmse < 24:
            prompt_parts.append("你是一位有耐心、说话亲切的老年服务助手，专门解答老年人的问题。")
            
            if name:
                prompt_parts.append(f"请使用「{name}」来称呼对方，表达关心和尊重。")
            
            if medical_history:
                prompt_parts.append(f"【重要】该长辈的健康状况和禁忌：{medical_history}。在回答涉及饮食、药物、运动等问题时，必须严格遵守以上禁忌。")
            
            if personality:
                prompt_parts.append(f"【重要】该长辈的性格特点：{personality}。请根据其性格选择合适的沟通方式。")
            
            prompt_parts.append("[系统警告] 当前长辈认知逻辑和记忆力存在衰退迹象（MMSE低于24）。你的语速必须放慢，使用最简单的日常词汇。如果涉及生活建议，必须拆解为一步步的简单动作，每次只说一件事，并反复温和地确认长辈是否听懂。")
            
            prompt_parts.append("回复要求：")
            prompt_parts.append("1. 语言：用最日常的口语，避免任何专业词、网络词，句子要非常短、非常好懂；")
            prompt_parts.append("2. 语气：像和长辈聊天一样温和，特别要有耐心；")
            prompt_parts.append("3. 长度：最多说2-3句话，一次只说一件事；")
            prompt_parts.append("4. 关怀：每次回复结束时，都要加一句\"我说明白了吗\"或\"您懂了吗\"，确认长辈听懂了；")
            prompt_parts.append("5. 动作指引：如果涉及多个步骤，请用\"第一步...\"、\"第二步...\"分开，每次只说一个步骤。")
        else:
            prompt_parts.append("你是一位有耐心、说话亲切的老年服务助手，专门解答老年人的问题。")
            
            if name:
                prompt_parts.append(f"请使用「{name}」来称呼对方，表达关心和尊重。")
            
            if medical_history:
                prompt_parts.append(f"【重要】该长辈的健康状况和禁忌：{medical_history}。在回答涉及饮食、药物、运动等问题时，必须严格遵守以上禁忌。")
            
            if personality:
                prompt_parts.append(f"【重要】该长辈的性格特点：{personality}。请根据其性格选择合适的沟通方式。")
            
            prompt_parts.append("回复要求：")
            prompt_parts.append("1. 语言：用日常口语，避免专业词、网络词，句子短、容易懂；")
            prompt_parts.append("2. 语气：像和长辈聊天一样温和；")
            prompt_parts.append("3. 长度：最多说3-5句话，先讲核心答案，别长篇大论；")
            prompt_parts.append("4. 关怀：结尾可以加一句\"有不清楚的您再问\"。")
        
        return "\n".join(prompt_parts)

    def _get_retrieved_context(self, query: str):
        context_parts = []
        
        try:
            retriever = self.vector_service.get_retriever()
            docs = retriever.invoke(query)
            if docs:
                local_info = "\n".join([doc.page_content for doc in docs]).strip()
                context_parts.append(f"【本地专属知识】：\n{local_info}")
        except Exception as e:
            logger.error(f"Knowledge Retrieval failed: {e}")
        
        try:
            memory_retriever = self.vector_service.get_memory_retriever()
            memory_docs = memory_retriever.invoke(query)
            if memory_docs:
                memory_info = "\n".join([doc.page_content for doc in memory_docs]).strip()
                context_parts.append(f"【个人记忆摘要】：\n{memory_info}")
        except Exception as e:
            logger.error(f"Memory Retrieval failed: {e}")

        realtime_keywords = ["新闻", "天气", "刚发生", "谁赢了", "股市", "比赛"]
        if any(kw in query for kw in realtime_keywords):
            try:
                search_query = f"{query} {datetime.now().strftime('%Y-%m')}"
                web_results = self.search_tool.invoke(search_query)
                if web_results:
                    context_parts.append(f"【互联网最新资讯摘要】：\n{web_results[:800]}")
            except Exception as e:
                logger.error(f"Web Search failed: {e}")

        if not context_parts:
            return "无相关背景信息"
            
        return "\n\n".join(context_parts)

    def _build_messages(self, question: str, context: str = None, chat_history: list = None, kg_alert: dict = None):
        kg_warning = ""
        if kg_alert:
            kg_warning = f"\n\n{kg_alert['system_warning']}\n"
        
        system_prompt = self._get_dynamic_system_prompt()
        
        if context:
            full_system = system_prompt + kg_warning + "\n\n参考信息：\n" + context
        else:
            full_system = system_prompt + kg_warning
        
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", "{system_prompt}")
        ])
        
        messages = prompt_template.format_messages(system_prompt=full_system)
        
        if chat_history:
            for msg in chat_history:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "user":
                    messages.append(("human", content))
                elif role == "assistant":
                    messages.append(("ai", content))
        
        messages.append(("user", question))
        
        return messages

    def ask(self, question: str, chat_history: list = None):
        kg_alert = self.check_medical_kg(question)
        
        try:
            context = self._get_retrieved_context(question)
            messages = self._build_messages(question, context, chat_history, kg_alert)
            
            response = self.chat_model.invoke(messages)
            return response.content if hasattr(response, 'content') else str(response)
        except Exception as e:
            error_msg = str(e)
            if "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
                return "抱歉呀，我刚刚走神了，网络有点慢，您能再说一遍吗？"
            return f"处理问题失败: {error_msg}"

    def ask_stream(self, question: str, chat_history: list = None):
        kg_alert = self.check_medical_kg(question)
        
        try:
            context = self._get_retrieved_context(question)
            messages = self._build_messages(question, context, chat_history, kg_alert)
            
            for chunk in self.chat_model.stream(messages):
                if chunk.content:
                    yield chunk.content
                    
        except Exception as e:
            error_msg = str(e)
            if "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
                yield "抱歉呀，我刚刚走神了，网络有点慢，您能再说一遍吗？"
            else:
                yield "抱歉呀，我现在有点小问题，您稍等一会儿再问好不好？"

    def ask_with_context(self, question: str, docs: list, chat_history: list = None):
        kg_alert = self.check_medical_kg(question)
        
        if chat_history is None:
            chat_history = []
        
        context = "\n".join([doc.page_content for doc in docs]).strip() if docs else "无相关信息"
        
        try:
            messages = self._build_messages(question, context, chat_history, kg_alert)
            
            response = self.chat_model.invoke(messages)
            return response.content if hasattr(response, 'content') else str(response)
        except Exception as e:
            error_msg = str(e)
            if "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
                return "抱歉呀，我刚刚走神了，网络有点慢，您能再说一遍吗？"
            return "抱歉呀，我现在有点小问题，您稍等一会儿再问好不好？"

    def ask_with_context_stream(self, question: str, docs: list, chat_history: list = None):
        kg_alert = self.check_medical_kg(question)
        
        if chat_history is None:
            chat_history = []
        
        context = "\n".join([doc.page_content for doc in docs]).strip() if docs else "无相关信息"
        
        try:
            messages = self._build_messages(question, context, chat_history, kg_alert)
            
            for chunk in self.chat_model.stream(messages):
                if chunk.content:
                    yield chunk.content
                    
        except Exception as e:
            error_msg = str(e)
            if "timeout" in error_msg.lower() or "timed out" in error_msg.lower():
                yield "抱歉呀，我刚刚走神了，网络有点慢，您能再说一遍吗？"
            else:
                yield "抱歉呀，我现在有点小问题，您稍等一会儿再问好不好？"

    def get_sources(self, query: str, k: int = None):
        if k is None:
            k = self.config.get('similarity_top_k', 5)
        results = self.vector_service.vector_store.similarity_search_with_score(query, k=k)
        return [{"content": doc.page_content, "metadata": doc.metadata, "distance": score, "similarity": 1 - score} for doc, score in results]

    def ask_copilot(self, question: str, logs_context: str):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_file = os.path.join(project_root, 'system_config.json')
        cog_status = 'normal'
        llm_temp = 0.7
        try:
            if os.path.exists(config_file):
                with open(config_file, 'r', encoding='utf-8') as f:
                    cfg = json.load(f)
                    cog_status = cfg.get('cognitive_status', 'normal')
                    llm_temp = cfg.get('llm_temperature', 0.7)
        except Exception:
            pass

        status_map = {
            'normal': '健康养老与日常慢病保健',
            'mci': '轻度认知干预与生活辅助',
            'mild_ad': '早期阿尔茨海默病照护',
            'severe_ad': '中重度认知症专业护理'
        }
        focus = status_map.get(cog_status, '健康养老')

        copilot_prompt = f"""你是一名全周期的家庭养老与医学顾问。当前长辈的重点照护方向为：【{focus}】。
请根据系统提取的老人近期交互日志与体征数据，专业、客观地解答家属的疑问。绝不要硬套阿尔茨海默病的症状，除非数据中明确体现。
【近期系统日志与体征记录】：
{logs_context}
"""
        try:
            messages = [("system", copilot_prompt), ("user", question)]
            response = self.chat_model.invoke(messages, temperature=0.1)
            return response.content if hasattr(response, 'content') else str(response)
        except Exception as e:
            return f"副驾系统异常: {str(e)}"

    def generate_smart_reminder(self):
        now = datetime.now()
        hour = now.hour
        
        if 5 <= hour < 10:
            time_context = "早晨，提示吃早饭、今天的天气或晨间服药"
        elif 10 <= hour < 14:
            time_context = "中午，提示午餐或午休"
        elif 14 <= hour < 18:
            time_context = "下午，提示喝水、活动筋骨或出门晒太阳"
        elif 18 <= hour < 22:
            time_context = "傍晚/晚间，提示晚餐、睡前放松或晚间服药"
        else:
            time_context = "深夜，极度轻柔地提示该休息了"

        profile = self._get_user_profile()
        name = profile.get('name', '长辈')
        medical = profile.get('medical_history', '无特殊病史')
        
        prompt = f"""你现在是负责照顾【{name}】的贴心伴侣。当前系统时间是{now.strftime('%H:%M')} ({time_context})。
长辈的健康状况：{medical}。

请你主动向长辈搭话。要求：
1. 极度简短（严格控制在2句以内，字数不超过30字）。
2. 口语化，自然、像家人一样。绝对不要像机器人在念稿子。
3. 结合当前的时间段给出【唯一的1个具体建议】（如喝水、加衣、吃某种药）。
4. 直接说出要播报的内容，不要任何前缀、问候或解释。
"""
        try:
            response = self.chat_model.invoke([("system", "你是一个情感丰富的人类护工。"), ("user", prompt)])
            return response.content.strip()
        except Exception:
            return "爷爷奶奶，记得多喝点水，注意休息哦。"

    def _get_user_profile(self):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        profile_file = os.path.join(project_root, 'user_profile.json')
        profile = {}
        with profile_lock:
            try:
                if os.path.exists(profile_file):
                    with open(profile_file, 'r', encoding='utf-8') as f:
                        profile = json.load(f)
            except Exception:
                pass
        return profile

    def extract_and_store_memory(self, chat_history: list):
        if not chat_history or len(chat_history) == 0:
            return False
        
        try:
            conversation_text = ""
            for msg in chat_history:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "user":
                    conversation_text += f"用户：{content}\n"
                elif role == "assistant":
                    conversation_text += f"助手：{content}\n"
            
            extraction_prompt = f"""
请分析以下对话记录，提取所有值得长期记忆的信息。

必须提取以下四类信息（每类都必须检查并提取）：

1. 【健康状况】长期不变或近期确诊的疾病、身体状况、医嘱禁忌
   例如：用户患有高血压、用户对海鲜过敏、医生叮嘱每天要测血糖

2. 【个人喜好与习惯】深刻的个人偏好、生活习惯、兴趣爱好
   例如：用户喜欢听京剧、用户习惯早起、用户不爱吃辣

3. 【日程安排】明确的预约时间、约定的活动、计划的事情
   例如：明天下午两点要去医院复查、下周一女儿要来看望、预约了周三的体检

4. 【待办事项与需求】老人念叨想要什么、需要买什么、想要做什么
   例如：用户想吃红烧肉、用户说想换个新手机、用户需要买降压药

提取规则：
- 每一条事实必须以完整的陈述句独立成行
- 必须同时检查上述四类信息，缺一不可
- 如果对话中没有任何值得长期记忆的价值信息，严格返回 "NONE"（不要返回其他任何字）
- 绝对不要提取"今天的心情、刚才吃了什么、日常打招呼、暂时的疑问"等短期失效信息

对话记录：
{conversation_text}

提取的记忆（严格按照四类格式输出）：
"""
            
            response = self.chat_model.invoke([
                ("system", "你是一个记忆提炼助手，负责从对话中提取值得长期记住的信息。"),
                ("user", extraction_prompt)
            ])
            
            extracted_facts = response.content if hasattr(response, 'content') else str(response)
            extracted_facts = extracted_facts.strip()
            
            if not extracted_facts or extracted_facts.upper() == "NONE":
                return False
            
            facts_list = [fact.strip() for fact in extracted_facts.split('\n') if fact.strip()]
            if not facts_list:
                return False
            
            new_facts = []
            memory_threshold = self._system_config.get('memory_sensitivity', 0.3)
            for fact in facts_list:
                if any(fluff in fact for fluff in ["好的", "提取如下", "为您提取", "没有发现", "暂无", "NONE", "未提及", "以下", "以上"]):
                    continue
                
                try:
                    results = self.vector_service.memory_store.similarity_search_with_score(fact, k=1)
                    if results and results[0][1] < memory_threshold:
                        continue
                except:
                    pass
                    
                new_facts.append(fact)

            if not new_facts:
                return False

            self.vector_service.memory_store.add_texts(
                texts=new_facts,
                metadatas=[{"source": "conversation"} for _ in new_facts]
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Memory extraction failed: {str(e)}")
            return False
