#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG知识库文档上传工具 + 交互式问答 

功能：
  1. 文档上传到RAG知识库
  2. 交互式问答（硅基流动向量检索 + Minimax对话）
"""

import sys
import argparse
import requests
from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from config import load_config
from uploader import KnowledgeBaseUploader
from manager import clear_knowledge_base, show_knowledge_base_status

# ===================== 加载配置 =====================
config = load_config()
SILICONFLOW_API_KEY = config.get("siliconflow_api_key", "")
EMBEDDING_MODEL = config.get("embedding_model", "BAAI/bge-m3")

MINIMAX_API_KEY = config.get("minimax_api_key", "")
MINIMAX_GROUP_ID = config.get("minimax_group_id", "")

# 初始化硅基流动嵌入模型
embeddings = None
if SILICONFLOW_API_KEY:
    try:
        embeddings = OpenAIEmbeddings(
            api_key=SILICONFLOW_API_KEY,
            base_url="https://api.siliconflow.cn/v1",
            model=EMBEDDING_MODEL,
            chunk_size=50  # 防大文件报错
        )
        print("✅ 硅基流动 BGE 嵌入接口初始化成功")
    except Exception as e:
        print(f"⚠️ 嵌入接口初始化失败: {e}")
else:
    print("⚠️ 未配置硅基流动 API Key，功能不可用")

# ===================== Minimax 原生问答接口 =====================
def get_minimax_answer(query, context):
    """调用Minimax原生聊天接口"""
    if not MINIMAX_API_KEY or not MINIMAX_GROUP_ID:
        return "❌ 未配置Minimax API Key/Group ID，无法生成回答"
    
    prompt = f"""
请严格按照以下要求回答用户问题：
1. 语言简洁易懂，不用专业术语，适合老年人理解；
2. 只基于提供的上下文回答，不编造任何信息；
3. 语气亲切、耐心，分点说明（如果有多个要点）。

上下文：{context}
用户问题：{query}
    """
    
    url = "https://api.minimax.chat/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {MINIMAX_API_KEY}",
        "Content-Type": "application/json",
        "GroupId": MINIMAX_GROUP_ID  # 👈 重新启用 Group ID
    }
    data = {
        "model": config.get("chat_model", "abab6.5s-chat"),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": config.get("chat_temperature", 1.0),
        "max_tokens": 2048
    }
    
    try:
        response = requests.post(url, headers=headers, json=data, timeout=30)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"❌ 回答生成失败: {str(e)}"

# ===================== 交互式问答入口 =====================
def start_chat():
    if not embeddings:
        print("❌ 嵌入模型初始化失败，无法启动问答")
        return
    try:
        vector_db = Chroma(
            collection_name=config.get("collection_name", "rag"),
            persist_directory=config.get("persist_directory", "./chroma_db"),
            embedding_function=embeddings
        )
        print("✅ 向量库加载成功")
    except Exception as e:
        print(f"❌ 向量库加载失败: {e}")
        return
    
    print("\n" + "="*60)
    print("🎉 RAG问答系统（硅基检索 + Minimax回答）已启动！")
    print("💡 输入问题提问，输入q/退出 结束")
    print("="*60)
    
    while True:
        query = input("\n👉 你的问题：").strip()
        if query.lower() in ["q", "退出"]:
            print("👋 退出问答系统！")
            break
        if not query:
            continue
        
        try:
            docs = vector_db.similarity_search(query, k=config.get("similarity_top_k", 5))
            context = "\n".join([doc.page_content for doc in docs]) if docs else "无相关文档"
        except Exception as e:
            print(f"❌ 检索失败: {e}")
            continue
        
        answer = get_minimax_answer(query, context)
        print(f"\n🤖 回答：\n{answer}")

# ===================== 主函数 =====================
def main() -> None:
    parser = argparse.ArgumentParser(description="RAG知识库工具")
    parser.add_argument('path', nargs='?', default='./documents')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--clear', action='store_true')
    parser.add_argument('--chunking', type=str, default='semantic', choices=['semantic', 'sliding', 'markdown', 'hybrid'])
    parser.add_argument('--chat', action='store_true')
    args = parser.parse_args()

    if args.chat:
        start_chat()
        return
    if args.clear:
        clear_knowledge_base()
        return
    if args.status:
        show_knowledge_base_status()
        return

    path = Path(args.path)
    print("="*50)
    print("RAG 知识库上传工具")
    print("="*50)
    try:
        uploader = KnowledgeBaseUploader(chunking_strategy=args.chunking)
        if embeddings:
            uploader.embedding_model = embeddings
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        sys.exit(1)

    if path.is_file():
        uploader.upload_file(str(path))
    elif path.is_dir():
        stats = uploader.upload_folder(str(path))
        uploader.print_stats(stats)

if __name__ == "__main__":
    main()