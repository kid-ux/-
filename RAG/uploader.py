#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
知识库上传器 - 支持语义分块（完美适配硅基流动 BGE 模型）
"""

import os
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Any, List

def get_config():
    try:
        from config import load_config
        return load_config()
    except Exception as e:
        print(f"配置加载失败: {e}")
        import sys
        sys.exit(1)

from md5_utils import get_file_md5, save_md5, load_existing_md5s
from document_reader import read_document
from splitters import SemanticTextSplitter, SlidingWindowSplitter, MarkdownHeaderSplitter

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings  # 回归官方最稳妥的组件！
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError as e:
    print(f"⚠️  缺少必要的LangChain组件: {e}")
    import sys
    sys.exit(1)

class KnowledgeBaseUploader:
    def __init__(self, chunking_strategy: str = "semantic", embedding_model: Optional[Any] = None) -> None:
        config = get_config()
        print("初始化知识库...")
        print(f"📦 分块策略: {chunking_strategy}")

        self.chunking_strategy = chunking_strategy
        self.collection_name = config["collection_name"]
        self.persist_directory = config["persist_directory"]
        self.max_spliter_char_number = config["max_spliter_char_number"]
        
        self.siliconflow_api_key = config["siliconflow_api_key"]

        if embedding_model is None:
            try:
                # 使用官方组件，指向硅基流动的地址
                self.embedding_model = OpenAIEmbeddings(                    
                    api_key=self.siliconflow_api_key,
                    base_url="https://api.siliconflow.cn/v1",
                    model=config["embedding_model"],
                    chunk_size=50)
                print("✓ 硅基流动 BGE 嵌入模型初始化成功")
            except Exception as e:
                logger.warning(f"无法初始化嵌入模型: {e}")
                print("⚠️  嵌入模型不可用，将使用简单分块")
        else:
            self.embedding_model = embedding_model

        self._init_chunking_strategy()
        os.makedirs(self.persist_directory, exist_ok=True)

        try:
            self.chroma = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_model,
                persist_directory=self.persist_directory
            )
            print("✓ 向量数据库初始化成功")
        except Exception as e:
            logger.error(f"无法初始化Chroma数据库: {e}")
            raise

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
            separators=config["separators"],
            length_function=len,
        )

        self.existing_md5s = load_existing_md5s()
        self.stats: Dict[str, int] = {'total': 0, 'success': 0, 'skipped': 0, 'failed': 0}
        self.chunk_stats: Dict[str, Any] = {'total_chunks': 0, 'avg_chunk_size': 0, 'chunking_methods': {}}

    def _init_chunking_strategy(self) -> None:
        config = get_config()["semantic_chunking_config"]
        self.semantic_config = config
        if self.chunking_strategy == "semantic":
            self.chunker = SemanticTextSplitter(
                embedding_model=self.embedding_model, chunk_size=config["chunk_size"],
                chunk_overlap=config["chunk_overlap"], similarity_threshold=config["similarity_threshold"],
                min_sentence_length=config["min_sentence_length"], max_sentence_length=config["max_sentence_length"]
            )
        elif self.chunking_strategy == "sliding":
            self.chunker = SlidingWindowSplitter(chunk_size=config["chunk_size"], chunk_overlap=config["chunk_overlap"])
        elif self.chunking_strategy == "markdown":
            self.chunker = MarkdownHeaderSplitter(chunk_size=config["chunk_size"] * 2)
        elif self.chunking_strategy == "hybrid":
            self.chunker = None
        else:
            self.chunker = SlidingWindowSplitter(chunk_size=config["chunk_size"], chunk_overlap=config["chunk_overlap"])

    def _smart_split(self, content: str, file_ext: str, headers: Optional[List] = None) -> List[Dict[str, Any]]:
        if self.chunking_strategy == "hybrid":
            if file_ext == '.md' and headers:
                print("  📑 使用Markdown标题分块")
                return MarkdownHeaderSplitter(chunk_size=self.semantic_config["chunk_size"] * 2).split(content, headers)
            elif self.embedding_model:
                print("  🔀 使用语义分块 (BGE模型)")
                return SemanticTextSplitter(embedding_model=self.embedding_model, **self.semantic_config).split(content)
            else:
                print("  📐 使用滑动窗口分块")
                return SlidingWindowSplitter(**self.semantic_config).split(content)

        if hasattr(self.chunker, 'split'):
            if file_ext == '.md' and headers and isinstance(self.chunker, MarkdownHeaderSplitter):
                return self.chunker.split(content, headers)
            else:
                return self.chunker.split(content)
        return [{'content': chunk, 'metadata': {'chunking_method': 'standard'}} for chunk in self.splitter.split_text(content)]

    def _create_metadata(self, source: str, chunk_metadata: Optional[Dict] = None) -> Dict[str, Any]:
        metadata = {
            "source": source,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator": "SemanticUploader",
            "chunking_strategy": self.chunking_strategy,
            "embedding_model": "SiliconFlow-BGE"
        }
        if chunk_metadata:
            metadata.update(chunk_metadata)
        return metadata

    def upload_file(self, file_path: str) -> bool:
        path_obj = Path(file_path)
        if not path_obj.exists():
            print(f"✗ 文件不存在: {file_path}")
            self.stats['failed'] += 1
            return False

        print(f"\n[{self.stats['total'] + 1}] 处理: {path_obj.name}")

        doc_info = read_document(file_path)
        content = doc_info[0]
        ext = doc_info[1]
        headers = doc_info[2] if len(doc_info) > 2 else []

        if content is None:
            self.stats['failed'] += 1
            return False

        file_md5 = get_file_md5(str(path_obj))
        if file_md5 in self.existing_md5s:
            print("  ⏭️  已存在，跳过")
            self.stats['skipped'] += 1
            self.stats['total'] += 1
            return True

        if len(content) > self.max_spliter_char_number:
            chunks = self._smart_split(content, ext, headers)
        else:
            chunks = [{'content': content, 'metadata': {'chunking_method': 'single_document'}}]

        print(f"  📄 已分割为 {len(chunks)} 个语义片段")

        if chunks:
            total_size = sum(len(c['content']) for c in chunks)
            avg_size = total_size // len(chunks) if len(chunks) > 0 else 0
            print(f"  📊 平均片段长度: {avg_size} 字符")

            method_counts: Dict[str, int] = {}
            for chunk in chunks:
                method = chunk.get('metadata', {}).get('chunking_method', 'unknown')
                method_counts[method] = method_counts.get(method, 0) + 1
            print(f"  📈 分块方法: {method_counts}")

            self.chunk_stats['total_chunks'] += len(chunks)
            self.chunk_stats['avg_chunk_size'] = avg_size
            for method, count in method_counts.items():
                self.chunk_stats['chunking_methods'][method] = self.chunk_stats['chunking_methods'].get(method, 0) + count

        texts = [c['content'] for c in chunks]
        metadatas = [self._create_metadata(path_obj.name, c.get('metadata', {})) for c in chunks]

        try:
            self.chroma.add_texts(texts, metadatas=metadatas)
        except Exception as e:
            logger.error(f"添加到向量数据库失败: {e}")
            print(f"  ✗ 添加失败: {e}")
            self.stats['failed'] += 1
            return False

        save_md5(file_md5)
        self.existing_md5s.add(file_md5)
        self.stats['success'] += 1
        self.stats['total'] += 1
        print("  ✓ 成功")
        return True

    def upload_folder(self, folder_path: str) -> Dict[str, int]:
        from config import SUPPORTED_FORMATS
        folder = Path(folder_path)
        if not folder.exists():
            print(f"✗ 文件夹不存在: {folder_path}")
            return self.stats

        files: List[Path] = []
        for fmt in SUPPORTED_FORMATS:
            files.extend(folder.rglob(f"*{fmt}"))

        if not files:
            print(f"✗ 未找到支持的文档: {folder_path}")
            return self.stats

        files = sorted(files)
        print(f"\n📁 扫描完成: {len(files)} 个文档")

        for file_path in files:
            self.upload_file(str(file_path))

        return self.stats

    def print_stats(self, stats: Optional[Dict] = None) -> None:
        if stats is None: stats = self.stats
        separator = "=" * 50
        print(f"\n{separator}\n上传统计\n{separator}")
        print(f"  总数:   {stats['total']}\n  成功:   {stats['success']}")
        print(f"  跳过:   {stats['skipped']}\n  失败:   {stats['failed']}")

        if self.chunk_stats['total_chunks'] > 0:
            print(f"\n分块统计\n  总片段数: {self.chunk_stats['total_chunks']}")
            print(f"  平均片段长度: {self.chunk_stats['avg_chunk_size']} 字符")
            if self.chunk_stats['chunking_methods']:
                print(f"  分块方法分布:")
                for method, count in self.chunk_stats['chunking_methods'].items():
                    print(f"    - {method}: {count}")
        print(separator)