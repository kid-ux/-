#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语义分块器 - 基于句子级别的语义相似性进行分块

原理：
1. 先按句子分割文本
2. 使用嵌入模型计算句子的语义向量
3. 计算相邻句子的语义相似度
4. 将语义相近的句子归为同一块
"""

import re
import logging
from typing import List, Dict, Any, Optional

import numpy as np

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SemanticTextSplitter:
    """
    语义分块器 - 基于句子级别的语义相似性进行分块
    """

    def __init__(
        self,
        embedding_model: Optional[Any] = None,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        similarity_threshold: float = 0.7,
        min_sentence_length: int = 10,
        max_sentence_length: int = 2000
    ) -> None:
        """
        初始化语义分块器

        Args:
            embedding_model: 嵌入模型实例
            chunk_size: 每个块的目标字符数
            chunk_overlap: 相邻块之间的重叠字符数
            similarity_threshold: 相似度阈值
            min_sentence_length: 最小句子长度
            max_sentence_length: 最大句子长度
        """
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.similarity_threshold = similarity_threshold
        self.min_sentence_length = min_sentence_length
        self.max_sentence_length = max_sentence_length

        logger.info(f"初始化语义分块器: chunk_size={chunk_size}, overlap={chunk_overlap}, threshold={similarity_threshold}")

    def split(self, text: str) -> List[Dict[str, Any]]:
        """
        执行语义分块

        Args:
            text: 输入文本

        Returns:
            分块结果列表，每个元素包含块内容和元数据
        """
        if not text or not text.strip():
            return []

        # 步骤1: 按句子分割
        sentences = self._split_into_sentences(text)

        if len(sentences) == 1:
            # 只有一个句子，直接返回
            return [{'content': text.strip(), 'metadata': {'chunking_method': 'single_sentence'}}]

        logger.info(f"文本已分割为 {len(sentences)} 个句子")

        # 步骤2: 使用嵌入模型进行语义分块
        if self.embedding_model:
            return self._semantic_chunking(sentences)
        else:
            # 如果没有嵌入模型，使用简单的滑动窗口分块
            logger.warning("未提供嵌入模型，使用简单分块")
            return self._simple_chunking(sentences)

    def _split_into_sentences(self, text: str) -> List[str]:
        """
        将文本分割成句子

        Args:
            text: 输入文本

        Returns:
            句子列表
        """
        # 使用常见的中英文句子分隔符
        sentence_pattern = r'[。！？.!?\n]+'
        parts = re.split(sentence_pattern, text)

        # 清理并过滤空句子
        sentences = []
        for part in parts:
            sentence = part.strip()
            if sentence and len(sentence) >= self.min_sentence_length:
                # 截断过长的句子
                if len(sentence) > self.max_sentence_length:
                    sentence = sentence[:self.max_sentence_length]
                sentences.append(sentence)

        return sentences

    def _simple_chunking(self, sentences: List[str]) -> List[Dict[str, Any]]:
        """
        简单分块策略（当没有嵌入模型时使用）

        Args:
            sentences: 句子列表

        Returns:
            分块结果
        """
        chunks: List[Dict[str, Any]] = []
        current_chunk: List[str] = []
        current_length = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            if current_length + sentence_len <= self.chunk_size:
                # 添加到当前块
                current_chunk.append(sentence)
                current_length += sentence_len
            else:
                # 保存当前块，开始新块
                if current_chunk:
                    content = ' '.join(current_chunk)
                    chunks.append({
                        'content': content,
                        'metadata': {'chunking_method': 'simple_window'}
                    })

                # 检查是否需要保留重叠
                if self.chunk_overlap > 0 and current_chunk:
                    # 从上一个块的末尾取部分内容作为重叠
                    overlap_text = ' '.join(current_chunk[-2:])
                    current_chunk = [overlap_text, sentence]
                    current_length = len(overlap_text) + sentence_len
                else:
                    current_chunk = [sentence]
                    current_length = sentence_len

        # 处理最后一个块
        if current_chunk:
            content = ' '.join(current_chunk)
            if content:
                chunks.append({
                    'content': content,
                    'metadata': {'chunking_method': 'simple_window'}
                })

        logger.info(f"简单分块完成: {len(chunks)} 个块")
        return chunks

    def _semantic_chunking(self, sentences: List[str]) -> List[Dict[str, Any]]:
        """
        基于语义相似度的分块

        Args:
            sentences: 句子列表

        Returns:
            分块结果
        """
        chunks: List[Dict[str, Any]] = []
        current_chunk: List[str] = []
        current_embeddings: List[np.ndarray] = []

        logger.info("开始计算句子嵌入向量...")

        # 步骤1: 计算每个句子的嵌入向量
        embeddings = []
        for i, sentence in enumerate(sentences):
            try:
                embedding = self.embedding_model.embed_query(sentence)
                embeddings.append(np.array(embedding))
            except Exception as e:
                logger.warning(f"计算句子嵌入失败: {e}")
                # 使用零向量作为降级方案
                embeddings.append(np.zeros(768))

        # 步骤2: 遍历句子，计算相似度并分块
        for i, (sentence, embedding) in enumerate(zip(sentences, embeddings)):
            if not current_chunk:
                # 第一个句子，开始新块
                current_chunk.append(sentence)
                current_embeddings.append(embedding)
                continue

            # 计算与最后一个句子的语义相似度
            last_embedding = current_embeddings[-1]
            similarity = self._cosine_similarity(embedding, last_embedding)

            # 步骤3: 根据相似度决定是否继续当前块
            if (similarity >= self.similarity_threshold and
                len(' '.join(current_chunk)) + len(sentence) <= self.chunk_size):
                # 相似度高且未超限，继续添加到当前块
                current_chunk.append(sentence)
                current_embeddings.append(embedding)
            else:
                # 保存当前块
                if current_chunk:
                    content = ' '.join(current_chunk)
                    if content:
                        # 计算块的平均相似度作为质量指标
                        avg_similarity = self._calculate_avg_similarity(current_embeddings)
                        chunks.append({
                            'content': content,
                            'metadata': {
                                'chunking_method': 'semantic',
                                'num_sentences': len(current_chunk),
                                'avg_similarity': avg_similarity
                            }
                        })

                # 开始新块
                current_chunk = [sentence]
                current_embeddings = [embedding]

        # 处理最后一个块
        if current_chunk:
            content = ' '.join(current_chunk)
            if content:
                avg_similarity = self._calculate_avg_similarity(current_embeddings)
                chunks.append({
                    'content': content,
                    'metadata': {
                        'chunking_method': 'semantic',
                        'num_sentences': len(current_chunk),
                        'avg_similarity': avg_similarity
                    }
                })

        logger.info(f"语义分块完成: {len(chunks)} 个块")
        return chunks

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        计算余弦相似度

        Args:
            vec1: 向量1
            vec2: 向量2

        Returns:
            余弦相似度 (0-1)
        """
        if np.linalg.norm(vec1) == 0 or np.linalg.norm(vec2) == 0:
            return 0.0

        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

    def _calculate_avg_similarity(self, embeddings: List[np.ndarray]) -> float:
        """
        计算嵌入向量列表的平均相似度

        Args:
            embeddings: 嵌入向量列表

        Returns:
            平均相似度
        """
        if len(embeddings) < 2:
            return 1.0

        total_similarity = 0.0
        count = 0

        for i in range(len(embeddings) - 1):
            sim = self._cosine_similarity(embeddings[i], embeddings[i + 1])
            total_similarity += sim
            count += 1

        return total_similarity / count if count > 0 else 0.0
