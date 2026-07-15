#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
滑动窗口分块器 - 使用滑动窗口确保上下文连贯性

原理：
1. 按固定大小分块
2. 相邻块之间有重叠区域（overlap）
3. 保持信息的连续性和完整性
"""

import logging
from typing import List, Dict, Any

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SlidingWindowSplitter:
    """
    滑动窗口分块器 - 使用滑动窗口确保上下文连贯性
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        min_chunk_size: int = 50
    ) -> None:
        """
        初始化滑动窗口分块器

        Args:
            chunk_size: 每个块的大小（字符数）
            chunk_overlap: 相邻块之间的重叠大小
            min_chunk_size: 最小块大小
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def split(self, text: str) -> List[Dict[str, Any]]:
        """
        执行滑动窗口分块

        Args:
            text: 输入文本

        Returns:
            分块结果列表
        """
        if not text or not text.strip():
            return []

        text = text.strip()
        text_len = len(text)

        if text_len <= self.min_chunk_size:
            return [{'content': text, 'metadata': {'chunking_method': 'sliding_window'}}]

        chunks: List[Dict[str, Any]] = []
        start = 0
        chunk_index = 0

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            chunk_content = text[start:end]

            # 如果不是第一个块，尝试从句子边界开始
            if start > 0:
                # 找到上一个句子结束的位置
                sentence_ends = [chunk_content.rfind(c) for c in '。！？.!?\n']
                last_sentence_end = max([e for e in sentence_ends if e > 0], default=0)

                # 如果找到句子边界，从那里开始（保留overlap）
                if last_sentence_end > len(chunk_content) * 0.3:
                    actual_start = max(0, start + last_sentence_end + 1 - self.chunk_overlap)
                    chunk_content = text[actual_start:end].strip()
                    if not chunk_content:
                        chunk_content = text[start:end].strip()

            # 检查是否满足最小长度
            if len(chunk_content) < self.min_chunk_size and start > 0:
                # 合并到前一个块
                if chunks:
                    chunks[-1]['content'] += '\n' + chunk_content
                    break
                else:
                    chunks.append({
                        'content': chunk_content,
                        'metadata': {
                            'chunking_method': 'sliding_window',
                            'chunk_index': chunk_index
                        }
                    })
                    break

            chunks.append({
                'content': chunk_content,
                'metadata': {
                    'chunking_method': 'sliding_window',
                    'chunk_index': chunk_index,
                    'start_pos': start,
                    'end_pos': end
                }
            })

            # 移动窗口（考虑重叠）
            start = end - self.chunk_overlap
            chunk_index += 1

            if start >= text_len:
                break

        logger.info(f"滑动窗口分块完成: {len(chunks)} 个块")
        return chunks
