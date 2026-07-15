#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Markdown标题分块器 - 基于标题结构进行分块

原理：
1. 解析Markdown文件的标题层级结构
2. 每个标题及其下属内容形成一个块
3. 保持文档的逻辑结构完整性
"""

import re
import logging
from typing import List, Dict, Any

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MarkdownHeaderSplitter:
    """
    Markdown标题分块器 - 基于标题结构进行分块
    """

    def __init__(
        self,
        chunk_size: int = 2000,
        min_chunk_size: int = 100
    ) -> None:
        """
        初始化Markdown分块器

        Args:
            chunk_size: 每个块的最大字符数
            min_chunk_size: 每个块的最小字符数
        """
        self.chunk_size = chunk_size
        self.min_chunk_size = min_chunk_size

    def split(self, text: str, headers: List[Dict]) -> List[Dict[str, Any]]:
        """
        执行Markdown标题分块

        Args:
            text: Markdown文本
            headers: 标题列表

        Returns:
            分块结果列表
        """
        if not text.strip() or not headers:
            return [{'content': text.strip(), 'metadata': {'chunking_method': 'markdown_no_header'}}]

        chunks: List[Dict[str, Any]] = []

        for i, header in enumerate(headers):
            header_level = header['level']
            header_title = header['title']
            header_pos = header['position']

            # 找到下一个标题的位置（或者文本结束）
            next_header_pos = headers[i + 1]['position'] if i + 1 < len(headers) else len(text)

            # 提取当前标题下的内容
            section_content = text[header_pos:next_header_pos].strip()

            # 清理内容，去除标题行本身
            section_content = re.sub(
                r'^#{1,6}\s+.+\n',
                '',
                section_content,
                flags=re.MULTILINE
            ).strip()

            if not section_content:
                continue

            # 如果内容太长，需要进一步分割
            if len(section_content) > self.chunk_size:
                sub_chunks = self._split_long_content(section_content, header_title, header_level)
                chunks.extend(sub_chunks)
            else:
                chunks.append({
                    'content': section_content,
                    'metadata': {
                        'chunking_method': 'markdown_header',
                        'heading': header_title,
                        'heading_level': header_level
                    }
                })

        # 处理没有标题的部分（前言等）
        first_header_pos = headers[0]['position'] if headers else 0
        if first_header_pos > 0:
            preface = text[:first_header_pos].strip()
            if preface and len(preface) >= self.min_chunk_size:
                chunks.insert(0, {
                    'content': preface,
                    'metadata': {
                        'chunking_method': 'markdown_preface',
                        'heading': '前言',
                        'heading_level': 0
                    }
                })

        logger.info(f"Markdown标题分块完成: {len(chunks)} 个块")
        return chunks

    def _split_long_content(
        self,
        content: str,
        context_heading: str,
        heading_level: int
    ) -> List[Dict[str, Any]]:
        """
        分割过长的内容段

        Args:
            content: 要分割的内容
            context_heading: 上下文标题
            heading_level: 标题层级

        Returns:
            分割后的内容列表
        """
        chunks: List[Dict[str, Any]] = []

        # 使用段落分割
        paragraphs = content.split('\n\n')
        current_para: List[str] = []
        current_length = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_len = len(para)

            if para_len > self.chunk_size:
                # 先保存当前段落
                if current_para:
                    content_str = '\n\n'.join(current_para)
                    chunks.append({
                        'content': content_str,
                        'metadata': {
                            'chunking_method': 'markdown_subchunk',
                            'heading': context_heading,
                            'heading_level': heading_level
                        }
                    })
                    current_para = []
                    current_length = 0

                # 递归分割长段落
                sub_chunks = self._split_paragraph(para, self.chunk_size)
                for sub_chunk in sub_chunks:
                    chunks.append({
                        'content': sub_chunk,
                        'metadata': {
                            'chunking_method': 'markdown_subchunk',
                            'heading': context_heading,
                            'heading_level': heading_level
                        }
                    })
            elif current_length + para_len <= self.chunk_size:
                current_para.append(para)
                current_length += para_len
            else:
                if current_para:
                    content_str = '\n\n'.join(current_para)
                    chunks.append({
                        'content': content_str,
                        'metadata': {
                            'chunking_method': 'markdown_subchunk',
                            'heading': context_heading,
                            'heading_level': heading_level
                        }
                    })
                current_para = [para]
                current_length = para_len

        # 处理最后一个段落
        if current_para:
            content_str = '\n\n'.join(current_para)
            if content_str:
                chunks.append({
                    'content': content_str,
                    'metadata': {
                        'chunking_method': 'markdown_subchunk',
                        'heading': context_heading,
                        'heading_level': heading_level
                    }
                })

        return chunks if chunks else [{
            'content': content[:self.chunk_size],
            'metadata': {
                'chunking_method': 'markdown_truncated',
                'heading': context_heading,
                'heading_level': heading_level
            }
        }]

    def _split_paragraph(self, text: str, max_size: int) -> List[str]:
        """
        分割长段落

        Args:
            text: 要分割的文本
            max_size: 最大块大小

        Returns:
            分割后的块列表
        """
        chunks: List[str] = []
        start = 0

        while start < len(text):
            end = min(start + max_size, len(text))
            chunks.append(text[start:end])
            start = end

        return chunks if chunks else [text]
