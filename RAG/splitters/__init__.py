#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分块器模块包 - 文本分块策略

提供多种文本分块策略：
  - SemanticTextSplitter: 语义分块器（基于句子嵌入）
  - SlidingWindowSplitter: 滑动窗口分块器
  - MarkdownHeaderSplitter: Markdown标题分块器
"""

from splitters.semantic_splitter import SemanticTextSplitter
from splitters.sliding_splitter import SlidingWindowSplitter
from splitters.markdown_splitter import MarkdownHeaderSplitter

__all__ = [
    'SemanticTextSplitter',
    'SlidingWindowSplitter',
    'MarkdownHeaderSplitter',
]
