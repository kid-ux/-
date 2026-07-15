#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
知识库管理模块 - 知识库状态查询和数据管理

提供知识库的查看状态、清除数据等功能
"""

import os
import shutil
from pathlib import Path

from config import (
    md5_path,
    persist_directory,
)


def clear_knowledge_base() -> None:
    """清除知识库数据"""
    confirm = input("确定要清除所有数据吗? (y/N): ")
    if confirm.lower() != 'y':
        return

    if os.path.exists(persist_directory):
        shutil.rmtree(persist_directory)
        print("✓ 已清除向量数据库")

    if os.path.exists(md5_path):
        os.remove(md5_path)
        print("✓ 已清除MD5记录")


def show_knowledge_base_status() -> None:
    """显示知识库状态"""
    print("\n知识库状态")
    separator = "=" * 50

    # 统计已上传文档数
    md5_file = Path(md5_path)
    if md5_file.exists():
        with open(md5_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            docs_count = len([l for l in lines if l.strip()])
            print(f"  已上传文档: {docs_count}")
    else:
        print("  已上传文档: 0")

    # 检查向量数据库
    chroma_path = Path(persist_directory)
    print(f"  向量数据库: {'已创建' if chroma_path.exists() else '未创建'}")
    print(separator)
