#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
个人记忆库管理工具

功能：管理 RAG 系统中的个人记忆向量库
- 查看所有记忆
- 手动添加记忆
- 删除指定记忆
- 清空所有记忆
"""

import sys
import os
from pathlib import Path

# 修复路径导入问题，确保跨平台兼容
parent_dir = str(Path(__file__).resolve().parent.parent)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

try:
    from RAG.rag_service import RagService
except ImportError:
    # 兼容直接运行的情况
    from rag_service import RagService


class MemoryManager:
    """个人记忆库管理器"""

    def __init__(self):
        """初始化记忆库管理器"""
        self.rag_service = None
        self.memory_store = None
        self._init_services()

    def _init_services(self):
        """初始化 RAG 服务"""
        try:
            print("🔄 正在初始化 RAG 服务...")
            self.rag_service = RagService()
            self.memory_store = self.rag_service.vector_service.memory_store
            print("✅ RAG 服务初始化成功")
        except Exception as e:
            print(f"❌ 服务初始化失败: {str(e)}")
            print("请检查 config.py 配置是否正确")

    def view_all_memories(self):
        """查看所有记忆"""
        print("\n" + "=" * 50)
        print("📋 查看所有记忆")
        print("=" * 50)

        try:
            # 获取所有数据
            memories = self.memory_store.get()

            if not memories or not memories.get('ids') or len(memories['ids']) == 0:
                print("📭 记忆库为空，还没有保存任何个人记忆")
                return

            ids = memories.get('ids', [])
            documents = memories.get('documents', [])
            metadatas = memories.get('metadatas', [])

            print(f"📚 共找到 {len(ids)} 条记忆:\n")

            for i, (mem_id, doc, meta) in enumerate(zip(ids, documents, metadatas), 1):
                print(f"--- 记忆 #{i} ---")
                print(f"🆔 ID: {mem_id}")
                print(f"📝 内容: {doc[:200]}..." if len(doc) > 200 else f"📝 内容: {doc}")
                print(f"📅 元数据: {meta}")
                print()

        except Exception as e:
            print(f"❌ 查看记忆失败: {str(e)}")

    def add_memory(self):
        """手动添加记忆"""
        print("\n" + "=" * 50)
        print("➕ 手动添加记忆")
        print("=" * 50)

        try:
            text = input("请输入要保存的记忆内容: ").strip()

            if not text:
                print("❌ 输入内容不能为空")
                return

            # 添加到记忆库
            self.memory_store.add_texts(
                texts=[text],
                metadatas=[{"source": "manual_input"}]
            )

            print("✅ 记忆添加成功!")

        except Exception as e:
            print(f"❌ 添加记忆失败: {str(e)}")

    def delete_memory(self):
        """删除指定记忆"""
        print("\n" + "=" * 50)
        print("🗑️ 删除指定记忆")
        print("=" * 50)

        try:
            # 先显示所有记忆的 ID
            memories = self.memory_store.get()

            if not memories or not memories.get('ids') or len(memories['ids']) == 0:
                print("📭 记忆库为空，没有可删除的记忆")
                return

            ids = memories.get('ids', [])
            print(f"当前记忆库中有 {len(ids)} 条记忆:")
            for i, mem_id in enumerate(ids, 1):
                print(f"  {i}. {mem_id}")

            memory_id = input("\n请输入要删除的记忆 ID: ").strip()

            if not memory_id:
                print("❌ ID 不能为空")
                return

            # 检查 ID 是否存在
            if memory_id not in ids:
                print(f"❌ 未找到 ID 为 '{memory_id}' 的记忆")
                return

            # 执行删除
            self.memory_store.delete(ids=[memory_id])
            print(f"✅ 记忆 '{memory_id}' 已删除")

        except Exception as e:
            print(f"❌ 删除记忆失败: {str(e)}")

    def clear_all_memories(self):
        """清空所有记忆"""
        print("\n" + "=" * 50)
        print("⚠️ 清空所有记忆")
        print("=" * 50)

        try:
            # 获取所有 ID
            memories = self.memory_store.get()

            if not memories or not memories.get('ids') or len(memories['ids']) == 0:
                print("📭 记忆库已经是空的")
                return

            ids = memories.get('ids', [])
            print(f"⚠️ 即将删除所有 {len(ids)} 条记忆!")
            print("此操作不可恢复，请谨慎操作!")

            confirm = input("\n确认清空所有记忆? (y/n): ").strip().lower()

            if confirm != 'y':
                print("已取消清空操作")
                return

            # 删除所有
            self.memory_store.delete(ids=ids)
            print(f"✅ 已清空所有 {len(ids)} 条记忆")

        except Exception as e:
            print(f"❌ 清空记忆失败: {str(e)}")

    def show_menu(self):
        """显示主菜单"""
        print("\n" + "=" * 50)
        print("🧠 个人记忆库管理工具")
        print("=" * 50)
        print("1. 📋 查看所有记忆")
        print("2. ➕ 手动添加记忆")
        print("3. 🗑️ 删除指定记忆")
        print("4. ⚠️ 清空所有记忆")
        print("5. 🚪 退出程序")
        print("=" * 50)

    def run(self):
        """运行管理工具主循环"""
        if not self.memory_store:
            print("❌ 无法初始化记忆库，程序退出")
            return

        while True:
            self.show_menu()
            choice = input("请选择操作 (1-5): ").strip()

            if choice == '1':
                self.view_all_memories()
            elif choice == '2':
                self.add_memory()
            elif choice == '3':
                self.delete_memory()
            elif choice == '4':
                self.clear_all_memories()
            elif choice == '5':
                print("\n👋 再见!")
                break
            else:
                print("❌ 无效选择，请输入 1-5 之间的数字")

            input("\n按回车键继续...")


def main():
    """主函数"""
    print("\n🚀 启动个人记忆库管理工具...\n")
    manager = MemoryManager()
    manager.run()


if __name__ == "__main__":
    main()
