md5_path=r"RAG\md5.text"
collection_name="rag"
persist_directory=r"RAG\chroma_db"
chunk_size=1000
chunk_overlap=100
separators=["\n\n","\n",".","!","?","。","！","？",""]
max_spliter_char_number=100#文本分割的阈值

#
similarity_threshold=2  #检索返回匹配的文章数量
