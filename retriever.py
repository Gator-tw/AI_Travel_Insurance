import numpy as np
import jieba
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def initialize_retriever(chunks, model_name='intfloat/multilingual-e5-large'):
    """
    初始化檢索器：在記憶體中建立 BM25 索引與 Embedding 向量庫。
    """
    print(f"正在載入 Embedding 模型: {model_name}...")
    # 使用 try-except 捕捉模型下載或載入失敗的問題
    try:
        embedding_model = SentenceTransformer(model_name)
    except Exception as e:
        print(f"模型載入失敗: {e}")
        return None

    # 1. 建立 Embedding 向量庫 (In-Memory)
    print("正在將條文轉換為向量...")
    # 提取所有文本內容進行向量化
    corpus_texts = [chunk['content'] for chunk in chunks]
    # 將 E5 模型推薦的 query/passage 前綴加入 (如果是用 e5 系列模型的話)
    passage_texts = [f"passage: {text}" for text in corpus_texts]
    embeddings = embedding_model.encode(passage_texts, normalize_embeddings=True)

    # 2. 建立 BM25 索引 (In-Memory)
    print("正在建立 BM25 關鍵字索引...")
    # 使用 jieba 進行中文斷詞
    tokenized_corpus = [list(jieba.cut(text)) for text in corpus_texts]
    bm25_model = BM25Okapi(tokenized_corpus)

    print("檢索器初始化完成！")
    
    # 將所有狀態打包在一個字典回傳，當作我們的 In-Memory DB
    return {
        "chunks": chunks,
        "embedding_model": embedding_model,
        "embeddings": embeddings,
        "bm25_model": bm25_model
    }

def reciprocal_rank_fusion(bm25_ranks, dense_ranks, k=60):
    """
    實作 RRF (Reciprocal Rank Fusion) 演算法。
    """
    rrf_scores = {}
    
    # 處理 BM25 排名
    for rank, doc_idx in enumerate(bm25_ranks):
        rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
        
    # 處理 Dense (Embedding) 排名
    for rank, doc_idx in enumerate(dense_ranks):
        rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
        
    # 根據 RRF 分數排序，回傳 (文件索引, 分數) 的列表
    sorted_indices = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_indices

def retrieve_documents(query, retriever_state, top_k=3):
    """
    執行雙路徑檢索並透過 RRF 融合結果。
    """
    if not retriever_state:
        return []

    chunks = retriever_state["chunks"]
    embedding_model = retriever_state["embedding_model"]
    db_embeddings = retriever_state["embeddings"]
    bm25_model = retriever_state["bm25_model"]

    # 1. BM25 檢索 (Sparse)
    tokenized_query = list(jieba.cut(query))
    bm25_scores = bm25_model.get_scores(tokenized_query)
    # 取得由高到低的分數索引
    bm25_ranks = np.argsort(bm25_scores)[::-1]

    # 2. Embedding 檢索 (Dense)
    # E5 模型要求 query 加上前綴
    query_embedding = embedding_model.encode([f"query: {query}"], normalize_embeddings=True)
    cosine_scores = cosine_similarity(query_embedding, db_embeddings)[0]
    dense_ranks = np.argsort(cosine_scores)[::-1]

    # 3. RRF 融合排序
    rrf_ranked_indices = reciprocal_rank_fusion(bm25_ranks, dense_ranks)

    # 4. 提取前 top_k 個結果
    retrieved_chunks = []
    for doc_idx, score in rrf_ranked_indices[:top_k]:
        retrieved_chunks.append(chunks[doc_idx])
        
    return retrieved_chunks

# ==========================================
# 測試區塊
# ==========================================
if __name__ == "__main__":
    # 模擬從 data_processor.py 傳遞過來的資料
    sample_chunks = [
        {"metadata": {"article_number": "第 5 條", "article_title": "身故保險金的給付"}, "content": "被保險人滿十五足歲前死亡者，其身故保險金變更為喪葬費用保險金。"},
        {"metadata": {"article_number": "第 8 條", "article_title": "除外責任"}, "content": "被保險人因犯罪行為、故意行為致成死亡，本公司不負給付保險金的責任。"},
        {"metadata": {"article_number": "第 9 條", "article_title": "不保事項"}, "content": "被保險人從事機車、自由車競賽致成傷害，本公司不予理賠。"}
    ]
    
    # 測試流程
    state = initialize_retriever(sample_chunks, model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2') # 測試用輕量模型
    
    test_query = "我參加機車比賽受傷會賠嗎？"
    print(f"\n測試問題: {test_query}")
    
    results = retrieve_documents(test_query, state, top_k=1)
    for res in results:
        print(f"檢索結果: {res['metadata']['article_number']} ({res['metadata']['article_title']}) - {res['content']}")