import logging
from data_processor import extract_text_from_pdf, parse_insurance_policy
from retriever import initialize_retriever, retrieve_documents
from generator import initialize_generator, generate_insurance_response

# 隱藏 pdfminer 解析字體時產生的無害警告
logging.getLogger("pdfminer").setLevel(logging.ERROR)

def main():
    # ==========================================
    # 步驟 一：讀取並解析旅平險條款 PDF
    # ==========================================
    pdf_file_path = "旅行平安保險單示範條款-所有條文-保險相關法規查詢系統.pdf"
    print(f"[系統] 開始讀取保險條款 PDF: {pdf_file_path}")
    
    raw_text = extract_text_from_pdf(pdf_file_path)
    if not raw_text:
        print("[錯誤] 未能成功讀取 PDF 文本，請檢查檔案路徑與檔名。")
        return

    print("[系統] PDF 讀取成功，開始執行結構化分塊 (Structural Chunking)...")
    chunks = parse_insurance_policy(raw_text)
    if not chunks:
        print("[錯誤] 條文解析失敗，未萃取出任何 Chunk。")
        return
    print(f"[系統] 結構化分塊完成，共萃取出 {len(chunks)} 個條文區塊。")

    # ==========================================
    # 步驟 二：初始化 In-Memory 檢索大腦
    # ==========================================
    print("\n[系統] 初始化檢索器 (載入 Embedding 模型與建立 BM25 索引)...")
    retriever_state = initialize_retriever(chunks, model_name='intfloat/multilingual-e5-large')
    if not retriever_state:
        print("[錯誤] 檢索器初始化失敗。")
        return

    # ==========================================
    # 步驟 三：載入本地端生成模型
    # ==========================================
    print("\n[系統] 載入本地生成模型 (Gemma-3-4b-it)...")
    generator_state = initialize_generator(model_name="google/gemma-3-4b-it")
    if not generator_state:
        print("[錯誤] 生成模型載入失敗，請確認環境設定與授權。")
        return

    # ==========================================
    # 步驟 四：執行測試問題
    # ==========================================
    print("\n[系統] 建置完成，進入測試情境...")
    
    test_queries = [
        "我上週末參加業餘機車競賽摔傷，實支實付醫療險會理賠嗎？",
        "如果被保險人不幸因意外車禍受傷，但過了 200 天才因為該傷勢過世，這樣還能領身故保險金嗎？",
        "我幫我 12 歲的小孩投保旅平險，他在出國期間不幸發生意外身故，保險金會怎麼給付？"
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*15} 測試情境 {i} {'='*15}")
        print(f"提問: {query}")
        
        print("[檢索] 執行混合檢索 (BM25 + Embedding) 與 RRF 融合...")
        retrieved_results = retrieve_documents(query, retriever_state, top_k=2)
        
        print("[檢索] 命中條文:")
        for idx, res in enumerate(retrieved_results, 1):
            meta = res["metadata"]
            print(f"  [{idx}] {meta['category']} - {meta['article_number']} ({meta['article_title']})")
        
        print("\n[生成] 本地端 Gemma 思考中...")
        final_answer = generate_insurance_response(query, retrieved_results, generator_state)
        
        print(f"\n[輸出] 最終回答:\n{final_answer}")
        print("-" * 60)

if __name__ == "__main__":
    main()