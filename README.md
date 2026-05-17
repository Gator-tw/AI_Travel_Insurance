# AI 旅平險專員 (AI Insurance Agent)

本專案為「生成式 AI 期末分組報告」，旨在建立結合 RAG (Retrieval-Augmented Generation) 技術的文件檢索系統。本系統旨在解決傳統大型語言模型 (LLM) 處理保險合約時容易產生知識過時與幻覺 (Hallucination) 的缺點，並提供具備強制溯源 (Citation) 能力的專業理賠解答。

## 1. 系統環境與 AI 工具鏈紀錄

本專案於本地端 (Local) 進行開發與部署，確保保險合約等機密文件的資料私有化與準確性。

* 硬體環境: NVIDIA RTX 5070 (支援 bfloat16 與 SDPA 硬體加速)
* 開發環境: Windows 11 / Conda / Python 3.x
* AI 工具鏈與任務分配:
* 文件解析 (Parsing): 使用 pdfplumber 搭配正規表達式 (Regex) 進行結構化分塊。
* 關鍵字檢索 (Sparse): 使用 jieba 搭配 rank_bm25 建立記憶體索引 (In-Memory Index)。
* 語意向量 (Dense): 使用 sentence-transformers (模型: intfloat/multilingual-e5-large)。
* 混合排序 (Fusion): 實作 RRF (Reciprocal Rank Fusion) 演算法。
* 本地端生成模型 (LLM): 使用 Hugging Face transformers 搭配 Google Gemma-3-4b-it。



## 2. 安裝與執行須知

### 2.1 安裝相依套件

請於虛擬環境中執行以下指令安裝所需套件 (針對 RTX 5070 需安裝支援 CUDA 12.4 或以上之 PyTorch 預覽版):

```bash
pip install --pre torch torchvision torchaudio accelerate --index-url https://download.pytorch.org/whl/nightly/cu124
pip install pdfplumber jieba rank_bm25 sentence-transformers scikit-learn numpy

```

### 2.2 Hugging Face 授權設定

本專案使用受限制模型 google/gemma-3-4b-it，執行前需完成環境驗證:

1. 於 Hugging Face 網站同意 Gemma 3 使用條款並取得 Access Token。
2. 於終端機執行登入指令:

```bash
hf auth login

```

### 2.3 執行主程式

確保 `旅行平安保險單示範條款-所有條文-保險相關法規查詢系統.pdf` 與程式碼位於同目錄下，執行:

```bash
python main.py

```

## 3. 系統完整設計流程

* 資料收集與清洗 (Data Parsing & Chunking): 捨棄傳統固定字數切割，採用 Regex 將保險合約依「第 X 條」進行結構化分塊，完整保留多層條件邏輯，並注入 Metadata 標籤。
* 混合檢索 (Hybrid Search): 結合 Embedding 語意搜尋與 BM25 關鍵字檢索，並透過 RRF 演算法融合排序，精準解析如「出發」與「回程」等語意歧義問題。
* 推論生成 (Inference): 透過 System Prompt 規範 AI 進行邏輯推理 (涵蓋條件、年齡、除外責任判斷)，並強制於結論處生成如「根據本契約第 X 條約定...」之引用標註 (Citation)，確保正確性優先。