import re
import json
import pdfplumber

def extract_text_from_pdf(pdf_path):
    """
    讀取 PDF 檔案並將所有頁面的文字合併成一個完整的字串。
    """
    full_text = ""
    # 精簡的 try-except 僅用來捕捉檔案路徑錯誤或讀取失敗
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text()
                if extracted:
                    full_text += extracted + "\n"
        return full_text
    except Exception as e:
        print(f"讀取 PDF 失敗，請確認檔案是否存在與路徑是否正確: {e}")
        return ""

def parse_insurance_policy(full_text):
    """
    解析旅行平安保險單條款，將文字轉換為帶有 Metadata 的結構化字典列表。
    """
    chunks = []
    
    try:
        # ==========================================
        # 1. 處理主條款 (第 1 條 到 第 20 條)
        # ==========================================
        main_pattern = re.compile(
            r'(第\s*\d+\s*條)\s*\n*（(.*?)）\s*\n*(.*?)(?=(第\s*\d+\s*條\s*\n*（)|(傷害醫療保險給付附加條款)|$)', 
            re.DOTALL
        )
        
        for match in main_pattern.finditer(full_text):
            chunks.append({
                "metadata": {
                    "article_number": match.group(1).replace(" ", ""),
                    "article_title": match.group(2).strip(),
                    "category": "主條款"
                },
                "content": match.group(3).strip()
            })

        # ==========================================
        # 2. 處理附加條款
        # ==========================================
        add_section_match = re.search(r'傷害醫療保險給付附加條款\s*\n*(.*)', full_text, re.DOTALL)
        
        if add_section_match:
            additional_text = add_section_match.group(1)
            add_pattern = re.compile(r'(.*?)\n*(第\s*條)\s*(.*?)(?=(.*?)\n*第\s*條|$)', re.DOTALL)
            
            for match in add_pattern.finditer(additional_text):
                add_title = match.group(1).strip()
                add_content = match.group(3).strip()
                
                if add_title and add_content:
                    chunks.append({
                        "metadata": {
                            "article_number": "附加條款",
                            "article_title": add_title,
                            "category": "附加條款"
                        },
                        "content": add_content
                    })
                    
        return chunks

    except Exception as e:
        print(f"解析文本時發生錯誤: {e}")
        return []

# ==========================================
# 程式執行入口
# ==========================================
if __name__ == "__main__":
    # 將檔名替換為你實際放在資料夾中的 PDF 名稱
    # 請確保這支 .py 檔跟 PDF 放在同一個目錄下，或是提供絕對路徑
    pdf_file_path = "旅行平安保險單示範條款-所有條文-保險相關法規查詢系統.pdf"
    
    print(f"開始讀取檔案: {pdf_file_path} ...")
    raw_text = extract_text_from_pdf(pdf_file_path)
    
    if raw_text:
        print("檔案讀取成功，開始進行結構化分塊 (Chunking)...")
        result_chunks = parse_insurance_policy(raw_text)
        
        print(f"解析完成！共萃取出 {len(result_chunks)} 個獨立的條文區塊。")
        print("\n--- 檢視第一筆資料結構 ---")
        print(json.dumps(result_chunks[0], ensure_ascii=False, indent=2))
        
        # 如果你想把處理好的資料存成 JSON 檔供後續 retriever.py 使用，可以把下面這段取消註解
        # with open("processed_policy.json", "w", encoding="utf-8") as f:
        #     json.dump(result_chunks, f, ensure_ascii=False, indent=2)
        #     print("\n檔案已儲存為 processed_policy.json")
    else:
        print("終止處理：未能取得文本資料。")