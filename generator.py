import torch
import traceback
from transformers import AutoTokenizer, AutoModelForCausalLM

def initialize_generator(model_name="google/gemma-3-4b-it"):
    print(f"[系統] 準備載入模型 {model_name}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="cuda",
            dtype=torch.bfloat16,
            attn_implementation="sdpa"
        )
        print("[系統] 生成模型載入完成。")
        return {"tokenizer": tokenizer, "model": model}
        
    except Exception as e:
        print(f"[錯誤] 模型載入失敗: {e}")
        return None

def generate_insurance_response(user_query, retrieved_chunks, generator_state):
    if not generator_state:
        return "無法生成回答：模型未成功載入。"

    tokenizer = generator_state["tokenizer"]
    model = generator_state["model"]

    context_text = ""
    for idx, chunk in enumerate(retrieved_chunks, 1):
        metadata = chunk['metadata']
        context_text += f"\n[參考條文 {idx}] {metadata['article_number']} ({metadata['article_title']})\n內容：{chunk['content']}\n"

    # 這裡的 Prompt 是給 AI 看的，保留「專員」的設定讓它扮演好角色
    prompt = f"""你是一位專業嚴謹的 AI 旅平險專員。
請根據以下【保險契約條款參考資料】來回答客戶的問題。

【保險契約條款參考資料】：
{context_text}

【回答最高指導原則】：
1. 邏輯推理：請一步步思考事故是否符合理賠範圍、是否有時間限制，以及是否觸發除外責任。
2. 正確性優先：絕不可瞎掰或產生幻覺。如果提供的條款不足以回答，請直接說明「根據現有條款資訊不足以判斷」。
3. 強制溯源：你必須在回答的結論後方，明確標註資料來源。格式為：「根據本契約 OOO (條文標題) 之約定...」。

客戶提問：{user_query}
"""

    messages = [{"role": "user", "content": prompt}]

    try:
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=400,
            temperature=0.2,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

        input_length = inputs['input_ids'].shape[-1]
        response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
        return response.strip()
        
    except Exception as e:
        print("\n" + "="*40)
        print("[錯誤] 捕捉到詳細錯誤訊息:")
        traceback.print_exc()
        print("="*40 + "\n")
        return "系統發生錯誤，無法生成回答。"