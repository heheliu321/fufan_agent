import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = os.environ.get("MODEL_ID", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
# modelscope download 默认落在 models/<org>/<model>
LOCAL_DIR = Path(os.environ.get("MODEL_DIR", "./models/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")).resolve()

model_name_or_path: str = str(LOCAL_DIR) if LOCAL_DIR.exists() else MODEL_ID

device = "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float16 if device == "mps" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name_or_path,
    dtype=dtype,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
).to(device)
model.eval()

prompt = "你好，好久不见，请介绍下你自己。"
messages = [
    {"role": "system", "content": "你是一名助人为乐的助手。"},
    {"role": "user", "content": prompt},
]

if hasattr(tokenizer, "apply_chat_template"):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
else:
    text = f"{messages[0]['content']}\n\n用户：{prompt}\n助手："

model_inputs = tokenizer([text], return_tensors="pt").to(device)

generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=512,
    do_sample=True,
    temperature=0.7,
)

generated_ids = [
    output_ids[len(input_ids) :] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(response)