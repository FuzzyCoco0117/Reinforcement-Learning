import os
import gc

# ========== 关键：在导入 torch 之前设置 GPU ==========
# 设置使用物理 GPU 0 (RTX 5090, 32GB 显存)
selected_gpu = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = selected_gpu

# 设置 CUDA 调试模式以获取更详细的错误信息
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

print("\n" + "=" * 70)
print("GPU 配置")
print("=" * 70)
print(f"设置环境变量: CUDA_VISIBLE_DEVICES = {selected_gpu}")
print(f"选择物理 GPU {selected_gpu} (RTX 5090, 32GB)")
print("=" * 70)

# 现在才导入 torch（在设置 CUDA_VISIBLE_DEVICES 之后）
import torch

import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, BitsAndBytesConfig
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig
import bitsandbytes as bnb
# from google.colab import userdata
import wandb

# ========== GPU 信息显示 ==========
print("\n" + "=" * 70)
print("GPU 设备信息")
print("=" * 70)

if torch.cuda.is_available():
    total_gpus = torch.cuda.device_count()
    print(f"\n程序可见的 GPU 数量: {total_gpus}")
    print("-" * 70)
    for i in range(total_gpus):
        gpu_name = torch.cuda.get_device_name(i)
        gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3  # 转换为 GB
        print(f"  cuda:{i} → 物理 GPU {selected_gpu}: {gpu_name} ({gpu_memory:.1f} GB)")
    print("-" * 70)
    
    # 显式设置当前设备
    torch.cuda.set_device(0)
    current_device = torch.cuda.current_device()
    current_gpu_name = torch.cuda.get_device_name(current_device)
    print(f"\n✓ 当前使用设备: cuda:{current_device}")
    print(f"✓ GPU 名称: {current_gpu_name}")
    print(f"✓ 总显存: {torch.cuda.get_device_properties(current_device).total_memory / 1024**3:.1f} GB")
else:
    print("\n⚠️  警告: CUDA 不可用!")
    print("=" * 70)
    exit(1)

print("=" * 70 + "\n")

# Defined in the secrets tab in Google Colab
hf_token = ""
wb_token = ""
wandb.login(key=wb_token)

model_name = "teknium/OpenHermes-2.5-Mistral-7B"
new_model = "NeuralHermes-2.5-Mistral-7B"

def chatml_format(example):
    # Format system
    if len(example['system']) > 0:
        message = {"role": "system", "content": example['system']}
        system = tokenizer.apply_chat_template([message], tokenize=False)
    else:
        system = ""

    # Format instruction
    message = {"role": "user", "content": example['question']}
    prompt = tokenizer.apply_chat_template([message], tokenize=False, add_generation_prompt=True)

    # Format chosen answer
    chosen = example['chosen'] + "<|im_end|>\n"

    # Format rejected answer
    rejected = example['rejected'] + "<|im_end|>\n"

    return {
        "prompt": system + prompt,
        "chosen": chosen,
        "rejected": rejected,
    }


torch.cuda.empty_cache()
gc.collect()

# Load dataset
dataset = load_dataset("Intel/orca_dpo_pairs")['train']
# 只使用部分数据以节省显存
# dataset = dataset.select(range(min(1000, len(dataset))))
print(f"\n使用数据集大小: {len(dataset)} 条样本\n")

# Save columns
original_columns = dataset.column_names

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

# Format dataset
dataset = dataset.map(
    chatml_format,
    remove_columns=original_columns
)

# Print sample
print(dataset[1])

# LoRA configuration（减小参数以节省显存）
peft_config = LoraConfig(
    r=16,  # 从 16 减到 8
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=['q_proj', 'v_proj']  # 只训练 q_proj 和 v_proj，减少参数量
)

# 清理显存
print("\n加载模型前清理显存...")
torch.cuda.empty_cache()
gc.collect()

# 4-bit 量化配置
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

# Model to fine-tune
print("正在加载模型...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map={'': torch.cuda.current_device()},  # 指定设备映射
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,  # 减少 CPU 内存使用
)
model.config.use_cache = False

print(f"模型加载完成！")
print(f"当前显存使用: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
print(f"显存缓存: {torch.cuda.memory_reserved() / 1024**3:.2f} GB\n")

# Reference model (使用 PEFT 时不需要单独的参考模型)
# DPO 会自动处理参考模型
ref_model = None

# DPO Config (替代 TrainingArguments)
dpo_config = DPOConfig(
    # 训练参数
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},  # 使用更高效的 checkpoint
    learning_rate=5e-5,
    lr_scheduler_type="cosine",
    max_steps=200,
    save_strategy="no",
    logging_steps=1,
    output_dir=new_model,
    optim="paged_adamw_32bit",
    warmup_steps=100,
    fp16=True,  # 使用 fp16 代替 bf16，更稳定
    report_to="wandb",
    remove_unused_columns=False,
    # DPO 特定参数
    beta=0.1,
    max_prompt_length=1024,  # 进一步减小以节省显存
    max_length=1536,  # 进一步减小以节省显存
)

# Create DPO trainer
dpo_trainer = DPOTrainer(
    model=model,
    ref_model=ref_model,
    args=dpo_config,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)

# Fine-tune model with DPO
dpo_trainer.train()

