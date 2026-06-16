# ========== 国内镜像，解决HuggingFace联网问题 ==========
import os
import warnings

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TRANSFORMERS_OFFLINE"] = "0"
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

warnings.filterwarnings("ignore", category=UserWarning)

import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

import pandas as pd
from datasets import load_dataset
from transformers import BertTokenizer, BertForSequenceClassification
from peft import LoraConfig, get_peft_model

# ===================== 全局配置 & 路径 =====================
_printed_device_info = False
DEVICE = None

def setup_device():
    global DEVICE, _printed_device_info
    if not _printed_device_info:
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"运行设备: {DEVICE}")
        if torch.cuda.is_available():
            print(f"GPU 型号: {torch.cuda.get_device_name(0)}")
            print(f"CUDA 版本: {torch.version.cuda}\n")
        _printed_device_info = True
    return DEVICE

# 路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
LOG_DIR = os.path.join(BASE_DIR, "logs")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
PROFILE_DIR = os.path.join(BASE_DIR, "profile")
for p in [DATA_DIR, LOG_DIR, CKPT_DIR, PROFILE_DIR]:
    os.makedirs(p, exist_ok=True)

# 超参数
MAX_SEQ_LEN = 128
VOCAB_SIZE = 30522
EMBED_DIM = 128
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-5
USE_AMP = True

# Bi-LSTM
LSTM_HIDDEN_DIM = 256
LSTM_LAYERS = 2
DROPOUT = 0.2

# Transformer
NUM_HEADS = 8
FFN_DIM = 512
TRANS_LAYERS = 3

# BERT + LoRA
BERT_MODEL_NAME = "bert-base-uncased"
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1

# 损失函数
criterion = nn.CrossEntropyLoss()

# ===================== 数据集加载 =====================
def load_imdb_dataset():
    print("加载 IMDB 情感分析数据集...")
    tokenizer = BertTokenizer.from_pretrained(
        BERT_MODEL_NAME,
        cache_dir=DATA_DIR
    )

    def preprocess_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_SEQ_LEN
        )

    dataset = load_dataset("imdb", cache_dir=DATA_DIR)
    train_ds = dataset["train"].map(preprocess_fn, batched=True)
    val_ds = dataset["test"].map(preprocess_fn, batched=True)

    def to_tensor_ds(ds):
        input_ids = torch.tensor(ds["input_ids"])
        attn_mask = torch.tensor(ds["attention_mask"])
        labels = torch.tensor(ds["label"])
        return TensorDataset(input_ids, attn_mask, labels)

    train_set = to_tensor_ds(train_ds)
    val_set = to_tensor_ds(val_ds)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    print("数据集加载完成\n")
    return train_loader, val_loader

# ===================== 模型定义 =====================
class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, EMBED_DIM, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=EMBED_DIM,
            hidden_size=LSTM_HIDDEN_DIM,
            num_layers=LSTM_LAYERS,
            bidirectional=True,
            batch_first=True,
            dropout=DROPOUT
        )
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(LSTM_HIDDEN_DIM * 2, 2)

    def forward(self, input_ids, attention_mask=None):
        x = self.embedding(input_ids)
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1, :]
        out = self.dropout(out)
        return self.fc(out)

class TransformerSeqModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, EMBED_DIM, padding_idx=0)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=EMBED_DIM,
            nhead=NUM_HEADS,
            dim_feedforward=FFN_DIM,
            dropout=DROPOUT,
            batch_first=True,
            activation="relu"
        )
        self.trans_encoder = nn.TransformerEncoder(encoder_layer, num_layers=TRANS_LAYERS)
        self.fc = nn.Linear(EMBED_DIM, 2)

    def forward(self, input_ids, attention_mask=None):
        x = self.embedding(input_ids)
        trans_out = self.trans_encoder(x)
        pool_out = trans_out.mean(dim=1)
        return self.fc(pool_out)

def build_bert_lora():
    model = BertForSequenceClassification.from_pretrained(
        BERT_MODEL_NAME,
        num_labels=2,
        cache_dir=DATA_DIR
    )
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=["query", "value"],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="SEQ_CLS"
    )
    lora_model = get_peft_model(model, lora_config)
    lora_model.print_trainable_parameters()
    return lora_model

# ===================== 训练工具 =====================
def get_optimizer_scheduler(model):
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=1)
    return optimizer, scheduler

def train_one_epoch(model, loader, optimizer, scaler):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    start_t = time.time()

    for input_ids, attn_mask, labels in loader:
        input_ids = input_ids.to(DEVICE)
        attn_mask = attn_mask.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        if USE_AMP:
            with torch.amp.autocast('cuda'):
                output = model(input_ids, attn_mask)
                logits = output.logits if hasattr(output, 'logits') else output
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            output = model(input_ids, attn_mask)
            logits = output.logits if hasattr(output, 'logits') else output
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    cost_t = time.time() - start_t
    avg_loss = total_loss / len(loader)
    acc = correct / total
    return avg_loss, acc, cost_t

def val_one_epoch(model, loader):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for input_ids, attn_mask, labels in loader:
            input_ids = input_ids.to(DEVICE)
            attn_mask = attn_mask.to(DEVICE)
            labels = labels.to(DEVICE)
            output = model(input_ids, attn_mask)
            logits = output.logits if hasattr(output, 'logits') else output
            loss = criterion(logits, labels)
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    avg_loss = total_loss / len(loader)
    acc = correct / total
    return avg_loss, acc

def save_checkpoint(model_name, epoch, model, optimizer, scheduler, best_val_acc, is_best=False):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_acc': best_val_acc
    }
    last_path = os.path.join(CKPT_DIR, f"{model_name}_last.pth")
    torch.save(checkpoint, last_path)
    if is_best:
        best_path = os.path.join(CKPT_DIR, f"{model_name}_best.pth")
        torch.save(model.state_dict(), best_path)

def load_checkpoint(model_name, model, optimizer, scheduler):
    last_path = os.path.join(CKPT_DIR, f"{model_name}_last.pth")
    if os.path.exists(last_path):
        checkpoint = torch.load(last_path, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint['best_val_acc']
        print(f"已从checkpoint恢复，继续训练从epoch {start_epoch} 开始")
        return start_epoch, best_val_acc
    return 0, 0.0

def train_model(model_name, model, train_loader, val_loader):
    log_path = os.path.join(LOG_DIR, model_name)
    writer = SummaryWriter(log_dir=log_path)
    optimizer, scheduler = get_optimizer_scheduler(model)
    scaler = torch.amp.GradScaler('cuda') if USE_AMP else None
    model = model.to(DEVICE)

    start_epoch, best_val_acc = load_checkpoint(model_name, model, optimizer, scheduler)
    
    print(f"===== 开始训练 {model_name} =====")
    for epoch in range(start_epoch, EPOCHS):
        train_loss, train_acc, train_t = train_one_epoch(model, train_loader, optimizer, scaler)
        val_loss, val_acc = val_one_epoch(model, val_loader)
        scheduler.step()

        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Acc/Train", train_acc, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("Acc/Val", val_acc, epoch)
        writer.add_scalar("Time/Epoch", train_t, epoch)

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
        
        save_checkpoint(model_name, epoch, model, optimizer, scheduler, best_val_acc, is_best)

        print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Time: {train_t:.2f}s | Best Acc: {best_val_acc:.4f}")

    writer.close()
    print(f"{model_name} 训练完成，权重已保存\n")

# ===================== 性能测速 =====================
def profile_performance(model, loader, model_name, use_amp):
    model = model.to(DEVICE)
    model.eval()
    torch.cuda.empty_cache()

    for input_ids, attn_mask, _ in loader:
        input_ids = input_ids.to(DEVICE)
        attn_mask = attn_mask.to(DEVICE)
        if use_amp:
            with torch.amp.autocast('cuda'):
                _ = model(input_ids, attn_mask)
        else:
            _ = model(input_ids, attn_mask)
        break

    mem_start = torch.cuda.memory_allocated(DEVICE)
    start_t = time.time()
    for idx, (input_ids, attn_mask, _) in enumerate(loader):
        if idx >= 10:
            break
        input_ids = input_ids.to(DEVICE)
        attn_mask = attn_mask.to(DEVICE)
        if use_amp:
            with torch.amp.autocast('cuda'):
                _ = model(input_ids, attn_mask)
        else:
            _ = model(input_ids, attn_mask)

    total_t = time.time() - start_t
    mem_end = torch.cuda.memory_allocated(DEVICE)
    avg_ms = (total_t / 10) * 1000
    mem_mb = (mem_end - mem_start) / 1024 / 1024

    return {
        "Model": model_name,
        "Precision": "AMP" if use_amp else "FP32",
        "Avg_Time(ms)": round(avg_ms, 2),
        "GPU_Mem(MB)": round(mem_mb, 2)
    }

def save_profile_table(results):
    df = pd.DataFrame(results)
    csv_path = os.path.join(PROFILE_DIR, "perf_profile.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print("===== RTX4060 性能统计表 =====")
    print(df, "\n")

# ===================== 知识蒸馏 =====================
def save_distill_checkpoint(epoch, student_model, optimizer, best_loss):
    checkpoint = {
        'epoch': epoch,
        'student_model_state_dict': student_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_loss': best_loss
    }
    torch.save(checkpoint, os.path.join(CKPT_DIR, "distill_last.pth"))

def load_distill_checkpoint(student_model, optimizer):
    last_path = os.path.join(CKPT_DIR, "distill_last.pth")
    if os.path.exists(last_path):
        checkpoint = torch.load(last_path, map_location=DEVICE)
        student_model.load_state_dict(checkpoint['student_model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint['best_loss']
        print(f"已从知识蒸馏checkpoint恢复，继续训练从epoch {start_epoch} 开始")
        return start_epoch, best_loss
    return 0, float('inf')

def knowledge_distillation(teacher_model, student_model, train_loader, temp=2.0, alpha=0.7):
    teacher_model.eval()
    student_model.train()
    teacher_model = teacher_model.to(DEVICE)
    student_model = student_model.to(DEVICE)
    ce_loss = nn.CrossEntropyLoss()
    kd_loss = nn.KLDivLoss(log_target=False)
    optimizer = optim.AdamW(student_model.parameters(), lr=1e-4)

    start_epoch, best_loss = load_distill_checkpoint(student_model, optimizer)

    print("===== 开始 BERT -> BiLSTM 知识蒸馏 =====")
    for epoch in range(start_epoch, EPOCHS):
        total_loss = 0.0
        for input_ids, attn_mask, labels in train_loader:
            input_ids = input_ids.to(DEVICE)
            attn_mask = attn_mask.to(DEVICE)
            labels = labels.to(DEVICE)

            with torch.no_grad():
                t_output = teacher_model(input_ids, attn_mask)
                t_logits = t_output.logits if hasattr(t_output, 'logits') else t_output
                soft_label = torch.softmax(t_logits / temp, dim=-1)

            s_output = student_model(input_ids, attn_mask)
            s_logits = s_output.logits if hasattr(s_output, 'logits') else s_output
            hard_loss = ce_loss(s_logits, labels)
            s_soft = torch.softmax(s_logits / temp, dim=-1)
            loss = alpha * hard_loss + (1 - alpha) * kd_loss(s_soft, soft_label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Distill Epoch {epoch+1} | Loss: {avg_loss:.4f}")

        save_distill_checkpoint(epoch, student_model, optimizer, min(best_loss, avg_loss))

    torch.save(student_model.state_dict(), os.path.join(CKPT_DIR, "lstm_distill.pth"))
    print("知识蒸馏完成，蒸馏后LSTM权重已保存\n")

# ===================== 主入口 =====================
def main():
    setup_device()
    train_loader, val_loader = load_imdb_dataset()

    model_lstm = BiLSTM()
    model_trans = TransformerSeqModel()
    model_bert = build_bert_lora()

    train_model("BiLSTM", model_lstm, train_loader, val_loader)
    train_model("Transformer", model_trans, train_loader, val_loader)
    train_model("BERT_LoRA", model_bert, train_loader, val_loader)

    print("===== 执行显存 & 耗时性能测试 =====")
    profile_res = []
    model_list = [("BiLSTM", model_lstm), ("Transformer", model_trans), ("BERT_LoRA", model_bert)]
    for name, model in model_list:
        profile_res.append(profile_performance(model, train_loader, name, use_amp=False))
        profile_res.append(profile_performance(model, train_loader, name, use_amp=True))
    save_profile_table(profile_res)

    student_lstm = BiLSTM()
    knowledge_distillation(model_bert, student_lstm, train_loader)

    print("========== 全部实验执行完毕 ==========")
    print(f"训练日志: {LOG_DIR}")
    print(f"模型权重: {CKPT_DIR}")
    print(f"性能报表: {PROFILE_DIR}")
    print("查看训练曲线命令: tensorboard --logdir=logs")

if __name__ == "__main__":
    main()