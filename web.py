import os
import warnings
warnings.filterwarnings("ignore")

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import torch
import torch.nn as nn
from flask import Flask, render_template, request, jsonify
from transformers import BertTokenizer
from peft import PeftModel

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
DATA_DIR = os.path.join(BASE_DIR, "data")

MAX_SEQ_LEN = 128
VOCAB_SIZE = 30522
EMBED_DIM = 128
LSTM_HIDDEN_DIM = 256
LSTM_LAYERS = 2
DROPOUT = 0.2
NUM_HEADS = 8
FFN_DIM = 512
TRANS_LAYERS = 3
BERT_MODEL_NAME = "bert-base-uncased"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME, cache_dir=DATA_DIR)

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

model_lstm = BiLSTM().to(DEVICE)
model_trans = TransformerSeqModel().to(DEVICE)

from transformers import BertForSequenceClassification
model_bert = BertForSequenceClassification.from_pretrained(
    BERT_MODEL_NAME,
    num_labels=2,
    cache_dir=DATA_DIR,
    ignore_mismatched_sizes=True
)
try:
    bert_ckpt = torch.load(os.path.join(CKPT_DIR, "BERT_LoRA_best.pth"), map_location=DEVICE)
    model_bert.load_state_dict(bert_ckpt)
except:
    pass
model_bert = model_bert.to(DEVICE)

lstm_ckpt = torch.load(os.path.join(CKPT_DIR, "BiLSTM_best.pth"), map_location=DEVICE)
model_lstm.load_state_dict(lstm_ckpt)

trans_ckpt = torch.load(os.path.join(CKPT_DIR, "Transformer_best.pth"), map_location=DEVICE)
model_trans.load_state_dict(trans_ckpt)

model_lstm.eval()
model_trans.eval()
model_bert.eval()

def predict_single(text, model):
    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_SEQ_LEN,
        return_tensors="pt"
    )
    input_ids = inputs["input_ids"].to(DEVICE)
    attn_mask = inputs["attention_mask"].to(DEVICE)
    
    with torch.no_grad():
        output = model(input_ids, attn_mask)
        logits = output.logits if hasattr(output, 'logits') else output
        probs = torch.softmax(logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        prob = probs[0][pred].item()
    
    return pred, prob

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '')
    selected_models = data.get('models', ['lstm', 'transformer', 'bert'])
    
    results = {}
    
    if 'lstm' in selected_models:
        pred, prob = predict_single(text, model_lstm)
        results['BiLSTM'] = {
            'prediction': '正面' if pred == 1 else '负面',
            'confidence': round(prob * 100, 2),
            'color': '#3B82F6'
        }
    
    if 'transformer' in selected_models:
        pred, prob = predict_single(text, model_trans)
        results['Transformer'] = {
            'prediction': '正面' if pred == 1 else '负面',
            'confidence': round(prob * 100, 2),
            'color': '#10B981'
        }
    
    if 'bert' in selected_models:
        pred, prob = predict_single(text, model_bert)
        results['BERT_LoRA'] = {
            'prediction': '正面' if pred == 1 else '负面',
            'confidence': round(prob * 100, 2),
            'color': '#F59E0B'
        }
    
    return jsonify(results)

@app.route('/performance')
def performance():
    import pandas as pd
    try:
        df = pd.read_csv(os.path.join(BASE_DIR, 'profile', 'perf_profile.csv'), encoding='utf-8-sig')
        perf_data = df.to_dict('records')
    except:
        perf_data = []
    
    return jsonify(perf_data)

@app.route('/device')
def device():
    device_info = {
        'device': str(DEVICE),
        'cuda_available': torch.cuda.is_available(),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'
    }
    return jsonify(device_info)

if __name__ == '__main__':
    if not os.path.exists(os.path.join(BASE_DIR, 'templates')):
        os.makedirs(os.path.join(BASE_DIR, 'templates'))
    
    with open(os.path.join(BASE_DIR, 'templates', 'index.html'), 'w', encoding='utf-8') as f:
        f.write('''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RTX 4060 序列模型对比系统</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); min-height: 100vh; color: #fff; }
        .container { max-width: 1200px; margin: 0 auto; padding: 20px; }
        header { text-align: center; padding: 30px 0; }
        header h1 { font-size: 2.5em; background: linear-gradient(90deg, #3B82F6, #10B981, #F59E0B); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        header p { color: #9CA3AF; margin-top: 10px; }
        .main-content { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
        .card { background: rgba(255,255,255,0.05); border-radius: 16px; padding: 24px; backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,0.1); }
        .card-title { font-size: 1.2em; margin-bottom: 20px; padding-bottom: 10px; border-bottom: 1px solid rgba(255,255,255,0.1); }
        textarea { width: 100%; height: 120px; padding: 15px; border-radius: 10px; background: rgba(0,0,0,0.3); border: 1px solid rgba(255,255,255,0.1); color: #fff; font-size: 14px; resize: none; }
        textarea:focus { outline: none; border-color: #3B82F6; }
        .model-select { display: flex; flex-wrap: wrap; gap: 10px; margin: 20px 0; }
        .model-btn { padding: 10px 20px; border-radius: 25px; border: 2px solid transparent; background: rgba(255,255,255,0.1); color: #fff; cursor: pointer; transition: all 0.3s; }
        .model-btn:hover { background: rgba(255,255,255,0.2); }
        .model-btn.active { border-color: #3B82F6; background: rgba(59, 130, 246, 0.2); }
        .model-btn.lstm.active { border-color: #3B82F6; background: rgba(59, 130, 246, 0.2); }
        .model-btn.transformer.active { border-color: #10B981; background: rgba(16, 185, 129, 0.2); }
        .model-btn.bert.active { border-color: #F59E0B; background: rgba(245, 158, 11, 0.2); }
        .predict-btn { width: 100%; padding: 15px; border-radius: 10px; background: linear-gradient(90deg, #3B82F6, #10B981); border: none; color: #fff; font-size: 16px; cursor: pointer; transition: transform 0.2s; }
        .predict-btn:hover { transform: translateY(-2px); }
        .predict-btn:disabled { opacity: 0.5; cursor: not-allowed; }
        .results { margin-top: 20px; }
        .result-card { background: rgba(0,0,0,0.3); border-radius: 12px; padding: 20px; margin-bottom: 15px; }
        .result-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
        .model-name { font-weight: bold; font-size: 1.1em; }
        .prediction { padding: 8px 16px; border-radius: 20px; font-weight: bold; }
        .prediction.positive { background: rgba(16, 185, 129, 0.2); color: #10B981; }
        .prediction.negative { background: rgba(239, 68, 68, 0.2); color: #EF4444; }
        .confidence-bar { height: 8px; background: rgba(255,255,255,0.1); border-radius: 4px; overflow: hidden; margin-top: 10px; }
        .confidence-fill { height: 100%; border-radius: 4px; transition: width 0.5s; }
        .confidence-text { text-align: right; margin-top: 5px; color: #9CA3AF; font-size: 14px; }
        .perf-table { width: 100%; border-collapse: collapse; margin-top: 20px; }
        .perf-table th, .perf-table td { padding: 12px; text-align: left; border-bottom: 1px solid rgba(255,255,255,0.1); }
        .perf-table th { background: rgba(255,255,255,0.05); }
        .status-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; margin-right: 8px; }
        .status-online { background: #10B981; }
        .status-offline { background: #EF4444; }
        .sample-texts { margin-top: 20px; }
        .sample-btn { padding: 8px 15px; border-radius: 8px; background: rgba(255,255,255,0.1); border: none; color: #fff; cursor: pointer; margin-right: 10px; margin-bottom: 10px; font-size: 13px; }
        .sample-btn:hover { background: rgba(255,255,255,0.2); }
        .system-info { background: rgba(255,255,255,0.05); border-radius: 10px; padding: 15px; margin-top: 20px; }
        .system-info h4 { margin-bottom: 10px; }
        .info-row { display: flex; justify-content: space-between; padding: 5px 0; color: #9CA3AF; }
        .info-label { color: #6B7280; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>RTX 4060 序列模型对比系统</h1>
            <p>BiLSTM vs Transformer vs BERT-LoRA 情感分析实验平台</p>
        </header>
        
        <div class="main-content">
            <div class="card">
                <div class="card-title">
                    <span class="status-dot status-online"></span>
                    模型预测
                </div>
                
                <textarea id="inputText" placeholder="请输入要分析的英文文本...\n\n示例：\nThis movie is absolutely amazing!\nI hate this terrible film.\nThe acting was great but the plot was boring."></textarea>
                
                <div class="sample-texts">
                    <button class="sample-btn" onclick="setSample('positive')">正面示例</button>
                    <button class="sample-btn" onclick="setSample('negative')">负面示例</button>
                    <button class="sample-btn" onclick="setSample('mixed')">混合示例</button>
                </div>
                
                <div class="model-select">
                    <button class="model-btn lstm active" onclick="toggleModel('lstm')">
                        <span style="color:#3B82F6">●</span> BiLSTM
                    </button>
                    <button class="model-btn transformer active" onclick="toggleModel('transformer')">
                        <span style="color:#10B981">●</span> Transformer
                    </button>
                    <button class="model-btn bert active" onclick="toggleModel('bert')">
                        <span style="color:#F59E0B">●</span> BERT-LoRA
                    </button>
                </div>
                
                <button class="predict-btn" onclick="predict()">开始分析</button>
                
                <div id="results" class="results"></div>
            </div>
            
            <div class="card">
                <div class="card-title">性能指标</div>
                <table class="perf-table" id="perfTable">
                    <thead>
                        <tr>
                            <th>模型</th>
                            <th>精度</th>
                            <th>平均耗时(ms)</th>
                            <th>显存占用(MB)</th>
                        </tr>
                    </thead>
                    <tbody>
                    </tbody>
                </table>
                
                <div class="system-info">
                    <h4>系统信息</h4>
                    <div class="info-row">
                        <span class="info-label">运行设备</span>
                        <span id="deviceInfo">加载中...</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">模型状态</span>
                        <span><span class="status-dot status-online"></span> 已加载</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">数据集</span>
                        <span>IMDB 情感分析</span>
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        const selectedModels = new Set(['lstm', 'transformer', 'bert']);
        
        function toggleModel(model) {
            const btn = document.querySelector(`.model-btn.${model}`);
            if (selectedModels.has(model)) {
                selectedModels.delete(model);
                btn.classList.remove('active');
            } else {
                selectedModels.add(model);
                btn.classList.add('active');
            }
        }
        
        function setSample(type) {
            const texts = {
                positive: "This movie is absolutely amazing! The acting was brilliant and the story kept me engaged from start to finish. Highly recommend!",
                negative: "I hate this terrible film. The plot was confusing and the acting was awful. Worst movie I've seen all year.",
                mixed: "The acting was great but the plot was boring. Beautiful cinematography though."
            };
            document.getElementById('inputText').value = texts[type];
        }
        
        async function predict() {
            const text = document.getElementById('inputText').value.trim();
            if (!text) {
                alert('请输入文本');
                return;
            }
            
            const btn = document.querySelector('.predict-btn');
            btn.disabled = true;
            btn.textContent = '分析中...';
            
            const resultsDiv = document.getElementById('results');
            resultsDiv.innerHTML = '<div style="text-align:center;color:#9CA3AF">正在分析...</div>';
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        text: text,
                        models: Array.from(selectedModels)
                    })
                });
                
                const results = await response.json();
                displayResults(results);
            } catch (error) {
                resultsDiv.innerHTML = '<div style="text-align:center;color:#EF4444">分析失败，请重试</div>';
            }
            
            btn.disabled = false;
            btn.textContent = '开始分析';
        }
        
        function displayResults(results) {
            const resultsDiv = document.getElementById('results');
            resultsDiv.innerHTML = '';
            
            const modelColors = {
                'BiLSTM': '#3B82F6',
                'Transformer': '#10B981',
                'BERT_LoRA': '#F59E0B'
            };
            
            Object.entries(results).forEach(([model, data]) => {
                const resultCard = document.createElement('div');
                resultCard.className = 'result-card';
                resultCard.innerHTML = `
                    <div class="result-header">
                        <span class="model-name" style="color:${modelColors[model]}">${model}</span>
                        <span class="prediction ${data.prediction === '正面' ? 'positive' : 'negative'}">
                            ${data.prediction === '正面' ? '😊 正面' : '😞 负面'}
                        </span>
                    </div>
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width:${data.confidence}%;background:${modelColors[model]}"></div>
                    </div>
                    <div class="confidence-text">置信度: ${data.confidence}%</div>
                `;
                resultsDiv.appendChild(resultCard);
            });
        }
        
        async function loadPerformance() {
            try {
                const response = await fetch('/performance');
                const data = await response.json();
                
                const tbody = document.querySelector('#perfTable tbody');
                tbody.innerHTML = '';
                
                data.forEach(row => {
                    const tr = document.createElement('tr');
                    tr.innerHTML = `
                        <td>${row.Model}</td>
                        <td>${row.Precision}</td>
                        <td>${row['Avg_Time(ms)']}</td>
                        <td>${row['GPU_Mem(MB)']}</td>
                    `;
                    tbody.appendChild(tr);
                });
            } catch (error) {
                console.log('无法加载性能数据');
            }
        }
        
        async function loadDeviceInfo() {
            try {
                const response = await fetch('/device');
                const info = await response.json();
                document.getElementById('deviceInfo').textContent = info.device;
            } catch {
                document.getElementById('deviceInfo').textContent = '未知';
            }
        }
        
        loadPerformance();
        loadDeviceInfo();
    </script>
</body>
</html>
        ''')
    
    app.run(debug=True, host='0.0.0.0', port=5000)
