import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
import numpy as np
import math
import time

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# 检查 GPU 是否可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class PoetryDataset(Dataset):
    def __init__(self, data_path, seq_len=64):
        self.seq_len = seq_len
        
        print(f"Loading data from {data_path}...")
        with open(data_path, 'r', encoding='utf-8') as f:
            text = f.read()
            
        # 简单的预处理：去除多余的空白字符
        text = "".join(text.split())
        self.text = text
        
        # 构建词汇表
        chars = sorted(list(set(text)))
        self.char_to_idx = {char: i for i, char in enumerate(chars)}
        self.idx_to_char = {i: char for i, char in enumerate(chars)}
        self.vocab_size = len(chars)
        
        # 将文本转换为索引序列
        self.data = [self.char_to_idx[char] for char in text]
        
    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        # 输入序列 X: [idx, idx + seq_len]
        # 目标序列 Y: [idx + 1, idx + seq_len + 1]
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + 1 : idx + self.seq_len + 1]
        
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

class CharRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=2, dropout=0.5, rnn_type='LSTM'):
        super(CharRNN, self).__init__()
        self.rnn_type = rnn_type
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        if rnn_type == 'LSTM':
            self.rnn = nn.LSTM(embed_dim, hidden_dim, num_layers, dropout=dropout, batch_first=True)
        else:
            self.rnn = nn.GRU(embed_dim, hidden_dim, num_layers, dropout=dropout, batch_first=True)
            
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden=None):
        # x: [batch_size, seq_len]
        embeds = self.dropout(self.embedding(x))
        
        # out: [batch_size, seq_len, hidden_dim]
        out, hidden = self.rnn(embeds, hidden)
        
        # out: [batch_size * seq_len, hidden_dim]
        out = out.reshape(-1, self.hidden_dim)
        
        # logits: [batch_size * seq_len, vocab_size]
        logits = self.fc(self.dropout(out))
        
        return logits, hidden

def train(model, loader, optimizer, criterion, clip=5.0):
    model.train()
    total_loss = 0
    
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        
        # 初始隐藏状态设为 None
        logits, _ = model(x)
        
        # y: [batch_size, seq_len] -> [batch_size * seq_len]
        loss = criterion(logits, y.view(-1))
        loss.backward()
        
        # 梯度裁剪
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        
        optimizer.step()
        total_loss += loss.item()
        
    return total_loss / len(loader)

def generate_poetry(model, dataset, start_str='山', length=50, temperature=1.0):
    model.eval()
    chars = [c for c in start_str]
    input_idx = torch.tensor([[dataset.char_to_idx[c] for c in chars]], dtype=torch.long).to(device)
    
    hidden = None
    
    with torch.no_grad():
        for _ in range(length):
            logits, hidden = model(input_idx, hidden)
            
            # 只取最后一个字符的预测结果
            # logits 形状是 [seq_len, vocab_size]
            last_logits = logits[-1] / temperature
            probs = torch.softmax(last_logits, dim=0)
            
            # 采样下一个字符
            next_idx = torch.multinomial(probs, 1).item()
            
            chars.append(dataset.idx_to_char[next_idx])
            input_idx = torch.tensor([[next_idx]], dtype=torch.long).to(device)
            
    return "".join(chars)

def main():
    # 路径设置
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, '..', 'data', 'poetryFromTang.txt')
    results_dir = os.path.join(current_dir, '..', 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    if not os.path.exists(data_path):
        print(f"Data not found at {data_path}")
        return

    # 加载数据
    seq_len = 64
    dataset = PoetryDataset(data_path, seq_len=seq_len)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    # 模型参数
    vocab_size = dataset.vocab_size
    embed_dim = 256
    hidden_dim = 512
    num_layers = 2
    rnn_type = 'LSTM' # 可选 'GRU'
    
    print(f"Vocabulary size: {vocab_size}")
    print(f"Initializing {rnn_type} Language Model...")
    
    model = CharRNN(vocab_size, embed_dim, hidden_dim, num_layers, rnn_type=rnn_type).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    print(f"Training {rnn_type} LM on {device}...")
    results = []
    
    for epoch in range(10):
        start_time = time.time()
        avg_loss = train(model, loader, optimizer, criterion)
        
        # 计算困惑度 Perplexity
        perplexity = math.exp(avg_loss)
        
        duration = time.time() - start_time
        result_str = f'Epoch: {epoch+1:02} | Time: {duration:.2f}s | Loss: {avg_loss:.3f} | Perplexity: {perplexity:.3f}'
        print(result_str)
        results.append(result_str)
        
        # 每个 epoch 结束后生成一段诗歌看看效果
        if (epoch + 1) % 2 == 0:
            try:
                generated = generate_poetry(model, dataset, start_str='春', length=30)
                print(f"Generated: {generated}")
            except Exception as e:
                print(f"Generation failed: {e}")
            
    # 保存结果
    with open(os.path.join(results_dir, 'poetry_results.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(results))
        
    # 保存模型
    torch.save(model.state_dict(), os.path.join(results_dir, 'poetry_model.pt'))
    print("Training complete.")

if __name__ == '__main__':
    main()
