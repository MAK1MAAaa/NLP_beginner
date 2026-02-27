import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
from collections import Counter

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# 检查 GPU 是否可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=50):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # 简单的分词和索引转换
        if isinstance(text, str):
            tokens = text.lower().split()
        else:
            tokens = []
            
        indices = [self.vocab.get(token, self.vocab.get('<UNK>', 0)) for token in tokens]
        
        # 截断或填充
        if len(indices) < self.max_len:
            indices += [self.vocab.get('<PAD>', 0)] * (self.max_len - len(indices))
        else:
            indices = indices[:self.max_len]
            
        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.long)

def build_vocab(texts, min_freq=2):
    word_counts = Counter()
    for text in texts:
        if isinstance(text, str):
            word_counts.update(text.lower().split())
        
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for word, count in word_counts.items():
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab

def load_glove_embeddings(path, vocab, embed_dim=100):
    """加载 GloVe 预训练向量"""
    print(f"Loading GloVe embeddings from {path}...")
    embeddings_index = {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                coefs = np.asarray(values[1:], dtype='float32')
                embeddings_index[word] = coefs
    except FileNotFoundError:
        print(f"Error: GloVe file not found at {path}")
        return None

    embedding_matrix = np.zeros((len(vocab), embed_dim))
    hits = 0
    misses = 0
    for word, i in vocab.items():
        embedding_vector = embeddings_index.get(word)
        if embedding_vector is not None:
            # 确保维度匹配
            if len(embedding_vector) == embed_dim:
                embedding_matrix[i] = embedding_vector
                hits += 1
            else:
                misses += 1
        else:
            misses += 1
            # 可以选择随机初始化未知词，或者保持为 0
            embedding_matrix[i] = np.random.normal(scale=0.6, size=(embed_dim, ))
            
    print(f"Converted {hits} words ({misses} misses)")
    return torch.tensor(embedding_matrix, dtype=torch.float32)

class CNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes, kernel_sizes=[3, 4, 5], num_filters=100, dropout=0.5, pretrained_embeddings=None):
        super(CNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            # 可以选择冻结 embedding 层
            # self.embedding.weight.requires_grad = False
            
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, embed_dim)) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(len(kernel_sizes) * num_filters, num_classes)

    def forward(self, x):
        # x: [batch_size, seq_len]
        x = self.embedding(x) # [batch_size, seq_len, embed_dim]
        x = x.unsqueeze(1) # [batch_size, 1, seq_len, embed_dim]
        
        x = [torch.relu(conv(x)).squeeze(3) for conv in self.convs] # [batch_size, num_filters, seq_len - k + 1]
        x = [torch.max_pool1d(i, i.size(2)).squeeze(2) for i in x] # [batch_size, num_filters]
        
        x = torch.cat(x, 1)
        x = self.dropout(x)
        return self.fc(x)

class RNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, num_layers=1, bidirectional=True, dropout=0.5, pretrained_embeddings=None):
        super(RNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, 
                            bidirectional=bidirectional, batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch_size, seq_len]
        embedded = self.embedding(x)
        # output: [batch_size, seq_len, hidden_dim * num_directions]
        # hidden: [num_layers * num_directions, batch_size, hidden_dim]
        output, (hidden, cell) = self.lstm(embedded)
        
        # 使用最后一个时间步的隐藏状态
        if self.lstm.bidirectional:
            hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        else:
            hidden = hidden[-1,:,:]
            
        return self.fc(self.dropout(hidden))

def train(model, iterator, optimizer, criterion):
    model.train()
    epoch_loss = 0
    epoch_acc = 0
    
    for text, label in iterator:
        text, label = text.to(device), label.to(device)
        optimizer.zero_grad()
        predictions = model(text)
        loss = criterion(predictions, label)
        acc = (predictions.argmax(1) == label).float().mean()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        epoch_acc += acc.item()
        
    return epoch_loss / len(iterator), epoch_acc / len(iterator)

def evaluate(model, iterator, criterion):
    model.eval()
    epoch_loss = 0
    epoch_acc = 0
    
    with torch.no_grad():
        for text, label in iterator:
            text, label = text.to(device), label.to(device)
            predictions = model(text)
            loss = criterion(predictions, label)
            acc = (predictions.argmax(1) == label).float().mean()
            epoch_loss += loss.item()
            epoch_acc += acc.item()
            
    return epoch_loss / len(iterator), epoch_acc / len(iterator)

def run_experiment(model_type, train_loader, val_loader, vocab_size, embed_dim, num_classes, hidden_dim, pretrained_embeddings, results_dir):
    print(f"\nInitializing {model_type} model...")
    if model_type == 'CNN':
        model = CNN(vocab_size, embed_dim, num_classes, pretrained_embeddings=pretrained_embeddings).to(device)
    elif model_type == 'RNN':
        model = RNN(vocab_size, embed_dim, hidden_dim, num_classes, pretrained_embeddings=pretrained_embeddings).to(device)
    
    print(f"Training {model_type} model on {device}...")
    optimizer = optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss()
    
    results = []
    for epoch in range(5): # 减少 epoch 以快速演示
        train_loss, train_acc = train(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        epoch_result = f'Epoch: {epoch+1:02} | Train Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.3f} | Val Acc: {val_acc*100:.2f}%'
        print(epoch_result)
        results.append(epoch_result)
        
    # 保存结果
    results_path = os.path.join(results_dir, f'{model_type}_results.txt')
    with open(results_path, 'w') as f:
        f.write('\n'.join(results))
    print(f"Results saved to {results_path}")

def main():
    # 数据路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, '..', '..', 'mission1', 'data')
    train_path = os.path.join(data_dir, 'train.tsv')
    
    # GloVe 路径
    glove_path = os.path.join(current_dir, '..', 'data', 'glove', 'glove.6B.100d.txt')
    
    # 结果保存路径
    results_dir = os.path.join(current_dir, '..', 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    if not os.path.exists(train_path):
        print(f"Data not found at {train_path}")
        return

    # 加载数据
    print(f"Loading data from {train_path}...")
    train_df = pd.read_csv(train_path, sep='\t')
    # 简单划分验证集
    val_df = train_df.sample(frac=0.2, random_state=42)
    train_df = train_df.drop(val_df.index)
    
    # 构建词汇表
    print("Building vocabulary...")
    vocab = build_vocab(train_df['Phrase'])
    print(f"Vocabulary size: {len(vocab)}")
    
    # 加载 GloVe 向量
    embed_dim = 100
    pretrained_embeddings = None
    if os.path.exists(glove_path):
        pretrained_embeddings = load_glove_embeddings(glove_path, vocab, embed_dim)
    else:
        print(f"GloVe embeddings not found at {glove_path}. Using random initialization.")
    
    # 创建 Dataset 和 DataLoader
    train_dataset = TextDataset(train_df['Phrase'].values, train_df['Sentiment'].values, vocab)
    val_dataset = TextDataset(val_df['Phrase'].values, val_df['Sentiment'].values, vocab)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64)
    
    # 模型参数
    vocab_size = len(vocab)
    num_classes = 5
    hidden_dim = 256
    
    # 运行 CNN 实验
    run_experiment('CNN', train_loader, val_loader, vocab_size, embed_dim, num_classes, hidden_dim, pretrained_embeddings, results_dir)
    
    # 运行 RNN 实验
    run_experiment('RNN', train_loader, val_loader, vocab_size, embed_dim, num_classes, hidden_dim, pretrained_embeddings, results_dir)

if __name__ == '__main__':
    main()
