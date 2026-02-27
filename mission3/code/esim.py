import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import os
import numpy as np
from collections import Counter
import torch.nn.functional as F

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# 检查 GPU 是否可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class SNLIDataset(Dataset):
    def __init__(self, data_path, vocab=None, max_len=50, is_train=True):
        self.data = []
        self.labels = []
        self.max_len = max_len
        self.label_map = {'entailment': 0, 'neutral': 1, 'contradiction': 2}
        
        print(f"Loading data from {data_path}...")
        # 为了快速演示，如果是训练集，我们只加载前 50000 条数据
        # 如果是验证集，加载前 5000 条
        limit = 50000 if is_train else 5000
        count = 0
        
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if count >= limit:
                    break
                try:
                    example = json.loads(line)
                    label = example['gold_label']
                    if label == '-': # Skip examples with no consensus
                        continue
                    
                    premise = example['sentence1'].lower().split()
                    hypothesis = example['sentence2'].lower().split()
                    
                    self.data.append((premise, hypothesis))
                    self.labels.append(self.label_map[label])
                    count += 1
                except json.JSONDecodeError:
                    continue
                
        if is_train and vocab is None:
            self.vocab = self.build_vocab()
        else:
            self.vocab = vocab
            
    def build_vocab(self, min_freq=2):
        word_counts = Counter()
        for premise, hypothesis in self.data:
            word_counts.update(premise)
            word_counts.update(hypothesis)
            
        vocab = {'<PAD>': 0, '<UNK>': 1}
        for word, count in word_counts.items():
            if count >= min_freq:
                vocab[word] = len(vocab)
        return vocab

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        premise, hypothesis = self.data[idx]
        label = self.labels[idx]
        
        premise_idx = [self.vocab.get(token, self.vocab['<UNK>']) for token in premise]
        hypothesis_idx = [self.vocab.get(token, self.vocab['<UNK>']) for token in hypothesis]
        
        # Pad or truncate
        def pad_or_truncate(indices, max_len):
            if len(indices) < max_len:
                return indices + [self.vocab['<PAD>']] * (max_len - len(indices)), len(indices)
            else:
                return indices[:max_len], max_len
                
        p_idx, p_len = pad_or_truncate(premise_idx, self.max_len)
        h_idx, h_len = pad_or_truncate(hypothesis_idx, self.max_len)
        
        return (torch.tensor(p_idx, dtype=torch.long), torch.tensor(p_len, dtype=torch.long)), \
               (torch.tensor(h_idx, dtype=torch.long), torch.tensor(h_len, dtype=torch.long)), \
               torch.tensor(label, dtype=torch.long)

def load_glove_embeddings(path, vocab, embed_dim=100):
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
            if len(embedding_vector) == embed_dim:
                embedding_matrix[i] = embedding_vector
                hits += 1
            else:
                misses += 1
        else:
            misses += 1
            embedding_matrix[i] = np.random.normal(scale=0.6, size=(embed_dim, ))
            
    print(f"Converted {hits} words ({misses} misses)")
    return torch.tensor(embedding_matrix, dtype=torch.float32)

class ESIM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes, dropout=0.5, pretrained_embeddings=None):
        super(ESIM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            
        self.lstm1 = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.lstm2 = nn.LSTM(hidden_dim * 8, hidden_dim, batch_first=True, bidirectional=True)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 8, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, p, p_len, h, h_len):
        # p, h: [batch_size, seq_len]
        
        # 1. Input Encoding
        p_embed = self.embedding(p)
        h_embed = self.embedding(h)
        p_embed = self.dropout(p_embed)
        h_embed = self.dropout(h_embed)
        
        # Mask creation
        p_mask = (p != 0).float() # [batch_size, p_len]
        h_mask = (h != 0).float() # [batch_size, h_len]
        
        p_enc, _ = self.lstm1(p_embed) # [batch_size, p_len, 2*hidden_dim]
        h_enc, _ = self.lstm1(h_embed) # [batch_size, h_len, 2*hidden_dim]
        
        # 2. Local Inference Modeling (Attention)
        # attention_weights: [batch_size, p_len, h_len]
        attention_weights = torch.bmm(p_enc, h_enc.transpose(1, 2))
        
        # Masking attention weights
        p_mask_expanded = p_mask.unsqueeze(2)
        h_mask_expanded = h_mask.unsqueeze(1)
        
        # Apply mask: set padding positions to -inf before softmax
        attention_weights = attention_weights.masked_fill(h_mask_expanded == 0, -1e9)
        p_attention = F.softmax(attention_weights, dim=2) # Attention over hypothesis for each premise word
        
        attention_weights_t = attention_weights.transpose(1, 2).contiguous()
        attention_weights_t = attention_weights_t.masked_fill(p_mask_expanded.transpose(1, 2) == 0, -1e9)
        h_attention = F.softmax(attention_weights_t, dim=2) # Attention over premise for each hypothesis word
        
        # Weighted sums
        p_tilde = torch.bmm(p_attention, h_enc) # [batch_size, p_len, 2*hidden_dim]
        h_tilde = torch.bmm(h_attention, p_enc) # [batch_size, h_len, 2*hidden_dim]
        
        # 3. Inference Composition
        p_combined = torch.cat([p_enc, p_tilde, p_enc - p_tilde, p_enc * p_tilde], dim=2)
        h_combined = torch.cat([h_enc, h_tilde, h_enc - h_tilde, h_enc * h_tilde], dim=2)
        
        p_combined = self.dropout(p_combined)
        h_combined = self.dropout(h_combined)
        
        p_compose, _ = self.lstm2(p_combined)
        h_compose, _ = self.lstm2(h_combined)
        
        # 4. Pooling and Prediction
        # Apply mask before pooling to ignore padding
        p_compose = p_compose * p_mask.unsqueeze(2)
        h_compose = h_compose * h_mask.unsqueeze(2)
        
        p_avg = torch.sum(p_compose, dim=1) / torch.sum(p_mask, dim=1, keepdim=True).clamp(min=1)
        h_avg = torch.sum(h_compose, dim=1) / torch.sum(h_mask, dim=1, keepdim=True).clamp(min=1)
        
        p_compose_masked = p_compose.clone()
        p_compose_masked[p_mask == 0] = -1e9
        p_max, _ = torch.max(p_compose_masked, dim=1)
        
        h_compose_masked = h_compose.clone()
        h_compose_masked[h_mask == 0] = -1e9
        h_max, _ = torch.max(h_compose_masked, dim=1)
        
        v = torch.cat([p_avg, p_max, h_avg, h_max], dim=1)
        logits = self.fc(v)
        
        return logits

def train(model, iterator, optimizer, criterion):
    model.train()
    epoch_loss = 0
    epoch_acc = 0
    
    for (p, p_len), (h, h_len), label in iterator:
        p, h, label = p.to(device), h.to(device), label.to(device)
        
        optimizer.zero_grad()
        predictions = model(p, p_len, h, h_len)
        loss = criterion(predictions, label)
        acc = (predictions.argmax(1) == label).float().mean()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        
        optimizer.step()
        epoch_loss += loss.item()
        epoch_acc += acc.item()
        
    return epoch_loss / len(iterator), epoch_acc / len(iterator)

def evaluate(model, iterator, criterion):
    model.eval()
    epoch_loss = 0
    epoch_acc = 0
    
    with torch.no_grad():
        for (p, p_len), (h, h_len), label in iterator:
            p, h, label = p.to(device), h.to(device), label.to(device)
            predictions = model(p, p_len, h, h_len)
            loss = criterion(predictions, label)
            acc = (predictions.argmax(1) == label).float().mean()
            epoch_loss += loss.item()
            epoch_acc += acc.item()
            
    return epoch_loss / len(iterator), epoch_acc / len(iterator)

def main():
    # Paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, '..', 'data', 'snli_1.0', 'snli_1.0')
    train_path = os.path.join(data_dir, 'snli_1.0_train.jsonl')
    dev_path = os.path.join(data_dir, 'snli_1.0_dev.jsonl')
    
    # GloVe path (from mission2)
    glove_path = os.path.join(current_dir, '..', '..', 'mission2', 'data', 'glove', 'glove.6B.100d.txt')
    results_dir = os.path.join(current_dir, '..', 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    if not os.path.exists(train_path):
        print(f"Data not found at {train_path}")
        return

    # Load Data
    print("Loading training data...")
    train_dataset = SNLIDataset(train_path, is_train=True)
    vocab = train_dataset.vocab
    print(f"Vocabulary size: {len(vocab)}")
    
    print("Loading dev data...")
    dev_dataset = SNLIDataset(dev_path, vocab=vocab, is_train=False)
    
    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=32)
    
    # Load GloVe
    embed_dim = 100
    pretrained_embeddings = None
    if os.path.exists(glove_path):
        pretrained_embeddings = load_glove_embeddings(glove_path, vocab, embed_dim)
    else:
        print(f"GloVe embeddings not found at {glove_path}. Using random initialization.")
        
    # Model
    hidden_dim = 200 
    num_classes = 3
    model = ESIM(len(vocab), embed_dim, hidden_dim, num_classes, pretrained_embeddings=pretrained_embeddings).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.0004)
    criterion = nn.CrossEntropyLoss()
    
    print("Training ESIM model...")
    results = []
    best_val_acc = 0
    
    for epoch in range(5):
        train_loss, train_acc = train(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, dev_loader, criterion)
        
        result_str = f'Epoch: {epoch+1:02} | Train Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.3f} | Val Acc: {val_acc*100:.2f}%'
        print(result_str)
        results.append(result_str)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(results_dir, 'esim_best.pt'))
            
    # Save results
    with open(os.path.join(results_dir, 'esim_results.txt'), 'w') as f:
        f.write('\n'.join(results))
    print("Training complete.")

if __name__ == '__main__':
    main()
