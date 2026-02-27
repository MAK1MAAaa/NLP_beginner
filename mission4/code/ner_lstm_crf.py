import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
import numpy as np
from collections import Counter
import time

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# 检查 GPU 是否可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class CRF(nn.Module):
    def __init__(self, num_tags, batch_first=True):
        super(CRF, self).__init__()
        self.num_tags = num_tags
        self.batch_first = batch_first
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def _compute_score(self, emissions, tags, mask):
        # emissions: (seq_length, batch_size, num_tags)
        # tags: (seq_length, batch_size)
        # mask: (seq_length, batch_size)
        seq_length, batch_size = tags.shape
        mask = mask.float()

        # Start transition score and first emission score
        score = self.start_transitions[tags[0]]
        score += emissions[0, torch.arange(batch_size), tags[0]]

        for i in range(1, seq_length):
            # Transition score from previous tag to current tag
            score += self.transitions[tags[i - 1], tags[i]] * mask[i]
            # Emission score for current tag
            score += emissions[i, torch.arange(batch_size), tags[i]] * mask[i]

        # End transition score
        # Find the last valid tag for each sequence in the batch
        last_tags = tags[mask.sum(dim=0).long() - 1, torch.arange(batch_size)]
        score += self.end_transitions[last_tags]
        return score

    def _compute_log_partition(self, emissions, mask):
        # emissions: (seq_length, batch_size, num_tags)
        # mask: (seq_length, batch_size)
        seq_length, batch_size, num_tags = emissions.shape

        # Start transition score and first emission score
        alphas = self.start_transitions.view(1, num_tags) + emissions[0]

        for i in range(1, seq_length):
            # (batch_size, num_tags, 1) + (1, num_tags, num_tags) + (batch_size, 1, num_tags)
            # -> (batch_size, num_tags, num_tags)
            e_scores = emissions[i].unsqueeze(1)
            t_scores = self.transitions.unsqueeze(0)
            a_scores = alphas.unsqueeze(2)
            
            scores = e_scores + t_scores + a_scores
            new_alphas = torch.logsumexp(scores, dim=1)
            
            # Use mask to only update non-padding positions
            mask_i = mask[i].unsqueeze(1)
            alphas = mask_i * new_alphas + (1 - mask_i) * alphas

        # End transition score
        alphas += self.end_transitions.view(1, num_tags)
        return torch.logsumexp(alphas, dim=1)

    def forward(self, emissions, tags, mask=None):
        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            tags = tags.transpose(0, 1)
            if mask is not None:
                mask = mask.transpose(0, 1)
        
        if mask is None:
            mask = torch.ones(emissions.shape[:2], dtype=torch.uint8, device=emissions.device)

        log_partition = self._compute_log_partition(emissions, mask)
        score = self._compute_score(emissions, tags, mask)
        return (log_partition - score).mean() # Return average NLL

    def decode(self, emissions, mask=None):
        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            if mask is not None:
                mask = mask.transpose(0, 1)
        
        if mask is None:
            mask = torch.ones(emissions.shape[:2], dtype=torch.uint8, device=emissions.device)

        seq_length, batch_size, num_tags = emissions.shape
        
        # Viterbi algorithm
        alphas = self.start_transitions.view(1, num_tags) + emissions[0]
        history = []

        for i in range(1, seq_length):
            e_scores = emissions[i].unsqueeze(1)
            t_scores = self.transitions.unsqueeze(0)
            a_scores = alphas.unsqueeze(2)
            
            scores = e_scores + t_scores + a_scores
            max_scores, indices = torch.max(scores, dim=1)
            
            mask_i = mask[i].unsqueeze(1)
            alphas = mask_i * max_scores + (1 - mask_i) * alphas
            history.append(indices)

        alphas += self.end_transitions.view(1, num_tags)
        _, best_last_tags = torch.max(alphas, dim=1)
        
        best_paths = [best_last_tags]
        for i in reversed(range(len(history))):
            best_last_tags = torch.gather(history[i], 1, best_last_tags.unsqueeze(1)).squeeze(1)
            best_paths.append(best_last_tags)
            
        best_paths.reverse()
        return torch.stack(best_paths).transpose(0, 1)

class CoNLLDataset(Dataset):
    def __init__(self, data_path, vocab=None, tag_map=None, max_len=50):
        self.sentences = []
        self.tags = []
        self.max_len = max_len
        
        print(f"Loading data from {data_path}...")
        with open(data_path, 'r', encoding='utf-8') as f:
            sentence, tag_seq = [], []
            for line in f:
                line = line.strip()
                if not line:
                    if sentence:
                        self.sentences.append(sentence)
                        self.tags.append(tag_seq)
                        sentence, tag_seq = [], []
                else:
                    parts = line.split()
                    sentence.append(parts[0].lower())
                    tag_seq.append(parts[-1])
            if sentence:
                self.sentences.append(sentence)
                self.tags.append(tag_seq)
                
        if vocab is None:
            word_counts = Counter()
            for s in self.sentences: word_counts.update(s)
            self.vocab = {'<PAD>': 0, '<UNK>': 1}
            for w, c in word_counts.items():
                if c >= 1: self.vocab[w] = len(self.vocab)
        else:
            self.vocab = vocab
            
        if tag_map is None:
            unique_tags = set()
            for t in self.tags: unique_tags.update(t)
            self.tag_map = {'<PAD>': 0}
            for t in sorted(list(unique_tags)): self.tag_map[t] = len(self.tag_map)
        else:
            self.tag_map = tag_map
            
    def __len__(self): return len(self.sentences)

    def __getitem__(self, idx):
        s, t = self.sentences[idx], self.tags[idx]
        w_idx = [self.vocab.get(w, self.vocab['<UNK>']) for w in s][:self.max_len]
        t_idx = [self.tag_map[tag] for tag in t][:self.max_len]
        mask = [1] * len(w_idx)
        
        pad_len = self.max_len - len(w_idx)
        w_idx += [self.vocab['<PAD>']] * pad_len
        t_idx += [self.tag_map['<PAD>']] * pad_len
        mask += [0] * pad_len
        
        return torch.tensor(w_idx), torch.tensor(t_idx), torch.tensor(mask, dtype=torch.uint8)

def load_glove_embeddings(path, vocab, embed_dim=100):
    print(f"Loading GloVe from {path}...")
    embeddings_index = {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                values = line.split()
                embeddings_index[values[0]] = np.asarray(values[1:], dtype='float32')
    except: return None

    matrix = np.random.normal(scale=0.6, size=(len(vocab), embed_dim))
    hits = 0
    for word, i in vocab.items():
        vec = embeddings_index.get(word)
        if vec is not None and len(vec) == embed_dim:
            matrix[i] = vec
            hits += 1
    print(f"Loaded {hits} vectors")
    return torch.tensor(matrix, dtype=torch.float32)

class BiLSTM_CRF(nn.Module):
    def __init__(self, vocab_size, tag_map, embed_dim, hidden_dim, pretrained_embeddings=None):
        super(BiLSTM_CRF, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_embeddings is not None: self.embed.weight.data.copy_(pretrained_embeddings)
        self.lstm = nn.LSTM(embed_dim, hidden_dim // 2, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim, len(tag_map))
        self.crf = CRF(len(tag_map), batch_first=True)

    def forward(self, x, y, mask):
        emissions = self.fc(self.lstm(self.embed(x))[0])
        return self.crf(emissions, y, mask)

    def decode(self, x, mask):
        emissions = self.fc(self.lstm(self.embed(x))[0])
        return self.crf.decode(emissions, mask)

def train_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0
    for x, y, m in loader:
        x, y, m = x.to(device), y.to(device), m.to(device)
        optimizer.zero_grad()
        loss = model(x, y, m)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader, tag_map):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y, m in loader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            preds = model.decode(x, m)
            for i in range(y.size(0)):
                for j in range(y.size(1)):
                    if m[i][j]:
                        if preds[i][j] == y[i][j]: correct += 1
                        total += 1
    return correct / total if total > 0 else 0

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, '..', 'data', 'conll2003')
    glove_path = os.path.join(current_dir, '..', '..', 'mission2', 'data', 'glove', 'glove.6B.100d.txt')
    
    train_ds = CoNLLDataset(os.path.join(data_dir, 'train.txt'))
    valid_ds = CoNLLDataset(os.path.join(data_dir, 'valid.txt'), vocab=train_ds.vocab, tag_map=train_ds.tag_map)
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=32)
    
    pretrained = load_glove_embeddings(glove_path, train_ds.vocab)
    model = BiLSTM_CRF(len(train_ds.vocab), train_ds.tag_map, 100, 256, pretrained).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    results = []
    for epoch in range(5):
        start = time.time()
        loss = train_epoch(model, train_loader, optimizer)
        acc = evaluate(model, valid_loader, train_ds.tag_map)
        res = f'Epoch: {epoch+1:02} | Time: {time.time()-start:.2f}s | Loss: {loss:.3f} | Val Acc: {acc*100:.2f}%'
        print(res)
        results.append(res)
        
    res_path = os.path.join(current_dir, '..', 'results', 'ner_results.txt')
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(res_path, 'w') as f: f.write('\n'.join(results))

if __name__ == '__main__':
    main()
