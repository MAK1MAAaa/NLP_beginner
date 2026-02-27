import numpy as np
import pandas as pd
import os

# 设置随机种子
np.random.seed(42)

def load_data(data_dir):
    """加载数据"""
    train_path = os.path.join(data_dir, 'train.tsv')
    test_path = os.path.join(data_dir, 'test.tsv')
    
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Train file not found: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test file not found: {test_path}")
        
    train_df = pd.read_csv(train_path, sep='\t')
    test_df = pd.read_csv(test_path, sep='\t')
    
    return train_df, test_df

def preprocess_text(text):
    """简单的文本预处理"""
    if isinstance(text, str):
        return text.lower().split()
    return []

def build_vocab(texts, min_freq=5):
    """构建词汇表"""
    word_counts = {}
    for text in texts:
        words = preprocess_text(text)
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
            
    # 筛选出高频词
    frequent_words = [word for word, count in word_counts.items() if count >= min_freq]
    # 构建词汇表，确保索引连续
    vocab = {word: i for i, word in enumerate(frequent_words)}
    return vocab

def text_to_bow(text, vocab):
    """将文本转换为 Bag-of-Words 向量"""
    words = preprocess_text(text)
    vector = np.zeros(len(vocab))
    for word in words:
        if word in vocab:
            vector[vocab[word]] += 1
    return vector

def softmax(z):
    """Softmax 函数"""
    # 减去最大值以提高数值稳定性
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def cross_entropy_loss(y_true, y_pred):
    """交叉熵损失"""
    n_samples = y_true.shape[0]
    # 添加一个小的 epsilon 以防止 log(0)
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    log_p = -np.log(y_pred[range(n_samples), y_true])
    loss = np.sum(log_p) / n_samples
    return loss

def to_one_hot(y, num_classes):
    """将标签转换为 One-Hot 编码"""
    n_samples = y.shape[0]
    one_hot = np.zeros((n_samples, num_classes))
    one_hot[range(n_samples), y] = 1
    return one_hot

def train_softmax_regression(X, y, num_classes, learning_rate=0.1, epochs=100, batch_size=32):
    """训练 Softmax 回归模型"""
    n_samples, n_features = X.shape
    weights = np.zeros((n_features, num_classes))
    bias = np.zeros(num_classes)
    
    for epoch in range(epochs):
        # Shuffle data
        indices = np.arange(n_samples)
        np.random.shuffle(indices)
        X_shuffled = X[indices]
        y_shuffled = y[indices]
        
        for i in range(0, n_samples, batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]
            
            # Forward pass
            scores = np.dot(X_batch, weights) + bias
            probs = softmax(scores)
            
            # Compute gradients
            y_batch_one_hot = to_one_hot(y_batch, num_classes)
            d_scores = probs - y_batch_one_hot
            d_weights = np.dot(X_batch.T, d_scores) / batch_size
            d_bias = np.sum(d_scores, axis=0) / batch_size
            
            # Update parameters
            weights -= learning_rate * d_weights
            bias -= learning_rate * d_bias
            
        # Compute loss on full training set
        scores = np.dot(X, weights) + bias
        probs = softmax(scores)
        loss = cross_entropy_loss(y, probs)
        
        if (epoch + 1) % 1 == 0:
            print(f'Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}')
            
    return weights, bias

def predict(X, weights, bias):
    """预测"""
    scores = np.dot(X, weights) + bias
    probs = softmax(scores)
    return np.argmax(probs, axis=1)

def main():
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 数据目录在上一级的 data 目录
    data_dir = os.path.join(current_dir, '..', 'data')
    
    print(f"Loading data from {data_dir}...")
    try:
        train_df, test_df = load_data(data_dir)
    except FileNotFoundError as e:
        print(e)
        return

    # 划分验证集
    val_df = train_df.sample(frac=0.2, random_state=42)
    train_df = train_df.drop(val_df.index)
    
    print("Building vocabulary...")
    vocab = build_vocab(train_df['Phrase'])
    print(f"Vocabulary size: {len(vocab)}")
    
    print("Extracting features for training set...")
    X_train = np.array([text_to_bow(text, vocab) for text in train_df['Phrase']])
    y_train = train_df['Sentiment'].values
    
    print("Extracting features for validation set...")
    X_val = np.array([text_to_bow(text, vocab) for text in val_df['Phrase']])
    y_val = val_df['Sentiment'].values
    
    num_classes = 5 # Sentiment labels are 0, 1, 2, 3, 4
    
    print("Training model...")
    # 使用较小的 epoch 和 batch size 进行演示
    weights, bias = train_softmax_regression(X_train, y_train, num_classes, learning_rate=0.1, epochs=10, batch_size=64)
    
    print("Evaluating on validation set...")
    y_val_pred = predict(X_val, weights, bias)
    accuracy = np.mean(y_val_pred == y_val)
    print(f"Validation Accuracy: {accuracy:.4f}")
    
    print("Generating submission...")
    print("Extracting features for test set...")
    X_test = np.array([text_to_bow(text, vocab) for text in test_df['Phrase']])
    y_test_pred = predict(X_test, weights, bias)
    submission = pd.DataFrame({'PhraseId': test_df['PhraseId'], 'Sentiment': y_test_pred})
    submission_path = os.path.join(data_dir, 'submission.csv')
    submission.to_csv(submission_path, index=False)
    print(f"Submission saved to {submission_path}")

if __name__ == '__main__':
    main()
