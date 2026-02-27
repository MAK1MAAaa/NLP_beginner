### 任务二：基于深度学习的文本分类

熟悉Pytorch，用Pytorch重写《任务一》，实现CNN、RNN的文本分类；

1. 参考

   1. https://pytorch.org/
   2. Convolutional Neural Networks for Sentence Classification <https://arxiv.org/abs/1408.5882>
   3. <https://machinelearningmastery.com/sequence-classification-lstm-recurrent-neural-networks-python-keras/>
2. word embedding 的方式初始化
3. 随机embedding的初始化方式
4. 用glove 预训练的embedding进行初始化 https://nlp.stanford.edu/projects/glove/
5. 知识点：

   1. CNN/RNN的特征抽取
   2. 词嵌入
   3. Dropout
6. 时间：两周

### 实验过程与结果

#### 1. 实验设置
*   **模型**：CNN (Convolutional Neural Networks) 和 RNN (Bi-LSTM)
*   **数据集**：Rotten Tomatoes Movie Reviews
*   **词向量**：GloVe 6B 100d (Pre-trained)
*   **模型参数**：
    *   Embedding Dimension: 100
    *   CNN Filters: 100 (Kernel sizes: [3, 4, 5])
    *   RNN Hidden Dim: 256
    *   Dropout: 0.5
    *   Optimizer: Adam (lr=0.001)

#### 2. 实验结果
| Model | Epoch | Train Loss | Val Acc |
| :---: | :---: | :---: | :---: |
| CNN | 1 | 0.973 | 64.70% |
| CNN | 4 | 0.737 | 67.40% |
| CNN | 5 | 0.707 | 66.65% |
| RNN | 1 | 0.917 | 65.85% |
| RNN | 4 | 0.652 | 68.29% |
| RNN | 5 | 0.610 | 68.28% |

#### 3. 结论与分析
*   **收敛性**：两个模型在 5 个 Epoch 内均表现出良好的收敛性。CNN 收敛较快，在第 4 个 Epoch 达到最佳验证集准确率；RNN 在训练集上的拟合能力更强，训练集准确率更高。
*   **性能对比**：RNN (LSTM) 在此任务上略优于 CNN (68.3% vs 67.4%)。这可能是因为 LSTM 能够更好地捕捉文本中的长距离依赖关系，而情感分析往往依赖于上下文信息。
*   **过拟合**：两个模型在第 4 个 Epoch 后均出现过拟合迹象（验证集 Loss 上升），建议使用 Early Stopping 或增加正则化手段。
*   **改进方向**：尝试微调 (Fine-tune) GloVe 词向量，或使用更深层的网络结构。
