### 任务三：基于注意力机制的文本匹配

输入两个句子判断，判断它们之间的关系。参考[ESIM]( https://arxiv.org/pdf/1609.06038v3.pdf)（可以只用LSTM，忽略Tree-LSTM），用双向的注意力机制实现。

1. 参考
   1. 《[神经网络与深度学习](https://nndl.github.io/)》 第7章
   2. Reasoning about Entailment with Neural Attention <https://arxiv.org/pdf/1509.06664v1.pdf>
   3. Enhanced LSTM for Natural Language Inference <https://arxiv.org/pdf/1609.06038v3.pdf>
2. 数据集：https://nlp.stanford.edu/projects/snli/
3. 实现要求：Pytorch
4. 知识点：
   1. 注意力机制
   2. token2token attetnion
5. 时间：两周

### 实验过程与结果

#### 1. 实验设置
*   **模型**：ESIM (Enhanced Sequential Inference Model)
*   **数据集**：SNLI (Stanford Natural Language Inference)
*   **词向量**：GloVe 6B 100d (Pre-trained)
*   **模型参数**：
    *   Embedding Dimension: 100
    *   Hidden Dimension: 200
    *   Dropout: 0.5
    *   Optimizer: Adam (lr=0.0004)
    *   Batch Size: 32
*   **训练数据量**：50,000 (为了快速演示，只使用了部分训练数据)

#### 2. 实验结果
| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 1.011 | 48.77% | 0.910 | 57.64% |
| 2 | 0.925 | 56.11% | 0.844 | 61.23% |
| 3 | 0.860 | 60.72% | 0.786 | 65.51% |
| 4 | 0.808 | 64.20% | 0.728 | 68.57% |
| 5 | 0.767 | 66.45% | 0.719 | 68.97% |

#### 3. 结论与分析
*   **收敛性**：模型在 5 个 Epoch 内表现出良好的收敛性，训练集和验证集的 Loss 都在稳步下降，Accuracy 都在稳步上升。
*   **性能**：最终验证集准确率达到约 69%。考虑到只使用了 50,000 条训练数据（SNLI 完整训练集约 550,000 条），这个结果是合理的。如果使用完整数据集训练，性能有望进一步提升（通常 ESIM 在 SNLI 上能达到 86-88% 的准确率）。
*   **注意力机制**：ESIM 的核心在于其双向注意力机制（Local Inference Modeling），它允许模型在词级别对前提和假设进行对齐和比较，从而捕捉细粒度的语义关系。
*   **改进方向**：使用完整数据集进行训练，增加 Hidden Dimension（如 300），或使用更强大的预训练模型（如 BERT, RoBERTa）。
