### 任务四：基于LSTM+CRF的序列标注

用LSTM+CRF来训练序列标注模型：以Named Entity Recognition为例。

1. 参考
   1. 《[神经网络与深度学习](https://nndl.github.io/)》 第6、11章
   2. https://arxiv.org/pdf/1603.01354.pdf
   3. https://arxiv.org/pdf/1603.01360.pdf
2. 数据集：CONLL 2003，https://www.clips.uantwerpen.be/conll2003/ner/
3. 实现要求：Pytorch
4. 知识点：
   1. 评价指标：precision、recall、F1
   2. 无向图模型、CRF
5. 时间：两周


## PS
我在该链接下载的数据集，https://data.deepai.org/conll2003.zip

### 实验过程与结果

#### 1. 实验设置
*   **模型**：Bi-LSTM + CRF (Conditional Random Field)
*   **数据集**：CoNLL-2003 NER
*   **词向量**：GloVe 6B 100d (Pre-trained)
*   **模型参数**：
    *   Embedding Dimension: 100
    *   Hidden Dimension: 256
    *   Optimizer: Adam (lr=0.001)
    *   Batch Size: 32
    *   Max Sequence Length: 50

#### 2. 实验结果
| Epoch | Time | Loss | Val Acc |
| :---: | :---: | :---: | :---: |
| 1 | 17.02s | 4.240 | 95.42% |
| 2 | 16.82s | 1.307 | 96.01% |
| 3 | 17.31s | 0.774 | 96.59% |
| 4 | 17.10s | 0.478 | 96.73% |
| 5 | 16.83s | 0.301 | 96.57% |

#### 3. 结论与分析
*   **模型性能**：Bi-LSTM + CRF 模型在 CoNLL-2003 数据集上表现优异，验证集 Token 级别准确率达到了 96.7% 以上。
*   **CRF 的作用**：CRF 层通过建模标签之间的转移概率，能够有效地捕捉序列标注任务中的结构化信息（例如 `I-PER` 必须跟在 `B-PER` 之后），从而提高预测的合理性。
*   **性能优化**：通过对 CRF 的 `log_partition` 计算进行向量化处理，显著降低了训练时间（从每个 Epoch 200s+ 降低到 17s），极大地提高了训练效率。
*   **收敛性**：Loss 稳步下降，准确率在第 4 个 Epoch 达到峰值，随后略有波动，表明模型已基本收敛。
*   **改进方向**：引入字符级特征（Character-level Embeddings）以处理未登录词（OOV），或使用更先进的预训练语言模型（如 BERT）作为特征提取器。
