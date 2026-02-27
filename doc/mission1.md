### 任务一：基于机器学习的文本分类

实现基于logistic/softmax regression的文本分类

1. 参考
   1. [文本分类](文本分类.md)
   2. 《[神经网络与深度学习](https://nndl.github.io/)》 第2/3章
2. 数据集：[Classify the sentiment of sentences from the Rotten Tomatoes dataset](https://www.kaggle.com/c/sentiment-analysis-on-movie-reviews)
3. 实现要求：NumPy
4. 需要了解的知识点：
   1. 文本特征表示：Bag-of-Word，N-gram
   2. 分类器：logistic/softmax  regression，损失函数、（随机）梯度下降、特征选择
   3. 数据集：训练集/验证集/测试集的划分
5. 实验：
   1. 分析不同的特征、损失函数、学习率对最终分类性能的影响
   2. shuffle 、batch、mini-batch 
6. 时间：两周

### 实验过程与结果

#### 1. 实验设置
*   **模型**：Softmax Regression (NumPy 实现)
*   **数据集**：Rotten Tomatoes Movie Reviews
*   **特征提取**：Bag-of-Words (min_freq=5)
*   **模型参数**：
    *   Vocabulary Size: 14910
    *   Learning Rate: 0.1
    *   Batch Size: 64
    *   Optimizer: Mini-batch SGD

#### 2. 实验结果
| Epoch | Train Loss | Val Acc |
| :---: | :---: | :---: |
| 1 | 1.167 | - |
| 5 | 1.081 | - |
| 10 | 1.028 | 57.77% |

#### 3. 结论与分析
*   **收敛性**：Loss 随着训练轮数增加稳步下降，表明基于 NumPy 手写的梯度下降算法实现正确，模型正在有效学习。
*   **性能**：验证集准确率达到约 57.8%。作为基准模型（Baseline），Bag-of-Words 特征配合线性分类器能够捕捉基础的情感倾向，但无法处理复杂的语义和语序。
*   **改进方向**：引入 N-gram 特征以捕捉局部词序信息，或使用深度学习模型（如 CNN/RNN）提取更高阶的语义特征。
