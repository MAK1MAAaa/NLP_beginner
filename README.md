# NLP 入门项目 (NLP_beginner)

本项目是一个自然语言处理（NLP）入门实践项目，涵盖了从基础机器学习到深度学习的五个核心任务。每个任务都包含了完整的代码实现、数据集处理以及实验结果分析。

## 1. 项目结构

```text
NLP_beginner/
├── doc/                    # 项目文档
│   ├── mission1.md         # 任务一：基于机器学习的文本分类
│   ├── mission2.md         # 任务二：基于深度学习的文本分类
│   ├── mission3.md         # 任务三：基于注意力机制的文本匹配
│   ├── mission4.md         # 任务四：基于LSTM+CRF的序列标注
│   ├── mission5.md         # 任务五：基于神经网络的语言模型
│   └── sum.md              # 实验综合总结
├── mission1/               # 任务一相关文件
│   ├── code/               # 任务一代码 (NumPy 实现)
│   └── data/               # 任务一数据集 (Rotten Tomatoes)
├── mission2/               # 任务二相关文件
│   ├── code/               # 任务二代码 (CNN/RNN 实现)
│   ├── data/               # 任务二数据集 (GloVe 词向量)
│   └── results/            # 任务二实验结果
├── mission3/               # 任务三相关文件
│   ├── code/               # 任务三代码 (ESIM 实现)
│   ├── data/               # 任务三数据集 (SNLI)
│   └── results/            # 任务三实验结果
├── mission4/               # 任务四相关文件
│   ├── code/               # 任务四代码 (Bi-LSTM + CRF 实现)
│   ├── data/               # 任务四数据集 (CoNLL-2003)
│   └── results/            # 任务四实验结果
├── mission5/               # 任务五相关文件
│   ├── code/               # 任务五代码 (Char-level LSTM 实现)
│   ├── data/               # 任务五数据集 (唐诗集)
│   └── results/            # 任务五实验结果
├── pyproject.toml          # 项目依赖管理 (uv)
└── README.md               # 项目主说明文档
```

## 2. 任务概览

| 任务 | 核心技术 | 代码路径 | 文档路径 |
| :--- | :--- | :--- | :--- |
| **任务一** | Softmax Regression, BoW | `mission1/code/text_classification.py` | `doc/mission1.md` |
| **任务二** | CNN, Bi-LSTM, GloVe | `mission2/code/text_classification_cnn_rnn.py` | `doc/mission2.md` |
| **任务三** | ESIM, Attention | `mission3/code/esim.py` | `doc/mission3.md` |
| **任务四** | Bi-LSTM + CRF | `mission4/code/ner_lstm_crf.py` | `doc/mission4.md` |
| **任务五** | Char-level LSTM | `mission5/code/char_rnn_lm.py` | `doc/mission5.md` |

## 3. 快速开始

本项目使用 [uv](https://github.com/astral-sh/uv) 进行依赖管理。

### 3.1 安装依赖
在项目根目录下运行：
```sh
uv sync
```

### 3.2 运行任务
例如，运行任务五的语言模型：
```sh
uv run mission5/code/char_rnn_lm.py
```

## 4. 实验总结
关于五个实验的详细分析和学习心得，请参阅 [实验综合总结](doc/sum.md)。
