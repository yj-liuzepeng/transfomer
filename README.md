# 手写Transformer实现 🚀

这是一个从零开始手写的Transformer架构实现，专为零基础学习者设计。包含详细的注释和使用示例。

## 📁 项目结构

```
transformer/
├── transformer_theory.md    # Transformer理论详解
├── transformer.py          # 核心实现代码
├── example.py             # 使用示例和测试
├── requirements.txt       # 依赖包列表
└── README.md             # 项目说明（本文件）
```

## 🎯 学习路径

### 第一步：理解理论
首先阅读 `transformer_theory.md`，了解：
- 什么是Transformer
- 为什么需要Transformer
- Transformer的核心组件
- 各组件的作用和原理

### 第二步：查看代码实现
打开 `transformer.py`，按顺序学习：
1. **MultiHeadAttention** - 多头注意力机制
2. **PositionalEncoding** - 位置编码
3. **FeedForward** - 前馈神经网络
4. **LayerNorm** - 层归一化
5. **EncoderLayer** - 编码器层
6. **TransformerEncoder** - 完整编码器

### 第三步：运行示例
执行 `example.py` 来测试各个组件：
```bash
python example.py
```

## 🛠️ 安装和使用

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 运行测试
```bash
python example.py
```

### 3. 使用Transformer
```python
from transformer import TransformerEncoder

# 创建模型
model = TransformerEncoder(
    vocab_size=10000,    # 词汇表大小
    d_model=512,         # 模型维度
    num_heads=8,         # 注意力头数
    num_layers=6,        # 层数
    d_ff=2048,          # 前馈网络维度
    max_seq_length=1000  # 最大序列长度
)

# 输入数据（词汇ID）
input_ids = torch.randint(1, 10000, (2, 20))  # [batch_size, seq_len]

# 前向传播
output = model(input_ids)  # [batch_size, seq_len, d_model]
```

## 📊 核心组件详解

### 1. 多头注意力 (MultiHeadAttention)
- **作用**：让模型能够同时关注不同位置的信息
- **核心公式**：`Attention(Q,K,V) = softmax(QK^T/√d_k)V`
- **多头机制**：并行计算多个注意力头，学习不同类型的关系

### 2. 位置编码 (PositionalEncoding)
- **作用**：为序列添加位置信息
- **方法**：使用正弦和余弦函数生成位置编码
- **特点**：不需要训练，固定的数学函数

### 3. 前馈网络 (FeedForward)
- **结构**：两层全连接网络
- **激活函数**：ReLU
- **维度变化**：d_model → d_ff → d_model

### 4. 层归一化 (LayerNorm)
- **作用**：稳定训练过程
- **位置**：每个子层之后
- **公式**：`LayerNorm(x) = γ(x-μ)/σ + β`

### 5. 残差连接
- **作用**：帮助梯度流动，避免梯度消失
- **实现**：`output = LayerNorm(x + Sublayer(x))`

## 🔧 参数说明

| 参数 | 说明 | 典型值 |
|------|------|--------|
| `vocab_size` | 词汇表大小 | 10000-50000 |
| `d_model` | 模型维度 | 512, 768, 1024 |
| `num_heads` | 注意力头数 | 8, 12, 16 |
| `num_layers` | 编码器层数 | 6, 12, 24 |
| `d_ff` | 前馈网络维度 | d_model × 4 |
| `max_seq_length` | 最大序列长度 | 512, 1024, 2048 |

## 🎨 可视化注意力

运行示例代码可以看到注意力权重的可视化：
```python
# 注意力权重矩阵
# 每一行表示一个位置对所有位置的注意力分布
# 权重越大，表示关注度越高
```

## 🚀 进阶使用

### 1. 自定义模型配置
```python
# 创建更大的模型
big_model = TransformerEncoder(
    vocab_size=30000,
    d_model=768,
    num_heads=12,
    num_layers=12,
    d_ff=3072,
    max_seq_length=2048
)
```

### 2. 添加分类头
```python
class TransformerClassifier(nn.Module):
    def __init__(self, transformer, num_classes):
        super().__init__()
        self.transformer = transformer
        self.classifier = nn.Linear(transformer.d_model, num_classes)
    
    def forward(self, x):
        # 获取[CLS]标记的表示
        features = self.transformer(x)
        cls_features = features[:, 0]  # 第一个位置
        return self.classifier(cls_features)
```

### 3. 训练循环示例
```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

for epoch in range(num_epochs):
    for batch in dataloader:
        optimizer.zero_grad()
        
        outputs = model(batch['input_ids'])
        loss = criterion(outputs, batch['labels'])
        
        loss.backward()
        optimizer.step()
```

## 🤔 常见问题

### Q: 为什么需要位置编码？
A: 注意力机制本身是位置无关的，没有位置编码，模型无法区分词的顺序。

### Q: 多头注意力的优势是什么？
A: 不同的头可以学习不同类型的关系（语法关系、语义关系等）。

### Q: 为什么使用残差连接？
A: 帮助梯度在深层网络中流动，避免梯度消失问题。

### Q: 如何选择模型参数？
A: 根据任务复杂度和计算资源：
- 简单任务：d_model=256, num_layers=4
- 中等任务：d_model=512, num_layers=6
- 复杂任务：d_model=768+, num_layers=12+

## 📚 扩展阅读

1. **原始论文**："Attention Is All You Need" (Vaswani et al., 2017)
2. **BERT论文**："BERT: Pre-training of Deep Bidirectional Transformers"
3. **GPT论文**："Improving Language Understanding by Generative Pre-Training"

## 🎯 下一步学习

1. **实现Decoder**：添加解码器部分，实现完整的Transformer
2. **预训练**：在大规模语料上预训练模型
3. **微调**：在特定任务上微调预训练模型
4. **优化**：学习各种优化技巧（学习率调度、梯度裁剪等）

## 💡 贡献

欢迎提出问题和改进建议！这个项目的目标是帮助更多人理解Transformer。

---

**祝你学习愉快！🎉**