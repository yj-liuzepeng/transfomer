import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class MultiHeadAttention(nn.Module):
    """
    多头注意力机制
    
    这是Transformer的核心组件，允许模型同时关注不同位置的信息。
    通过多个"头"，模型可以学习不同类型的关系模式。
    """
    
    def __init__(self, d_model, num_heads):
        """
        初始化多头注意力层
        
        Args:
            d_model: 模型的维度（通常是512或768）
            num_heads: 注意力头的数量（通常是8或12）
        """
        super(MultiHeadAttention, self).__init__()
        
        # 确保d_model能被num_heads整除
        assert d_model % num_heads == 0
        
        self.d_model = d_model  # 模型维度
        self.num_heads = num_heads  # 注意力头数量
        self.d_k = d_model // num_heads  # 每个头的维度
        
        # 定义Q、K、V的线性变换层
        # 这些层将输入投影到查询、键、值空间
        self.W_q = nn.Linear(d_model, d_model)  # 查询变换
        self.W_k = nn.Linear(d_model, d_model)  # 键变换
        self.W_v = nn.Linear(d_model, d_model)  # 值变换
        
        # 输出投影层，将多头的结果合并
        self.W_o = nn.Linear(d_model, d_model)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        缩放点积注意力计算
        
        这是注意力机制的核心计算：
        Attention(Q,K,V) = softmax(QK^T / √d_k)V
        
        Args:
            Q: 查询矩阵 [batch_size, num_heads, seq_len, d_k]
            K: 键矩阵 [batch_size, num_heads, seq_len, d_k]
            V: 值矩阵 [batch_size, num_heads, seq_len, d_k]
            mask: 掩码矩阵，用于屏蔽某些位置
            
        Returns:
            output: 注意力输出 [batch_size, num_heads, seq_len, d_k]
            attention_weights: 注意力权重 [batch_size, num_heads, seq_len, seq_len]
        """
        
        # 计算注意力分数：Q和K的点积
        # scores shape: [batch_size, num_heads, seq_len, seq_len]
        scores = torch.matmul(Q, K.transpose(-2, -1))
        
        # 缩放：除以√d_k，防止softmax饱和
        scores = scores / math.sqrt(self.d_k)
        
        # 如果有掩码，将被掩码的位置设为很小的值
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 应用softmax得到注意力权重
        attention_weights = F.softmax(scores, dim=-1)
        
        # 用注意力权重对值进行加权求和
        output = torch.matmul(attention_weights, V)
        
        return output, attention_weights
    
    def forward(self, query, key, value, mask=None):
        """
        前向传播
        
        Args:
            query: 查询输入 [batch_size, seq_len, d_model]
            key: 键输入 [batch_size, seq_len, d_model]
            value: 值输入 [batch_size, seq_len, d_model]
            mask: 掩码 [batch_size, seq_len, seq_len]
            
        Returns:
            output: 多头注意力输出 [batch_size, seq_len, d_model]
        """
        
        batch_size, seq_len, d_model = query.size()
        
        # 1. 线性变换得到Q、K、V
        Q = self.W_q(query)  # [batch_size, seq_len, d_model]
        K = self.W_k(key)    # [batch_size, seq_len, d_model]
        V = self.W_v(value)  # [batch_size, seq_len, d_model]
        
        # 2. 重塑为多头形式
        # 将d_model维度分割为num_heads个d_k维度
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        # 现在形状为: [batch_size, num_heads, seq_len, d_k]
        
        # 3. 如果有掩码，也要调整维度
        if mask is not None:
            # 确保掩码有正确的维度
            if mask.dim() == 3:  # [batch_size, seq_len, seq_len]
                mask = mask.unsqueeze(1)  # [batch_size, 1, seq_len, seq_len]
            # 为每个头复制掩码
            mask = mask.repeat(1, self.num_heads, 1, 1)
        
        # 4. 计算缩放点积注意力
        attention_output, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # 5. 合并多头结果
        # 先转置回来: [batch_size, seq_len, num_heads, d_k]
        attention_output = attention_output.transpose(1, 2).contiguous()
        # 然后重塑为: [batch_size, seq_len, d_model]
        attention_output = attention_output.view(batch_size, seq_len, d_model)
        
        # 6. 最终的线性变换
        output = self.W_o(attention_output)
        
        return output


class PositionalEncoding(nn.Module):
    """
    位置编码
    
    由于注意力机制本身没有位置信息，我们需要添加位置编码
    来告诉模型每个词在序列中的位置。
    
    使用正弦和余弦函数生成位置编码：
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    
    def __init__(self, d_model, max_seq_length=5000):
        """
        初始化位置编码
        
        Args:
            d_model: 模型维度
            max_seq_length: 支持的最大序列长度
        """
        super(PositionalEncoding, self).__init__()
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_seq_length, d_model)
        
        # 创建位置索引 [0, 1, 2, ..., max_seq_length-1]
        position = torch.arange(0, max_seq_length).unsqueeze(1).float()
        
        # 创建维度索引，用于计算不同频率的正弦余弦函数
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           -(math.log(10000.0) / d_model))
        
        # 偶数位置使用sin，奇数位置使用cos
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数索引
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数索引
        
        # 添加batch维度并注册为buffer（不需要梯度更新）
        pe = pe.unsqueeze(0)  # [1, max_seq_length, d_model]
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        将位置编码添加到输入嵌入中
        
        Args:
            x: 输入嵌入 [batch_size, seq_len, d_model]
            
        Returns:
            带位置编码的输入 [batch_size, seq_len, d_model]
        """
        seq_len = x.size(1)
        
        # 只取需要的长度的位置编码
        return x + self.pe[:, :seq_len]


class FeedForward(nn.Module):
    """
    前馈神经网络
    
    这是一个简单的两层全连接网络：
    FFN(x) = max(0, xW1 + b1)W2 + b2
    
    中间层通常比输入输出层大4倍（例如：512 -> 2048 -> 512）
    """
    
    def __init__(self, d_model, d_ff):
        """
        初始化前馈网络
        
        Args:
            d_model: 输入输出维度
            d_ff: 中间层维度（通常是d_model的4倍）
        """
        super(FeedForward, self).__init__()
        
        # 第一层：d_model -> d_ff
        self.linear1 = nn.Linear(d_model, d_ff)
        # 第二层：d_ff -> d_model
        self.linear2 = nn.Linear(d_ff, d_model)
        # Dropout用于正则化
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入 [batch_size, seq_len, d_model]
            
        Returns:
            输出 [batch_size, seq_len, d_model]
        """
        # x -> 线性变换 -> ReLU激活 -> Dropout -> 线性变换
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class LayerNorm(nn.Module):
    """
    层归一化
    
    对每个样本的每个位置独立进行归一化：
    LayerNorm(x) = γ * (x - μ) / σ + β
    
    其中μ和σ是在最后一个维度上计算的均值和标准差
    """
    
    def __init__(self, d_model, eps=1e-6):
        """
        初始化层归一化
        
        Args:
            d_model: 模型维度
            eps: 防止除零的小常数
        """
        super(LayerNorm, self).__init__()
        
        self.eps = eps
        # 可学习的缩放和偏移参数
        self.gamma = nn.Parameter(torch.ones(d_model))  # 缩放参数
        self.beta = nn.Parameter(torch.zeros(d_model))  # 偏移参数
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入 [batch_size, seq_len, d_model]
            
        Returns:
            归一化后的输出 [batch_size, seq_len, d_model]
        """
        # 计算最后一个维度的均值和标准差
        mean = x.mean(dim=-1, keepdim=True)  # [batch_size, seq_len, 1]
        std = x.std(dim=-1, keepdim=True)    # [batch_size, seq_len, 1]
        
        # 归一化并应用可学习参数
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


class EncoderLayer(nn.Module):
    """
    Transformer编码器层
    
    每个编码器层包含两个子层：
    1. 多头自注意力机制
    2. 前馈神经网络
    
    每个子层都使用残差连接和层归一化：
    LayerNorm(x + Sublayer(x))
    """
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        """
        初始化编码器层
        
        Args:
            d_model: 模型维度
            num_heads: 注意力头数量
            d_ff: 前馈网络中间层维度
            dropout: dropout概率
        """
        super(EncoderLayer, self).__init__()
        
        # 多头注意力层
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        
        # 前馈神经网络
        self.feed_forward = FeedForward(d_model, d_ff)
        
        # 两个层归一化层
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        """
        前向传播
        
        Args:
            x: 输入 [batch_size, seq_len, d_model]
            mask: 注意力掩码
            
        Returns:
            输出 [batch_size, seq_len, d_model]
        """
        
        # 第一个子层：多头自注意力 + 残差连接 + 层归一化
        # 注意：这里使用Post-LN（先计算，后归一化）
        attn_output = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # 第二个子层：前馈网络 + 残差连接 + 层归一化
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


class TransformerEncoder(nn.Module):
    """
    完整的Transformer编码器
    
    由多个编码器层堆叠而成，通常使用6-12层。
    包含输入嵌入、位置编码和多层编码器。
    """
    
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, max_seq_length, dropout=0.1):
        """
        初始化Transformer编码器
        
        Args:
            vocab_size: 词汇表大小
            d_model: 模型维度
            num_heads: 注意力头数量
            num_layers: 编码器层数量
            d_ff: 前馈网络中间层维度
            max_seq_length: 最大序列长度
            dropout: dropout概率
        """
        super(TransformerEncoder, self).__init__()
        
        self.d_model = d_model
        
        # 词嵌入层：将词汇ID转换为向量
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length)
        
        # 多个编码器层
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, src, src_mask=None):
        """
        前向传播
        
        Args:
            src: 源序列 [batch_size, seq_len]（词汇ID）
            src_mask: 源序列掩码 [batch_size, seq_len, seq_len]
            
        Returns:
            编码器输出 [batch_size, seq_len, d_model]
        """
        
        # 1. 词嵌入
        # 将词汇ID转换为d_model维的向量，并缩放
        x = self.embedding(src) * math.sqrt(self.d_model)
        
        # 2. 添加位置编码
        x = self.positional_encoding(x)
        
        # 3. 应用dropout
        x = self.dropout(x)
        
        # 4. 通过所有编码器层
        for encoder_layer in self.encoder_layers:
            x = encoder_layer(x, src_mask)
            
        return x
    
    def create_padding_mask(self, seq, pad_token=0):
        """
        创建填充掩码
        
        将填充位置标记为False，有效位置标记为True
        
        Args:
            seq: 输入序列 [batch_size, seq_len]
            pad_token: 填充标记的ID
            
        Returns:
            掩码 [batch_size, seq_len, seq_len]
        """
        # 创建掩码：非填充位置为True，填充位置为False
        batch_size, seq_len = seq.size()
        mask = (seq != pad_token).unsqueeze(1)  # [batch_size, 1, seq_len]
        # 扩展为 [batch_size, seq_len, seq_len]
        mask = mask.expand(batch_size, seq_len, seq_len)
        return mask