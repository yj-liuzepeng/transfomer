#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单的注意力机制演示

这个脚本不依赖matplotlib等可视化库，
用文本形式展示注意力权重，帮助理解注意力机制。
"""

import torch
import numpy as np
from transformer import MultiHeadAttention, TransformerEncoder

def print_attention_matrix(attention_weights, tokens=None, head_idx=0, precision=3):
    """
    以文本形式打印注意力权重矩阵
    
    Args:
        attention_weights: 注意力权重 [batch_size, num_heads, seq_len, seq_len]
        tokens: 词汇列表
        head_idx: 要显示的注意力头索引
        precision: 小数精度
    """
    
    weights = attention_weights[0, head_idx].detach().numpy()
    seq_len = weights.shape[0]
    
    if tokens is None:
        tokens = [f"Pos{i}" for i in range(seq_len)]
    
    # 确保tokens长度匹配
    tokens = tokens[:seq_len]
    
    print(f"\n注意力头 {head_idx + 1} 的权重矩阵:")
    print("=" * (10 + seq_len * 8))
    
    # 打印列标题
    print("查询\\被关注", end="")
    for token in tokens:
        print(f"{token:>7}", end="")
    print()
    
    # 打印分隔线
    print("-" * (10 + seq_len * 8))
    
    # 打印每一行
    for i, token in enumerate(tokens):
        print(f"{token:>8}", end="")
        for j in range(seq_len):
            print(f"{weights[i, j]:>7.{precision}f}", end="")
        print(f"  (和={weights[i].sum():.{precision}f})")
    
    print("=" * (10 + seq_len * 8))

def analyze_attention_patterns(attention_weights, tokens=None):
    """
    分析注意力模式
    
    Args:
        attention_weights: 注意力权重 [batch_size, num_heads, seq_len, seq_len]
        tokens: 词汇列表
    """
    
    batch_size, num_heads, seq_len, _ = attention_weights.shape
    
    if tokens is None:
        tokens = [f"位置{i}" for i in range(seq_len)]
    
    print("\n" + "=" * 60)
    print("注意力模式分析")
    print("=" * 60)
    
    for head in range(num_heads):
        print(f"\n📍 注意力头 {head + 1}:")
        head_weights = attention_weights[0, head]
        
        # 找出每个位置最关注的位置
        max_attention_indices = torch.argmax(head_weights, dim=-1)
        max_attention_values = torch.max(head_weights, dim=-1)[0]
        
        print("  最强注意力关系:")
        for i in range(seq_len):
            max_idx = max_attention_indices[i].item()
            max_val = max_attention_values[i].item()
            if i < len(tokens) and max_idx < len(tokens):
                print(f"    {tokens[i]} -> {tokens[max_idx]} (权重: {max_val:.3f})")
        
        # 计算注意力分布的熵
        entropy = -torch.sum(head_weights * torch.log(head_weights + 1e-9), dim=-1)
        avg_entropy = entropy.mean().item()
        print(f"  平均注意力熵: {avg_entropy:.3f} (越高表示注意力越分散)")
        
        # 计算自注意力比例（对角线元素）
        self_attention = torch.diag(head_weights).mean().item()
        print(f"  自注意力比例: {self_attention:.3f} (关注自身的程度)")
        
        # 计算局部注意力比例（相邻位置）
        local_attention = 0
        for i in range(seq_len):
            for j in range(max(0, i-1), min(seq_len, i+2)):
                local_attention += head_weights[i, j].item()
        local_attention /= seq_len
        print(f"  局部注意力比例: {local_attention:.3f} (关注相邻位置的程度)")

def demonstrate_attention_with_examples():
    """
    用具体例子演示注意力机制
    """
    
    print("🎯 注意力机制演示")
    print("=" * 60)
    
    # 设置参数
    d_model = 64
    num_heads = 4
    seq_len = 6
    
    # 创建多头注意力层
    attention = MultiHeadAttention(d_model, num_heads)
    
    # 设置随机种子以获得可重复的结果
    torch.manual_seed(42)
    
    # 创建输入序列
    x = torch.randn(1, seq_len, d_model)
    
    # 让某些位置更相似，模拟语义相关的词
    # 例如："我 爱 学习 深度 学习 技术"
    x[0, 2] = x[0, 2] + x[0, 4] * 0.5  # "学习"和"学习"相关
    x[0, 1] = x[0, 1] + x[0, 0] * 0.3  # "爱"和"我"有关联
    
    print(f"输入序列长度: {seq_len}")
    print(f"模型维度: {d_model}")
    print(f"注意力头数: {num_heads}")
    
    # 计算Q, K, V
    Q = attention.W_q(x)
    K = attention.W_k(x)
    V = attention.W_v(x)
    
    # 重塑为多头形式
    batch_size = 1
    Q = Q.view(batch_size, seq_len, num_heads, attention.d_k).transpose(1, 2)
    K = K.view(batch_size, seq_len, num_heads, attention.d_k).transpose(1, 2)
    V = V.view(batch_size, seq_len, num_heads, attention.d_k).transpose(1, 2)
    
    # 计算注意力权重
    _, attention_weights = attention.scaled_dot_product_attention(Q, K, V)
    
    # 创建示例词汇
    tokens = ["我", "爱", "学习", "深度", "学习", "技术"]
    
    print(f"\n示例句子: {' '.join(tokens)}")
    
    # 显示每个头的注意力权重
    for head_idx in range(num_heads):
        print_attention_matrix(attention_weights, tokens, head_idx)
    
    # 分析注意力模式
    analyze_attention_patterns(attention_weights, tokens)
    
    return attention_weights

def explain_attention_mechanism():
    """
    解释注意力机制的工作原理
    """
    
    print("\n" + "=" * 60)
    print("💡 注意力机制工作原理解释")
    print("=" * 60)
    
    print("""
🔍 什么是注意力权重？
注意力权重告诉我们：当处理序列中的某个位置时，模型会"关注"其他哪些位置。

📊 如何理解注意力矩阵？
- 每一行代表一个查询位置（我们要处理的词）
- 每一列代表一个被关注的位置（可能相关的词）
- 数值越大，表示关注度越高
- 每行的数值和为1（这是一个概率分布）

🎯 多头注意力的优势：
- 不同的头可以学习不同类型的关系
- 头1可能关注语法关系（主谓宾）
- 头2可能关注语义关系（同义词、反义词）
- 头3可能关注位置关系（相邻词汇）
- 头4可能关注长距离依赖

🔄 注意力计算步骤：
1. 将输入转换为查询(Q)、键(K)、值(V)
2. 计算Q和K的相似度得到注意力分数
3. 用softmax将分数转换为概率分布
4. 用注意力权重对V进行加权求和

💭 实际应用中的含义：
- 在翻译任务中：关注源语言中对应的词
- 在问答任务中：关注问题中的关键信息
- 在文本分类中：关注最重要的特征词
""")

def main():
    """
    主函数
    """
    
    print("🚀 Transformer注意力机制演示")
    print("这个演示帮助你理解注意力是如何工作的\n")
    
    try:
        # 运行演示
        attention_weights = demonstrate_attention_with_examples()
        
        # 解释机制
        explain_attention_mechanism()
        
        print("\n" + "=" * 60)
        print("🎉 演示完成！")
        print("=" * 60)
        
        print("""
💡 接下来你可以：
1. 修改tokens列表，尝试不同的句子
2. 调整d_model和num_heads参数
3. 观察不同头学习到的不同模式
4. 在transformer.py中查看完整实现
5. 运行example.py测试完整的Transformer

📚 进一步学习：
- 阅读transformer_theory.md了解理论
- 查看README.md了解项目结构
- 尝试在实际任务中使用这个实现
""")
        
    except Exception as e:
        print(f"❌ 演示过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()