#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
注意力可视化工具

这个脚本帮助可视化Transformer中的注意力权重，
让你直观地看到模型在关注什么。
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformer import MultiHeadAttention, TransformerEncoder

def visualize_attention_weights(attention_weights, tokens=None, head_idx=0, save_path=None):
    """
    可视化注意力权重矩阵
    
    Args:
        attention_weights: 注意力权重 [batch_size, num_heads, seq_len, seq_len]
        tokens: 词汇列表，用于标注坐标轴
        head_idx: 要可视化的注意力头索引
        save_path: 保存图片的路径
    """
    
    # 提取指定头的注意力权重
    weights = attention_weights[0, head_idx].detach().numpy()
    
    # 创建热力图
    plt.figure(figsize=(10, 8))
    
    # 如果没有提供词汇，使用位置索引
    if tokens is None:
        tokens = [f"Pos_{i}" for i in range(weights.shape[0])]
    
    # 绘制热力图
    sns.heatmap(
        weights,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap='Blues',
        annot=True,
        fmt='.3f',
        cbar_kws={'label': '注意力权重'}
    )
    
    plt.title(f'注意力权重可视化 - 第{head_idx+1}个头')
    plt.xlabel('被关注的位置')
    plt.ylabel('查询位置')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图片已保存到: {save_path}")
    
    plt.show()

def compare_attention_heads(attention_weights, tokens=None, num_heads_to_show=4):
    """
    比较不同注意力头的模式
    
    Args:
        attention_weights: 注意力权重 [batch_size, num_heads, seq_len, seq_len]
        tokens: 词汇列表
        num_heads_to_show: 要显示的头数量
    """
    
    num_heads = min(num_heads_to_show, attention_weights.shape[1])
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    if tokens is None:
        seq_len = attention_weights.shape[2]
        tokens = [f"Pos_{i}" for i in range(seq_len)]
    
    for i in range(num_heads):
        weights = attention_weights[0, i].detach().numpy()
        
        sns.heatmap(
            weights,
            xticklabels=tokens,
            yticklabels=tokens,
            cmap='Blues',
            ax=axes[i],
            cbar_kws={'label': '注意力权重'}
        )
        
        axes[i].set_title(f'注意力头 {i+1}')
        axes[i].set_xlabel('被关注的位置')
        axes[i].set_ylabel('查询位置')
    
    plt.tight_layout()
    plt.show()

def analyze_attention_patterns(attention_weights):
    """
    分析注意力模式的统计特性
    
    Args:
        attention_weights: 注意力权重 [batch_size, num_heads, seq_len, seq_len]
    """
    
    print("=" * 50)
    print("注意力模式分析")
    print("=" * 50)
    
    batch_size, num_heads, seq_len, _ = attention_weights.shape
    
    # 计算每个头的注意力分布熵
    entropies = []
    for head in range(num_heads):
        head_weights = attention_weights[0, head]
        # 计算每行的熵（每个查询位置的注意力分布熵）
        entropy = -torch.sum(head_weights * torch.log(head_weights + 1e-9), dim=-1)
        avg_entropy = entropy.mean().item()
        entropies.append(avg_entropy)
        print(f"头 {head+1} 平均熵: {avg_entropy:.3f}")
    
    print(f"\n整体统计:")
    print(f"最高熵头: {np.argmax(entropies)+1} (熵={max(entropies):.3f})")
    print(f"最低熵头: {np.argmin(entropies)+1} (熵={min(entropies):.3f})")
    print(f"平均熵: {np.mean(entropies):.3f}")
    
    # 分析注意力的局部性
    print(f"\n局部性分析:")
    for head in range(num_heads):
        head_weights = attention_weights[0, head]
        # 计算对角线附近的注意力权重比例
        diagonal_sum = 0
        for i in range(seq_len):
            for j in range(max(0, i-1), min(seq_len, i+2)):
                diagonal_sum += head_weights[i, j].item()
        local_ratio = diagonal_sum / seq_len
        print(f"头 {head+1} 局部注意力比例: {local_ratio:.3f}")

def create_attention_demo():
    """
    创建一个注意力机制的演示
    """
    
    print("🎨 创建注意力可视化演示")
    print("=" * 50)
    
    # 设置参数
    d_model = 128
    num_heads = 4
    seq_len = 8
    
    # 创建多头注意力层
    attention = MultiHeadAttention(d_model, num_heads)
    
    # 创建一个有意义的输入序列
    # 这里我们创建一个简单的模式，让某些位置更相似
    torch.manual_seed(42)  # 固定随机种子
    x = torch.randn(1, seq_len, d_model)
    
    # 让某些位置更相似（模拟相关词汇）
    x[0, 1] = x[0, 0] * 0.8 + torch.randn(d_model) * 0.2  # 位置1和0相似
    x[0, 3] = x[0, 2] * 0.8 + torch.randn(d_model) * 0.2  # 位置3和2相似
    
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
    
    # 创建模拟的词汇标签
    tokens = ['我', '爱', '学习', 'AI', '和', '深度', '学习', '技术']
    
    print(f"输入序列: {' '.join(tokens)}")
    print(f"注意力权重形状: {attention_weights.shape}")
    
    # 可视化第一个头
    print("\n可视化第一个注意力头:")
    try:
        visualize_attention_weights(attention_weights, tokens, head_idx=0)
    except ImportError:
        print("注意：需要安装matplotlib和seaborn来显示可视化")
        print("运行: pip install matplotlib seaborn")
    
    # 比较所有头
    print("\n比较所有注意力头:")
    try:
        compare_attention_heads(attention_weights, tokens)
    except ImportError:
        print("注意：需要安装matplotlib和seaborn来显示可视化")
    
    # 分析注意力模式
    analyze_attention_patterns(attention_weights)
    
    return attention_weights

def main():
    """
    主函数
    """
    print("🎯 Transformer注意力可视化工具")
    print("这个工具帮助你理解注意力机制的工作原理\n")
    
    try:
        # 检查是否安装了可视化库
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # 运行演示
        attention_weights = create_attention_demo()
        
        print("\n💡 理解注意力权重:")
        print("- 每一行表示一个查询位置对所有位置的注意力分布")
        print("- 权重越大（颜色越深），表示关注度越高")
        print("- 每行的权重和为1（概率分布）")
        print("- 不同的头学习不同类型的关系模式")
        
    except ImportError as e:
        print(f"❌ 缺少可视化依赖: {e}")
        print("请安装: pip install matplotlib seaborn")
        print("\n但你仍然可以运行基本的注意力分析:")
        
        # 运行不需要可视化的部分
        d_model = 128
        num_heads = 4
        seq_len = 8
        
        attention = MultiHeadAttention(d_model, num_heads)
        x = torch.randn(1, seq_len, d_model)
        
        Q = attention.W_q(x)
        K = attention.W_k(x)
        V = attention.W_v(x)
        
        Q = Q.view(1, seq_len, num_heads, attention.d_k).transpose(1, 2)
        K = K.view(1, seq_len, num_heads, attention.d_k).transpose(1, 2)
        V = V.view(1, seq_len, num_heads, attention.d_k).transpose(1, 2)
        
        _, attention_weights = attention.scaled_dot_product_attention(Q, K, V)
        
        analyze_attention_patterns(attention_weights)

if __name__ == "__main__":
    main()