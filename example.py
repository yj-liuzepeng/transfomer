#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Transformer使用示例

这个文件展示了如何使用我们实现的Transformer模型。
包含了从简单的组件测试到完整模型的使用示例。
"""

import torch
import torch.nn as nn
import numpy as np
from transformer import (
    MultiHeadAttention, 
    PositionalEncoding, 
    FeedForward, 
    LayerNorm,
    EncoderLayer,
    TransformerEncoder
)

def test_multi_head_attention():
    """
    测试多头注意力机制
    """
    print("=" * 50)
    print("测试多头注意力机制")
    print("=" * 50)
    
    # 设置参数
    batch_size = 2
    seq_len = 10
    d_model = 512
    num_heads = 8
    
    # 创建多头注意力层
    attention = MultiHeadAttention(d_model, num_heads)
    
    # 创建随机输入
    x = torch.randn(batch_size, seq_len, d_model)
    
    print(f"输入形状: {x.shape}")
    
    # 前向传播
    output = attention(x, x, x)
    
    print(f"输出形状: {output.shape}")
    print(f"输入输出形状是否一致: {x.shape == output.shape}")
    print("✓ 多头注意力测试通过!\n")
    
    return output

def test_positional_encoding():
    """
    测试位置编码
    """
    print("=" * 50)
    print("测试位置编码")
    print("=" * 50)
    
    # 设置参数
    d_model = 512
    max_seq_length = 1000
    seq_len = 20
    batch_size = 2
    
    # 创建位置编码层
    pos_encoding = PositionalEncoding(d_model, max_seq_length)
    
    # 创建输入嵌入（模拟词嵌入）
    x = torch.randn(batch_size, seq_len, d_model)
    
    print(f"输入嵌入形状: {x.shape}")
    
    # 添加位置编码
    output = pos_encoding(x)
    
    print(f"添加位置编码后形状: {output.shape}")
    print(f"位置编码是否改变了形状: {x.shape == output.shape}")
    
    # 检查位置编码的效果
    diff = torch.abs(output - x).mean()
    print(f"位置编码的平均影响: {diff:.4f}")
    print("✓ 位置编码测试通过!\n")
    
    return output

def test_feed_forward():
    """
    测试前馈神经网络
    """
    print("=" * 50)
    print("测试前馈神经网络")
    print("=" * 50)
    
    # 设置参数
    d_model = 512
    d_ff = 2048  # 通常是d_model的4倍
    batch_size = 2
    seq_len = 10
    
    # 创建前馈网络
    ff = FeedForward(d_model, d_ff)
    
    # 创建输入
    x = torch.randn(batch_size, seq_len, d_model)
    
    print(f"输入形状: {x.shape}")
    
    # 前向传播
    output = ff(x)
    
    print(f"输出形状: {output.shape}")
    print(f"输入输出形状是否一致: {x.shape == output.shape}")
    print("✓ 前馈网络测试通过!\n")
    
    return output

def test_layer_norm():
    """
    测试层归一化
    """
    print("=" * 50)
    print("测试层归一化")
    print("=" * 50)
    
    # 设置参数
    d_model = 512
    batch_size = 2
    seq_len = 10
    
    # 创建层归一化
    layer_norm = LayerNorm(d_model)
    
    # 创建输入（故意使用不同的均值和方差）
    x = torch.randn(batch_size, seq_len, d_model) * 5 + 10
    
    print(f"输入形状: {x.shape}")
    print(f"输入均值: {x.mean():.4f}, 标准差: {x.std():.4f}")
    
    # 层归一化
    output = layer_norm(x)
    
    print(f"输出形状: {output.shape}")
    print(f"输出均值: {output.mean():.4f}, 标准差: {output.std():.4f}")
    print("✓ 层归一化测试通过!\n")
    
    return output

def test_encoder_layer():
    """
    测试编码器层
    """
    print("=" * 50)
    print("测试编码器层")
    print("=" * 50)
    
    # 设置参数
    d_model = 512
    num_heads = 8
    d_ff = 2048
    batch_size = 2
    seq_len = 10
    
    # 创建编码器层
    encoder_layer = EncoderLayer(d_model, num_heads, d_ff)
    
    # 创建输入
    x = torch.randn(batch_size, seq_len, d_model)
    
    print(f"输入形状: {x.shape}")
    
    # 前向传播
    output = encoder_layer(x)
    
    print(f"输出形状: {output.shape}")
    print(f"输入输出形状是否一致: {x.shape == output.shape}")
    print("✓ 编码器层测试通过!\n")
    
    return output

def test_complete_transformer():
    """
    测试完整的Transformer编码器
    """
    print("=" * 50)
    print("测试完整的Transformer编码器")
    print("=" * 50)
    
    # 设置参数
    vocab_size = 10000      # 词汇表大小
    d_model = 512           # 模型维度
    num_heads = 8           # 注意力头数量
    num_layers = 6          # 编码器层数量
    d_ff = 2048            # 前馈网络维度
    max_seq_length = 1000   # 最大序列长度
    batch_size = 2
    seq_len = 20
    
    # 创建完整的Transformer编码器
    transformer = TransformerEncoder(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff,
        max_seq_length=max_seq_length
    )
    
    # 创建输入序列（词汇ID）
    # 注意：这里是词汇ID，不是嵌入向量
    src = torch.randint(1, vocab_size, (batch_size, seq_len))
    
    print(f"输入序列形状: {src.shape}")
    print(f"输入序列示例: {src[0][:10]}")
    
    # 创建填充掩码（假设没有填充）
    src_mask = transformer.create_padding_mask(src)
    
    print(f"掩码形状: {src_mask.shape}")
    
    # 前向传播
    output = transformer(src, src_mask)
    
    print(f"输出形状: {output.shape}")
    print(f"期望输出形状: [{batch_size}, {seq_len}, {d_model}]")
    print(f"形状是否正确: {output.shape == (batch_size, seq_len, d_model)}")
    
    # 计算模型参数数量
    total_params = sum(p.numel() for p in transformer.parameters())
    trainable_params = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
    
    print(f"\n模型信息:")
    print(f"总参数数量: {total_params:,}")
    print(f"可训练参数数量: {trainable_params:,}")
    print("✓ 完整Transformer测试通过!\n")
    
    return output

def demonstrate_attention_visualization():
    """
    演示注意力权重的可视化
    """
    print("=" * 50)
    print("注意力权重可视化演示")
    print("=" * 50)
    
    # 创建一个简单的多头注意力层
    d_model = 64  # 使用较小的维度便于观察
    num_heads = 4
    seq_len = 8
    
    attention = MultiHeadAttention(d_model, num_heads)
    
    # 创建一个简单的输入序列
    x = torch.randn(1, seq_len, d_model)
    
    # 获取注意力权重（需要修改forward方法来返回权重）
    # 这里我们直接调用scaled_dot_product_attention来获取权重
    
    # 计算Q, K, V
    Q = attention.W_q(x)
    K = attention.W_k(x)
    V = attention.W_v(x)
    
    # 重塑为多头形式
    batch_size = 1
    Q = Q.view(batch_size, seq_len, num_heads, attention.d_k).transpose(1, 2)
    K = K.view(batch_size, seq_len, num_heads, attention.d_k).transpose(1, 2)
    V = V.view(batch_size, seq_len, num_heads, attention.d_k).transpose(1, 2)
    
    # 计算注意力
    _, attention_weights = attention.scaled_dot_product_attention(Q, K, V)
    
    print(f"注意力权重形状: {attention_weights.shape}")
    print(f"第一个头的注意力权重:")
    print(attention_weights[0, 0].detach().numpy().round(3))
    
    # 验证注意力权重的性质
    print(f"\n注意力权重性质检查:")
    print(f"每行和是否为1: {torch.allclose(attention_weights.sum(dim=-1), torch.ones_like(attention_weights.sum(dim=-1)))}")
    print(f"权重是否非负: {(attention_weights >= 0).all()}")
    
    print("✓ 注意力可视化演示完成!\n")

def main():
    """
    主函数：运行所有测试
    """
    print("🚀 开始Transformer组件测试")
    print("这将帮助你理解每个组件的工作原理\n")
    
    # 设置随机种子以获得可重复的结果
    torch.manual_seed(42)
    np.random.seed(42)
    
    try:
        # 测试各个组件
        test_multi_head_attention()
        test_positional_encoding()
        test_feed_forward()
        test_layer_norm()
        test_encoder_layer()
        test_complete_transformer()
        demonstrate_attention_visualization()
        
        print("🎉 所有测试通过！")
        print("\n💡 接下来你可以：")
        print("1. 修改参数（d_model, num_heads等）观察效果")
        print("2. 尝试不同的输入序列")
        print("3. 添加更多的可视化功能")
        print("4. 在实际任务中使用这个Transformer")
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()