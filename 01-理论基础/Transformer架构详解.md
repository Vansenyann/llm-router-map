# Transformer架构详解 🔄

> 大模型的核心架构，从自注意力机制到完整Transformer模型

## 📚 学习目标

- 深入理解Transformer架构的核心原理
- 掌握自注意力机制和位置编码
- 理解多头注意力机制的设计思想
- 能够实现基础的Transformer组件

## 🎯 核心概念

### 1. 自注意力机制 (Self-Attention)

#### 基本概念
自注意力机制允许模型关注输入序列中的不同位置，计算每个位置与其他位置的关联度。

#### 数学公式
```
Attention(Q,K,V) = softmax(QK^T/√d_k)V
```

其中：
- Q: Query矩阵 (查询)
- K: Key矩阵 (键)
- V: Value矩阵 (值)
- d_k: Key的维度

#### 代码实现
```python
import numpy as np
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    缩放点积注意力机制
    """
    # 计算注意力分数
    scores = torch.matmul(Q, K.transpose(-2, -1))
    
    # 缩放
    d_k = K.size(-1)
    scores = scores / np.sqrt(d_k)
    
    # 应用mask（如果有）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    
    # 应用softmax
    attention_weights = F.softmax(scores, dim=-1)
    
    # 计算输出
    output = torch.matmul(attention_weights, V)
    
    return output, attention_weights
```

### 2. 多头注意力机制 (Multi-Head Attention)

#### 设计思想
多头注意力允许模型同时关注不同的表示子空间，提高模型的表达能力。

#### 实现代码
```python
class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # 线性变换层
        self.W_q = torch.nn.Linear(d_model, d_model)
        self.W_k = torch.nn.Linear(d_model, d_model)
        self.W_v = torch.nn.Linear(d_model, d_model)
        self.W_o = torch.nn.Linear(d_model, d_model)
    
    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)
        
        # 线性变换
        Q = self.W_q(Q)  # (batch_size, seq_len, d_model)
        K = self.W_k(K)  # (batch_size, seq_len, d_model)
        V = self.W_v(V)  # (batch_size, seq_len, d_model)
        
        # 重塑为多头
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # 计算注意力
        attention_output, attention_weights = scaled_dot_product_attention(Q, K, V, mask)
        
        # 拼接多头
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        
        # 输出线性变换
        output = self.W_o(attention_output)
        
        return output, attention_weights
```

### 3. 位置编码 (Positional Encoding)

#### 正弦位置编码
```python
def positional_encoding(seq_len, d_model):
    """
    生成正弦位置编码
    """
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len).unsqueeze(1).float()
    
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                        -(torch.log(torch.tensor(10000.0)) / d_model))
    
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    
    return pe.unsqueeze(0)
```

#### 可学习位置编码
```python
class LearnablePositionalEncoding(torch.nn.Module):
    def __init__(self, max_seq_len, d_model):
        super().__init__()
        self.pe = torch.nn.Parameter(torch.randn(1, max_seq_len, d_model))
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]
```

## 🏗️ Transformer组件

### 1. 编码器层 (Encoder Layer)
```python
class EncoderLayer(torch.nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_ff),
            torch.nn.ReLU(),
            torch.nn.Linear(d_ff, d_model)
        )
        
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.norm2 = torch.nn.LayerNorm(d_model)
        self.dropout = torch.nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # 多头自注意力
        attn_output, _ = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # 前馈网络
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x
```

### 2. 解码器层 (Decoder Layer)
```python
class DecoderLayer(torch.nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.cross_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_ff),
            torch.nn.ReLU(),
            torch.nn.Linear(d_ff, d_model)
        )
        
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.norm2 = torch.nn.LayerNorm(d_model)
        self.norm3 = torch.nn.LayerNorm(d_model)
        self.dropout = torch.nn.Dropout(dropout)
    
    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        # 自注意力
        attn_output, _ = self.self_attention(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # 交叉注意力
        attn_output, _ = self.cross_attention(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(attn_output))
        
        # 前馈网络
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        
        return x
```

### 3. 完整Transformer模型
```python
class Transformer(torch.nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, num_heads=8,
                 num_layers=6, d_ff=2048, max_seq_len=5000, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        
        # 词嵌入
        self.src_embedding = torch.nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = torch.nn.Embedding(tgt_vocab_size, d_model)
        
        # 位置编码
        self.pos_encoding = positional_encoding(max_seq_len, d_model)
        
        # 编码器和解码器
        self.encoder = torch.nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        self.decoder = torch.nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # 输出层
        self.output_layer = torch.nn.Linear(d_model, tgt_vocab_size)
        self.dropout = torch.nn.Dropout(dropout)
    
    def generate_src_mask(self, src):
        """生成源序列mask"""
        src_mask = (src != 0).unsqueeze(1).unsqueeze(2)
        return src_mask
    
    def generate_tgt_mask(self, tgt):
        """生成目标序列mask"""
        tgt_len = tgt.size(1)
        tgt_mask = torch.tril(torch.ones(tgt_len, tgt_len)).bool()
        tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(1)
        return tgt_mask
    
    def forward(self, src, tgt):
        src_mask = self.generate_src_mask(src)
        tgt_mask = self.generate_tgt_mask(tgt)
        
        # 编码器
        src_embedded = self.src_embedding(src) * np.sqrt(self.d_model)
        src_embedded = src_embedded + self.pos_encoding[:, :src.size(1), :].to(src.device)
        src_embedded = self.dropout(src_embedded)
        
        enc_output = src_embedded
        for enc_layer in self.encoder:
            enc_output = enc_layer(enc_output, src_mask)
        
        # 解码器
        tgt_embedded = self.tgt_embedding(tgt) * np.sqrt(self.d_model)
        tgt_embedded = tgt_embedded + self.pos_encoding[:, :tgt.size(1), :].to(tgt.device)
        tgt_embedded = self.dropout(tgt_embedded)
        
        dec_output = tgt_embedded
        for dec_layer in self.decoder:
            dec_output = dec_layer(dec_output, enc_output, src_mask, tgt_mask)
        
        # 输出
        output = self.output_layer(dec_output)
        
        return output
```

## 🔧 实用工具

### 1. 注意力可视化
```python
def visualize_attention(attention_weights, src_tokens, tgt_tokens):
    """
    可视化注意力权重
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(attention_weights[0, 0].detach().numpy(),
                xticklabels=src_tokens,
                yticklabels=tgt_tokens,
                cmap='Blues')
    plt.title('Attention Weights')
    plt.xlabel('Source Tokens')
    plt.ylabel('Target Tokens')
    plt.show()
```

### 2. 模型参数统计
```python
def count_parameters(model):
    """
    统计模型参数数量
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def model_size_mb(model):
    """
    计算模型大小（MB）
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb
```

## 📊 性能优化

### 1. 注意力优化
```python
def efficient_attention(Q, K, V, chunk_size=1024):
    """
    高效注意力计算（分块处理）
    """
    batch_size, num_heads, seq_len, d_k = Q.size()
    
    # 分块处理
    outputs = []
    for i in range(0, seq_len, chunk_size):
        end = min(i + chunk_size, seq_len)
        Q_chunk = Q[:, :, i:end, :]
        
        # 计算注意力分数
        scores = torch.matmul(Q_chunk, K.transpose(-2, -1))
        scores = scores / np.sqrt(d_k)
        
        # 应用softmax
        attention_weights = F.softmax(scores, dim=-1)
        
        # 计算输出
        output_chunk = torch.matmul(attention_weights, V)
        outputs.append(output_chunk)
    
    return torch.cat(outputs, dim=2)
```

### 2. 内存优化
```python
class MemoryEfficientTransformer(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        # 使用梯度检查点节省内存
        self.gradient_checkpointing = True
    
    def forward(self, *args, **kwargs):
        if self.training and self.gradient_checkpointing:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl, *args, **kwargs
            )
        else:
            return self._forward_impl(*args, **kwargs)
```

## 📚 学习资源

### 重要论文
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Transformer原始论文
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [GPT: Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)

### 在线教程
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [Transformer Architecture: A Comprehensive Guide](https://towardsdatascience.com/transformer-architecture-a-comprehensive-guide-7c5e3c7c5e3c)

### 实践项目
- [机器翻译项目](../04-实战项目/基础项目/机器翻译/)
- [文本生成项目](../04-实战项目/基础项目/文本生成/)
- [问答系统项目](../04-实战项目/基础项目/问答系统/)

## 🚀 下一步

掌握Transformer架构后，建议：
1. 学习预训练语言模型（BERT、GPT等）
2. 理解大模型的训练和微调技术
3. 实践Hugging Face Transformers库
4. 参与开源项目贡献

---

**Transformer是大模型时代的基石，深入理解它将为后续学习奠定坚实基础！** 🎯 