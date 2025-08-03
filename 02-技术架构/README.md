# 02-技术架构 🏗️

> 大模型的技术架构设计，从模型架构到系统设计

## 📖 学习目标

- 理解主流大模型的架构设计原理
- 掌握大模型的训练和推理技术
- 熟悉分布式训练和模型并行技术
- 了解大模型系统的工程化设计

## 📚 学习内容

### 1. 主流大模型架构
- [GPT系列架构](./主流大模型架构/GPT系列架构.md)
- [BERT系列架构](./主流大模型架构/BERT系列架构.md)
- [T5系列架构](./主流大模型架构/T5系列架构.md)
- [BART系列架构](./主流大模型架构/BART系列架构.md)
- [LLaMA系列架构](./主流大模型架构/LLaMA系列架构.md)
- [ChatGLM系列架构](./主流大模型架构/ChatGLM系列架构.md)
- [Qwen系列架构](./主流大模型架构/Qwen系列架构.md)

### 2. 预训练技术
- [预训练目标函数](./预训练技术/预训练目标函数.md)
- [掩码语言模型](./预训练技术/掩码语言模型.md)
- [因果语言模型](./预训练技术/因果语言模型.md)
- [序列到序列预训练](./预训练技术/序列到序列预训练.md)
- [多模态预训练](./预训练技术/多模态预训练.md)

### 3. 微调技术
- [全参数微调](./微调技术/全参数微调.md)
- [LoRA微调](./微调技术/LoRA微调.md)
- [QLoRA微调](./微调技术/QLoRA微调.md)
- [Adapter微调](./微调技术/Adapter微调.md)
- [Prefix Tuning](./微调技术/Prefix_Tuning.md)
- [P-Tuning](./微调技术/P-Tuning.md)
- [Prompt Tuning](./微调技术/Prompt_Tuning.md)

### 4. 模型压缩与优化
- [知识蒸馏](./模型压缩与优化/知识蒸馏.md)
- [模型剪枝](./模型压缩与优化/模型剪枝.md)
- [量化技术](./模型压缩与优化/量化技术.md)
- [模型合并](./模型压缩与优化/模型合并.md)
- [动态计算](./模型压缩与优化/动态计算.md)

### 5. 分布式训练
- [数据并行](./分布式训练/数据并行.md)
- [模型并行](./分布式训练/模型并行.md)
- [流水线并行](./分布式训练/流水线并行.md)
- [张量并行](./分布式训练/张量并行.md)
- [混合精度训练](./分布式训练/混合精度训练.md)
- [梯度累积](./分布式训练/梯度累积.md)

### 6. 推理优化
- [KV缓存](./推理优化/KV缓存.md)
- [注意力优化](./推理优化/注意力优化.md)
- [批处理优化](./推理优化/批处理优化.md)
- [内存优化](./推理优化/内存优化.md)
- [计算图优化](./推理优化/计算图优化.md)

### 7. 系统架构设计
- [大模型服务架构](./系统架构设计/大模型服务架构.md)
- [负载均衡](./系统架构设计/负载均衡.md)
- [缓存策略](./系统架构设计/缓存策略.md)
- [监控与日志](./系统架构设计/监控与日志.md)
- [容错与恢复](./系统架构设计/容错与恢复.md)

## 🎯 学习建议

1. **对比学习**：对比不同架构的优缺点和适用场景
2. **实践验证**：通过代码实现理解架构原理
3. **性能分析**：关注不同技术的性能指标和trade-off
4. **工程思维**：从工程角度思考架构设计的合理性

## 📝 学习资源

### 重要论文
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [GPT-3: Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)

### 开源项目
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [PEFT: Parameter-Efficient Fine-Tuning](https://github.com/huggingface/peft)
- [DeepSpeed](https://github.com/microsoft/DeepSpeed)
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)

### 实践项目
- [模型架构对比实验](./实践项目/模型架构对比实验/)
- [分布式训练实践](./实践项目/分布式训练实践/)
- [模型压缩实验](./实践项目/模型压缩实验/)

## 🚀 下一步

完成技术架构学习后，建议进入 [03-开发框架](../03-开发框架/) 模块，学习具体的开发框架和工具。 