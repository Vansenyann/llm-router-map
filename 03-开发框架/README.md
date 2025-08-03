# 03-开发框架 🛠️

> 大模型开发的主流框架和工具，从训练到部署的完整工具链

## 📖 学习目标

- 掌握主流大模型开发框架的使用方法
- 熟悉大模型训练和推理的工具链
- 了解不同框架的优缺点和适用场景
- 能够选择合适的框架进行项目开发

## 📚 学习内容

### 1. 深度学习框架
- [PyTorch基础](./深度学习框架/PyTorch基础.md)
- [TensorFlow基础](./深度学习框架/TensorFlow基础.md)
- [JAX基础](./深度学习框架/JAX基础.md)
- [框架对比与选择](./深度学习框架/框架对比与选择.md)

### 2. 大模型专用框架
- [Hugging Face Transformers](./大模型专用框架/Hugging_Face_Transformers.md)
- [PEFT参数高效微调](./大模型专用框架/PEFT参数高效微调.md)
- [Accelerate分布式训练](./大模型专用框架/Accelerate分布式训练.md)
- [Datasets数据处理](./大模型专用框架/Datasets数据处理.md)
- [Tokenizers分词器](./大模型专用框架/Tokenizers分词器.md)

### 3. 分布式训练框架
- [DeepSpeed](./分布式训练框架/DeepSpeed.md)
- [Megatron-LM](./分布式训练框架/Megatron-LM.md)
- [FSDP (FairScale)](./分布式训练框架/FSDP.md)
- [ColossalAI](./分布式训练框架/ColossalAI.md)
- [Horovod](./分布式训练框架/Horovod.md)

### 4. 推理优化框架
- [TensorRT](./推理优化框架/TensorRT.md)
- [ONNX Runtime](./推理优化框架/ONNX_Runtime.md)
- [vLLM](./推理优化框架/vLLM.md)
- [Text Generation Inference](./推理优化框架/Text_Generation_Inference.md)
- [FastChat](./推理优化框架/FastChat.md)

### 5. 模型服务框架
- [Ray Serve](./模型服务框架/Ray_Serve.md)
- [TorchServe](./模型服务框架/TorchServe.md)
- [TensorFlow Serving](./模型服务框架/TensorFlow_Serving.md)
- [Triton Inference Server](./模型服务框架/Triton_Inference_Server.md)
- [OpenLLM](./模型服务框架/OpenLLM.md)

### 6. 开发工具链
- [Weights & Biases](./开发工具链/Weights_&_Biases.md)
- [MLflow](./开发工具链/MLflow.md)
- [DVC](./开发工具链/DVC.md)
- [Kubeflow](./开发工具链/Kubeflow.md)
- [MLOps工具链](./开发工具链/MLOps工具链.md)

### 7. 特定领域框架
- [LangChain](./特定领域框架/LangChain.md)
- [LlamaIndex](./特定领域框架/LlamaIndex.md)
- [AutoGPT](./特定领域框架/AutoGPT.md)
- [Semantic Kernel](./特定领域框架/Semantic_Kernel.md)
- [Flowise](./特定领域框架/Flowise.md)

## 🎯 学习建议

1. **重点掌握**：Hugging Face生态是当前最主流的大模型开发框架
2. **实践为主**：每个框架都要有实际的项目经验
3. **性能对比**：了解不同框架的性能特点和适用场景
4. **生态整合**：学会将不同框架组合使用

## 📝 学习资源

### 官方文档
- [Hugging Face Documentation](https://huggingface.co/docs)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [DeepSpeed Documentation](https://www.deepspeed.ai/)
- [vLLM Documentation](https://docs.vllm.ai/)

### 教程和示例
- [Hugging Face Course](https://huggingface.co/course)
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [DeepSpeed Examples](https://github.com/microsoft/DeepSpeedExamples)

### 实践项目
- [框架对比实验](./实践项目/框架对比实验/)
- [端到端训练流程](./实践项目/端到端训练流程/)
- [模型服务部署](./实践项目/模型服务部署/)

## 🚀 快速开始

### 环境搭建
```bash
# 安装基础框架
pip install torch transformers accelerate

# 安装分布式训练框架
pip install deepspeed

# 安装推理优化框架
pip install vllm

# 安装开发工具
pip install wandb mlflow
```

### 第一个项目
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载模型和分词器
model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# 文本生成
inputs = tokenizer("Hello, world!", return_tensors="pt")
outputs = model.generate(**inputs, max_length=50)
print(tokenizer.decode(outputs[0]))
```

## 🚀 下一步

完成开发框架学习后，建议进入 [04-实战项目](../04-实战项目/) 模块，通过实际项目巩固所学知识。 