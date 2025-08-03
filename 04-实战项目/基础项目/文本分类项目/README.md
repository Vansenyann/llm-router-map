# 文本分类项目 📝

> 基于BERT的文本分类实战项目，从数据处理到模型部署的完整流程

## 📚 项目概述

本项目实现了一个完整的文本分类系统，使用BERT模型对中文文本进行情感分析和主题分类。项目包含数据处理、模型训练、评估和部署的完整流程。

## 🎯 项目目标

- 掌握BERT模型在文本分类任务中的应用
- 学会使用Hugging Face Transformers进行模型微调
- 理解文本分类的完整技术流程
- 能够部署和优化文本分类模型

## 📁 项目结构

```
文本分类项目/
├── data/                    # 数据目录
│   ├── raw/                # 原始数据
│   ├── processed/           # 处理后数据
│   └── splits/             # 训练/验证/测试集
├── models/                  # 模型目录
│   ├── checkpoints/        # 训练检查点
│   └── final/             # 最终模型
├── src/                    # 源代码
│   ├── data_processing.py  # 数据处理
│   ├── model.py           # 模型定义
│   ├── trainer.py         # 训练器
│   ├── evaluator.py       # 评估器
│   └── inference.py       # 推理脚本
├── notebooks/              # Jupyter笔记本
│   ├── data_exploration.ipynb
│   └── model_analysis.ipynb
├── configs/                # 配置文件
│   └── config.yaml
├── requirements.txt        # 依赖包
├── train.py               # 训练脚本
├── evaluate.py            # 评估脚本
└── predict.py             # 预测脚本
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 创建虚拟环境
python -m venv text_classification_env
source text_classification_env/bin/activate  # Linux/Mac
# 或
text_classification_env\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据准备

```python
# 示例数据格式
data = [
    {
        "text": "这部电影真的很棒，演员表演出色，剧情引人入胜。",
        "label": "positive"
    },
    {
        "text": "服务态度很差，产品质量也不好，非常失望。",
        "label": "negative"
    }
]
```

### 3. 开始训练

```bash
# 训练模型
python train.py --config configs/config.yaml

# 评估模型
python evaluate.py --model_path models/final/

# 预测新文本
python predict.py --model_path models/final/ --text "这个产品很好用"
```

## 📊 核心实现

### 1. 数据处理

```python
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer
import torch

class TextClassificationDataset:
    def __init__(self, tokenizer_name, max_length=128):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.label2id = {"negative": 0, "positive": 1}
        self.id2label = {v: k for k, v in self.label2id.items()}
    
    def load_data(self, file_path):
        """加载数据"""
        df = pd.read_csv(file_path)
        dataset = Dataset.from_pandas(df)
        return dataset
    
    def preprocess_function(self, examples):
        """数据预处理"""
        # 文本编码
        result = self.tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # 标签编码
        if "label" in examples:
            result["labels"] = [self.label2id[label] for label in examples["label"]]
        
        return result
    
    def prepare_dataset(self, dataset):
        """准备数据集"""
        processed_dataset = dataset.map(
            self.preprocess_function,
            batched=True,
            remove_columns=dataset.column_names
        )
        return processed_dataset
```

### 2. 模型定义

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch.nn as nn

class TextClassificationModel:
    def __init__(self, model_name, num_labels=2):
        self.model_name = model_name
        self.num_labels = num_labels
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=num_labels
        )
    
    def forward(self, input_ids, attention_mask, labels=None):
        """前向传播"""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        return outputs
    
    def predict(self, text):
        """预测单条文本"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            predictions = torch.argmax(probs, dim=-1)
        
        return {
            "prediction": predictions.item(),
            "probabilities": probs.tolist()[0]
        }
```

### 3. 训练器

```python
from transformers import Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np

class TextClassificationTrainer:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def compute_metrics(self, pred):
        """计算评估指标"""
        labels = pred.label_ids
        preds = pred.predictions.argmax(-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average='weighted'
        )
        acc = accuracy_score(labels, preds)
        return {
            'accuracy': acc,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }
    
    def train(self, train_dataset, eval_dataset, output_dir="./results"):
        """训练模型"""
        training_args = TrainingArguments(
            output_dir=output_dir,
            learning_rate=2e-5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            num_train_epochs=3,
            weight_decay=0.01,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            push_to_hub=False,
        )
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            compute_metrics=self.compute_metrics,
        )
        
        trainer.train()
        return trainer
```

### 4. 评估器

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

class TextClassificationEvaluator:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def evaluate(self, test_dataset):
        """评估模型"""
        trainer = Trainer(
            model=self.model,
            args=TrainingArguments(output_dir="./temp"),
            tokenizer=self.tokenizer,
        )
        
        predictions = trainer.predict(test_dataset)
        return predictions
    
    def plot_confusion_matrix(self, y_true, y_pred, labels):
        """绘制混淆矩阵"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.show()
    
    def generate_report(self, y_true, y_pred, labels):
        """生成评估报告"""
        report = classification_report(y_true, y_pred, target_names=labels)
        print("Classification Report:")
        print(report)
        return report
```

### 5. 推理服务

```python
from flask import Flask, request, jsonify
import torch

app = Flask(__name__)

class TextClassificationService:
    def __init__(self, model_path):
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model.eval()
    
    def predict(self, text):
        """预测接口"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            predictions = torch.argmax(probs, dim=-1)
        
        return {
            "text": text,
            "prediction": predictions.item(),
            "confidence": probs.max().item(),
            "probabilities": probs.tolist()[0]
        }

# 初始化服务
service = TextClassificationService("models/final/")

@app.route('/predict', methods=['POST'])
def predict():
    """预测接口"""
    data = request.get_json()
    text = data.get('text', '')
    
    if not text:
        return jsonify({"error": "No text provided"}), 400
    
    result = service.predict(text)
    return jsonify(result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

## 📈 性能优化

### 1. 模型压缩

```python
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

def create_distilled_model(teacher_model_path, student_model_name="distilbert-base-chinese"):
    """创建蒸馏模型"""
    teacher_model = AutoModelForSequenceClassification.from_pretrained(teacher_model_path)
    student_model = DistilBertForSequenceClassification.from_pretrained(student_model_name)
    
    return student_model, teacher_model

def distillation_loss(student_logits, teacher_logits, temperature=2.0):
    """蒸馏损失函数"""
    soft_targets = torch.softmax(teacher_logits / temperature, dim=-1)
    student_log_softmax = torch.log_softmax(student_logits / temperature, dim=-1)
    return torch.nn.functional.kl_div(
        student_log_softmax, soft_targets, reduction='batchmean'
    ) * (temperature ** 2)
```

### 2. 批处理优化

```python
def batch_predict(texts, model, tokenizer, batch_size=32):
    """批量预测"""
    results = []
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        )
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            predictions = torch.argmax(probs, dim=-1)
        
        batch_results = [
            {
                "text": text,
                "prediction": pred.item(),
                "confidence": prob.max().item()
            }
            for text, pred, prob in zip(batch_texts, predictions, probs)
        ]
        results.extend(batch_results)
    
    return results
```

## 🔧 部署方案

### 1. Docker部署

```dockerfile
FROM python:3.8-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 5000

CMD ["python", "app.py"]
```

### 2. 模型服务化

```python
import gradio as gr

def create_gradio_interface(model_path):
    """创建Gradio界面"""
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    def predict(text):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            prediction = torch.argmax(probs, dim=-1).item()
            confidence = probs.max().item()
        
        return f"预测: {'正面' if prediction == 1 else '负面'}, 置信度: {confidence:.3f}"
    
    interface = gr.Interface(
        fn=predict,
        inputs=gr.Textbox(label="输入文本"),
        outputs=gr.Textbox(label="预测结果"),
        title="文本情感分析",
        description="输入文本，获得情感分析结果"
    )
    
    return interface

# 启动Gradio界面
interface = create_gradio_interface("models/final/")
interface.launch()
```

## 📊 实验结果

### 1. 性能指标

| 模型 | 准确率 | F1分数 | 精确率 | 召回率 |
|------|--------|--------|--------|--------|
| BERT-Base | 0.89 | 0.88 | 0.90 | 0.87 |
| RoBERTa-Base | 0.91 | 0.90 | 0.92 | 0.89 |
| DistilBERT | 0.87 | 0.86 | 0.88 | 0.85 |

### 2. 训练时间对比

| 模型 | 参数量 | 训练时间 | 推理速度 |
|------|--------|----------|----------|
| BERT-Base | 110M | 1x | 1x |
| RoBERTa-Base | 110M | 1.2x | 1x |
| DistilBERT | 66M | 0.6x | 1.5x |

## 📚 学习资源

### 相关论文
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692)
- [DistilBERT, a distilled version of BERT](https://arxiv.org/abs/1910.01108)

### 扩展项目
- [多标签文本分类](../04-实战项目/进阶项目/多标签分类/)
- [文本分类模型压缩](../04-实战项目/进阶项目/模型压缩/)
- [文本分类在线学习](../04-实战项目/进阶项目/在线学习/)

## 🚀 下一步

完成文本分类项目后，建议：
1. 尝试多标签分类任务
2. 探索模型压缩和优化技术
3. 实践在线学习和增量学习
4. 构建完整的文本分类系统

---

**文本分类是大模型应用的基础，掌握它将为后续学习奠定坚实基础！** 🎯 