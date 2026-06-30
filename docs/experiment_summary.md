# 实验总结

本文档用于快速概括 `ViT-Experiments` 的主要实验设计和结论。

---

## 1. 项目目标

本项目的目标不是只实现一个 Vision Transformer，而是建立一个可配置、可复现的实验框架，用来比较不同结构和训练策略对视觉分类任务的影响。

---

## 2. 主要实验

### 2.1 位置编码对比

对比三种位置编码方式：

- Learned Positional Encoding
- Sinusoidal Positional Encoding
- RoPE

### 2.2 模型结构对比

对比不同模型：

- ViT from scratch
- PyTorch `TransformerEncoder` 版本
- CNN baseline
- ConViT

### 2.3 训练策略对比

对比不同训练与优化策略：

- Knowledge Distillation
- CutMix
- RandomAffine 等增强策略

---

## 3. 关键结论

### 3.1 小规模数据集上 CNN 仍然有优势

在 CIFAR-10 这类小规模图像分类任务上，CNN baseline 的表现优于小型 ViT，说明 CNN 的局部归纳偏置在小数据场景下依然有效。

### 3.2 Learned PE 在小数据集上表现较好

在对比的三种位置编码中，Learned Positional Encoding 整体表现最好，说明可学习的位置表示在当前任务设置下更灵活。

### 3.3 知识蒸馏带来稳定收益

Student 模型通过蒸馏相比直接训练有小幅提升，说明 teacher 的软标签可以帮助学生模型学习更稳定的表示。

### 3.4 CutMix 并非总是增益

在当前小型 ViT 设置下，CutMix 没有稳定带来提升，提示增强策略的收益与模型容量、数据规模和训练轮数都有关。

### 3.5 模型层数比单纯增加注意力头更敏感

消融结果显示，层数变化带来的性能影响比单纯调整头数更明显，说明深度对当前 ViT 设置更关键。

---

## 4. 可解释性分析

项目还实现了：

- Attention heatmap
- 错误样本分析
- 混淆矩阵可视化

这些工具用于观察模型关注区域、识别易混淆类别，并帮助解释模型性能差异。

---

## 5. 适合写进简历的总结

你可以把这个项目概括为：

- 从零实现 Vision Transformer，并完成位置编码、蒸馏、CutMix 和 CNN baseline 的消融实验
- 构建配置化训练与结果分析流程，支持注意力可视化、错误分析和实验复现
- 通过对比实验验证不同结构和策略在小规模视觉任务上的性能差异

---

## 6. 后续可扩展方向

- 增加更大规模数据集实验
- 尝试 Hybrid ViT + CNN Stem
- 加入更完整的训练评测和日志系统
- 尝试更多模型压缩与加速方法

