# Vision Transformer 从零实现与实验分析报告

> 研 0 学习汇报 · 沈航 · 导师：邱虹坤  
> 2026 年 5 月

---

## 1. 背景与目标

### 1.1 项目概述

本项目从零实现了 Vision Transformer (ViT)，参考论文 *An Image is Worth 16x16 Words* (Dosovitskiy et al., 2021)，以及 RoPE 位置编码 (*RoFormer*, Su et al., 2023) 和知识蒸馏 (*DeiT*, Touvron et al., 2021)。所有代码均用 PyTorch 手写，不使用预训练模型。

### 1.2 实验设计

围绕四个维度展开对比：
- **位置编码**：Learned PE vs Sinusoidal PE vs RoPE（三种方案对比）
- **模型架构**：ViT vs CNN，以及消融实验（单头、少层）
- **知识蒸馏**：Teacher-Student 框架，蒸馏 vs 直接训练
- **数据增强**：CutMix 增强对 ViT 的影响

### 1.3 实验平台

训练环境：CPU (Windows)，PyTorch，无 GPU 加速。共完成 11 组实验。

---

## 2. 实验一：ViT 注意力可视化

### 2.1 实验方法

使用训练好的 ViT（CIFAR-10，Learned PE，64 维，4 层，4 头），对测试集样本提取最终层 CLS Token 对各 Patch 的注意力权重，以热力图叠加原图展示。

### 2.2 结果

![注意力热力图](results/figures/attention_cifar10.png)

CIFAR-10 测试集 3 个样本（飞机、鸟、卡车）的注意力热力图。飞机和卡车分类正确，鸟类被误判为马。从热力图可以看出：
- 正确分类的样本：注意力集中于物体主体区域
- 错误分类的样本：注意力分散在背景区域

### 2.3 MNIST 错误分析

在 MNIST 测试集上（99.14% 准确率），86 个错误中 24.4% 为 "4↔9" 混淆，这与人类也容易混淆 4 和 9 的手写体一致。

![错误分析](results/error_analysis.png)

---

## 3. 实验二：位置编码对比

### 3.1 实验设置

| 配置 | 位置编码 | 描述 |
|------|---------|------|
| Learned PE | 可学习参数 | ViT 原文方案 |
| Sinusoidal PE | 固定正弦编码 | Transformer 原文方案 |
| RoPE | 旋转位置编码 | RoFormer 方案，作用于 Q/K 注意力 |

三组均使用相同架构：embed_dim=64，4 层，4 头，CIFAR-10，50 epochs。

### 3.2 结果

| 位置编码 | Best Test Acc | 参数量 |
|---------|--------------|--------|
| **Learned PE** | **74.23%** | 210,058 |
| RoPE | 70.89% | 210,058 |
| Sinusoidal PE | 66.62% | 142,026 |

![位置编码对比](comparison.png)

### 3.3 分析

- Learned PE 在小数据集上表现最优（74.23%），说明在样本充足（CIFAR-10 50K 训练）的前提下，模型能学到有意义的空间位置
- RoPE（70.89%）比 Sinusoidal（66.62%）好 4.27%，验证了旋转编码优于传统正弦编码
- Sinusoidal PE 参数量最少（无学习参数），但精度最低，说明固定编码缺乏灵活性

---

## 4. 实验三：CNN vs ViT + 知识蒸馏

### 4.1 CNN 基线

| 模型 | 架构 | Test Acc | 参数量 |
|------|------|----------|--------|
| **CNN** | Conv-BN-ReLU-MaxPool ×2 + GAP | **83.59%** | 374,282 |
| ViT (Learned PE) | 64d, 4 层, 4 头 | 74.23% | 210,058 |

CNN 在 CIFAR-10 上以 83.59% 领先 ViT 9.36 个百分点。分析原因：
- CIFAR-10 图像小（32×32），CNN 的局部感受野归纳偏置天然适合
- ViT 的 Patch Embedding 在小图上信息损失较大
- 这也与原论文结论一致：ViT 在大规模数据上（ImageNet-21K）预训练后才展现优势

### 4.2 知识蒸馏

| 模型 | 架构 | 参数 | Test Acc |
|------|------|------|----------|
| Teacher | 192d, 6 层, 6 头 | ~900K | **82.51%** |
| Student (蒸馏) | 128d, 4 层, 4 头 | ~450K | **81.16%** |
| Student (直接训练) | 128d, 4 层, 4 头 | ~450K | 80.35% |

蒸馏损失：`L = α·CE(student, y) + (1-α)·KL(student/T, teacher/T)·T²`，α=0.5，T=4.0。

### 4.3 分析

- Teacher（82.51%）与 CNN（83.59%）接近，说明加大 ViT 容量后可以追上 CNN
- 蒸馏 Student（81.16%）vs 直接训练（80.35%），蒸馏带来 +0.81% 提升
- 提升幅度有限，因为 CIFAR-10 数据量较小，Student 从数据本身已经能学到较好的表示
- 蒸馏 Student（81.16%）非常接近 Teacher（82.51%），仅差 1.35%，说明 128 维的 Student 成功压缩了 Teacher 的知识

---

## 5. 实验四：数据增强消融

### 5.1 实验设置

两组 CIFAR-10 ViT (64d/4 层) 对比：
- 基线（RandAugment）：已有随机裁剪、水平翻转、RandAugment
- +CutMix：在上述基础上增加 CutMix（α=1.0，50% 概率应用）

### 5.2 结果

| 配置 | Test Acc |
|------|----------|
| 基线 (RandAugment) | **74.23%** |
| 基线 + CutMix | 72.27% |

### 5.3 分析

加入 CutMix 后精度下降 1.96%。可能原因：
- 模型容量较小（64 维），过强的正则化反而限制了学习能力
- CutMix 混合图像可能破坏 CIFAR-10 小图中的关键局部细节
- 文献中 CutMix 通常在更大模型和更长训练中才展现增益

---

## 6. 实验五：架构消融

### 6.1 实验设置

| 实验 | 变化 | 基线对比 |
|------|------|---------|
| 单头消融 | 注意力头数 1 → 4 | Learned PE (4 头) |
| 少层消融 | 编码器层数 2 → 4 | Learned PE (4 层) |

### 6.2 结果

| 配置 | Test Acc |
|------|----------|
| Learned PE (4 头, 4 层) | **74.23%** |
| 单头 (1 头, 4 层) | 72.27% |
| 少层 (4 头, 2 层) | 68.29% |

### 6.3 分析

- 单头消融：精度下降仅 1.96%，说明在 CIFAR-10 这种简单数据上，单头注意力已经足够提取特征
- 少层消融：精度下降 5.94%，说明层数对 ViT 更为关键——更深的网络能构建更丰富的层次化表示
- 层数比头数更影响 ViT 的性能

---

## 7. 总结与收获

### 7.1 核心结论

1. **CNN 在小图上仍有优势**：CNN (83.59%) > 同规模 ViT (74.23%)，归纳偏置在小数据上起作用
2. **位置编码排名**：Learned PE > RoPE > Sinusoidal PE，可学习的编码在小数据集上最优
3. **蒸馏有效但有限**：大 ViT 可达 82.51%，蒸馏到小模型仍有 81.16%，但小数据集上蒸馏增益不显著
4. **层数 > 头数**：减少层数损失 5.94%，减少头数仅损失 1.96%
5. **CutMix 在小模型上效果有限**：强正则化在容量不足时可能反向影响性能
6. **MNIST 上 ViT 接近完美**：99.14%，证明 ViT 在简单数据上仍然有效

### 7.2 个人学习收获

通过本项目，我完整实践了：
- Vision Transformer 从零实现：Patch Embedding、Multi-Head Self-Attention、位置编码
- 三种位置编码方案的理解与实现
- 知识蒸馏框架的搭建和损失函数设计
- 消融实验方法论：控制变量、系统对比、得出结论

### 7.3 不足与后续方向

- 缺乏 GPU 导致训练轮数受限（50 epochs），更长时间训练效果可能更好
- 未包含 ImageNet 等大数据集，ViT 的真正优势未充分展示
- 可进一步尝试混合架构（如 Hybrid ViT with CNN stem）

---

## 附录：完整实验数据

| # | 实验 | Config | Test Acc | 参数量 | 耗时 |
|---|------|--------|----------|--------|------|
| 1 | CNN 基线 | cnn_baseline | 83.59% | 374K | 1h46min |
| 2 | Teacher | teacher_cifar10 | 82.51% | ~900K | 5h47min |
| 3 | 蒸馏 Student | distill_cifar10 | 81.16% | ~450K | 4h48min |
| 4 | 直接 Student | student_cifar10 | 80.35% | ~450K | 2h30min |
| 5 | Learned PE | vit_learned_pe | 74.23% | 210K | 1h47min |
| 6 | 消融-单头 | ablation_single_head | 72.27% | — | 1h10min |
| 7 | CutMix | cifar10_cutmix | 72.27% | 210K | 1h41min |
| 8 | RoPE | vit_rope | 70.89% | 210K | 2h01min |
| 9 | 消融-少层 | ablation_fewer_layers | 68.29% | — | 1h07min |
| 10 | Sinusoidal PE | vit_sinusoidal | 66.62% | 142K | 1h42min |
| 11 | MNIST 基线 | baseline | 99.14% | 210K | 48min |

**总实验时间**：约 26 小时（全部在 CPU 上完成）
