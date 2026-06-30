# 复现说明

本文档用于说明如何复现 `ViT-Experiments` 中的主要实验。

---

## 1. 环境准备

建议使用 Python 3.x，并安装以下依赖：

```bash
pip install torch torchvision numpy matplotlib scikit-learn seaborn
```

如果你要生成报告图或者使用额外脚本，也可以补充安装其它依赖。

---

## 2. 数据准备

项目支持多种数据集配置，包括：

- MNIST
- FashionMNIST
- SVHN
- CIFAR-10
- CIFAR-100

数据集会在运行时自动下载到配置文件中指定的 `data_path`。

如果你已经有本地数据，也可以直接修改 `src/configs/*.json` 中的路径配置。

---

## 3. 基础训练

### 使用默认配置训练

```bash
python src/main.py --config src/configs/baseline.json
```

### 切换到 CIFAR-10

```bash
python src/main.py --config src/configs/cifar10.json
```

### 训练 RoPE 版本

```bash
python src/main.py --config src/configs/vit_rope.json
```

---

## 4. 对比实验

### 位置编码对比

```bash
python src/main.py --config src/configs/vit_learned_pe.json
python src/main.py --config src/configs/vit_sinusoidal.json
python src/main.py --config src/configs/vit_rope.json
```

### CNN baseline

```bash
python src/main.py --config src/configs/cnn_baseline.json
```

### 知识蒸馏

```bash
python src/main.py --config src/configs/distill_cifar10.json
```

### CutMix

```bash
python src/main.py --config src/configs/cifar10_cutmix.json
```

---

## 5. 结果分析

### 注意力可视化

```bash
python src/visualize_attention.py
```

### CIFAR-10 注意力可视化

```bash
python src/visualize_attention_cifar10.py
```

### 错误分析

```bash
python src/error_analysis.py
```

### 预测样本展示

```bash
python src/test_predictions.py
python src/test_cifar10_predictions.py
```

---

## 6. 结果产出位置

训练和测试生成的结果通常会保存在：

- `results/`
- `outputs/`
- `model/`

如果你准备公开 GitHub 仓库，建议只保留少量精选图到 `assets/`，不要把所有中间结果都提交上去。

---

## 7. 复现建议

为了避免不同实验互相覆盖，建议每次只改一个配置项，保持变量单一。

推荐顺序：

1. 跑 baseline
2. 跑位置编码对比
3. 跑 CNN baseline
4. 跑蒸馏
5. 跑 CutMix
6. 最后做可视化和错误分析

---

## 8. 常见问题

### Q1：训练时间太长怎么办？

可以先用更少的 epoch 做 smoke test，确认流程没问题后再跑完整实验。

### Q2：结果和文档不一致怎么办？

以最新的 `results/` 和实验日志为准，必要时更新 `report.md`。

### Q3：我只想演示模型结构，不想完整训练怎么办？

可以先跑小配置，例如更少的 epoch 或更小的数据集，先确认代码能正常运行。

