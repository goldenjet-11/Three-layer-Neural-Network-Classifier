# EuroSAT MLP Classifier

三层神经网络（MLP）分类器，用于 EuroSAT 遥感图像数据集的土地覆盖分类。

## 项目概述

本项目从零实现了一个三层全连接神经网络（MLP）分类器，使用纯 NumPy 实现自动微分与反向传播，不依赖任何深度学习框架（PyTorch、TensorFlow、JAX等）。

### 10个土地覆盖类别

- AnnualCrop（一年生作物）
- Forest（森林）
- HerbaceousVegetation（草地植被）
- Highway（高速公路）
- Industrial（工业用地）
- Pasture（牧场）
- PermanentCrop（永久性作物）
- Residential（住宅区）
- River（河流）
- SeaLake（海洋/湖泊）

## 环境依赖

```
Python >= 3.8
NumPy >= 1.20
Pillow >= 8.0
Matplotlib >= 3.3
```

安装依赖：

```bash
pip install numpy pillow matplotlib
```

## 项目结构

```
deep_learning/
├── EuroSAT_RGB/                    # 数据集
├── src/                            # 源代码
│   ├── __init__.py
│   ├── data_loader.py              # 数据加载与预处理
│   ├── model.py                    # MLP模型定义与反向传播
│   ├── optimizer.py                # SGD优化器与学习率调度
│   ├── trainer.py                  # 训练循环
│   ├── evaluator.py                # 测试评估
│   ├── hyperparameter_search.py    # 超参数搜索
│   └── visualization.py            # 可视化工具
├── saved_models/                   # 保存的模型权重
├── results/                        # 实验结果
├── main_train.py                   # 训练入口
├── main_test.py                    # 测试入口
├── main_search.py                  # 超参数搜索入口
└── README.md
```

## 使用方法

### 1. 训练模型

```bash
python main_train.py \
    --data_dir EuroSAT_RGB \
    --hidden_dim 256 \
    --activation relu \
    --learning_rate 0.01 \
    --reg_lambda 0.001 \
    --batch_size 64 \
    --epochs 100
```

**训练参数说明**：

| 参数 | 默认值 | 说明 |
|-----|-------|-----|
| `--hidden_dim` | 256 | 隐藏层维度 |
| `--activation` | relu | 激活函数 (relu/sigmoid/tanh) |
| `--learning_rate` | 0.01 | 初始学习率 |
| `--reg_lambda` | 0.001 | L2正则化强度 |
| `--batch_size` | 64 | Mini-batch 大小 |
| `--epochs` | 100 | 训练轮数 |
| `--decay_type` | step | 学习率衰减策略 |

### 2. 测试模型

```bash
python main_test.py \
    --data_dir EuroSAT_RGB \
    --model_path saved_models/best_model.npz \
    --hidden_dim 256
```

### 3. 超参数搜索

**Grid Search**：
```bash
python main_search.py \
    --method grid \
    --epochs 50 \
    --learning_rates 0.001 0.01 0.1 \
    --hidden_dims 128 256 512 \
    --reg_lambdas 0.0001 0.001 0.01
```

**Random Search**：
```bash
python main_search.py \
    --method random \
    --n_trials 30 \
    --epochs 50
```

## 模型规格

### 网络结构

```
三层全连接神经网络 (MLP)

输入层     →    隐藏层1    →    隐藏层2    →    输出层
(12288)         (hidden_dim)      (hidden_dim)         (10)
```

### 激活函数

- **ReLU**: f(x) = max(0, x)
- **Sigmoid**: f(x) = 1/(1+e^(-x))
- **Tanh**: f(x) = (e^x - e^(-x))/(e^x + e^(-x))

### 优化器

- **SGD**: 随机梯度下降
- **Learning Rate Decay**: Step / Exponential / Cosine Annealing
- **Early Stopping**: 防止过拟合

## 输出结果

训练和测试完成后，结果保存在 `results/` 目录下：

| 文件 | 说明 |
|-----|-----|
| `training_curves.png` | 训练/验证 Loss 和 Accuracy 曲线 |
| `first_layer_weights.png` | 第一层隐藏层权重可视化 |
| `confusion_matrix.png` | 混淆矩阵热力图 |
| `error_samples.png` | 错例可视化 |
| `error_analysis.txt` | 错例分析报告 |

## 技术亮点

1. **纯 NumPy 实现**：所有矩阵运算和自动微分均使用 NumPy 实现
2. **手动反向传播**：自行推导并实现 ReLU、Sigmoid、Tanh、Softmax 的反向传播
3. **数值稳定性**：Softmax 使用 log-sum-exp 技巧避免溢出
4. **L2 正则化**：在梯度计算中加入 Weight Decay 项
5. **学习率衰减**：支持 Step、Exponential、Cosine Annealing 三种策略

## 注意事项

- 数据集路径可通过 `--data_dir` 参数指定
- 模型权重保存为 `.npz` 格式
- 测试时需确保 `--hidden_dim`、`--activation` 等参数与训练时一致
- 超参数搜索会产生大量训练任务，请合理设置搜索空间

## 模型权重与实验报告

### 预训练模型权重

| 文件 | 说明 | 下载链接 |
|-----|------|---------|
| `best_model.npz` | 最优模型权重 | **[Google Drive链接 - 待补充]** |

### 实验报告

详细实验报告（PDF格式）包含：
- 训练/验证 Loss 曲线
- 验证集 Accuracy 曲线
- 第一层权重可视化及分析
- 混淆矩阵结果
- 错例分析与讨论

**实验报告下载链接**: **[待补充]**

### GitHub 仓库

代码已开源至 GitHub：

**仓库链接**: **[https://github.com/你的用户名/你的仓库名 - 待补充]**

---

## 更新日志

- 2026-04-26: 初始版本完成
