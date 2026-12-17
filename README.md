# Demo1 · 基于 BERT 的今日头条新闻分类

## 一、项目简介

本项目基于 Hugging Face Transformers 库和 PyTorch，使用 [bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese) 预训练模型完成中文新闻文本分类任务。

项目采用 BERT 提取文本特征，并自定义 Dropout 和全连接分类层，实现今日头条新闻标题的 **15 类单标签分类**。同时，使用 SwanLab 记录训练过程，并对不同超参数进行对比实验。

可以按照以下步骤运行本项目：

1. **下载预训练模型**：前往 Hugging Face 下载 `bert-base-chinese` 预训练模型文件，放入项目根目录下的 `bert-base-chinese/` 文件夹。
2. **准备数据集**：准备今日头条训练集、验证集和测试集，并放入 `data/` 目录；标签映射文件为 `data/label_map.json`。
3. **修改配置文件**：打开 `configs/bert_config.json`，根据本地环境修改模型路径、数据集路径及相关超参数。
4. **安装依赖并运行**：安装 `requirements.txt` 中的依赖，运行 `preprocess.py` 完成数据预处理，再运行 `train.py` 即可开始模型训练。

本项目在 macOS MPS 环境下完成训练，最终测试集准确率达到 **83.55%**。

- **数据集规模**：训练集 3,000 条、验证集 1,000 条、测试集 1,064 条；仅使用新闻标题，不拼接关键词。
- **实验记录**：[点击查看 SwanLab 全部实验结果](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/v1/8gwjhf/runs)。训练曲线、各轮验证指标、测试结果及超参数对比实验均已上传至 SwanLab，已开放访问权限，可直接点击链接查看，无需在 README 中重复放置截图。

## 二、环境与运行

实验环境为 macOS、Python 3.11 和 PyTorch MPS。将本地模型放入 `bert-base-chinese/`，将数据文件放入 `data/`，在项目根目录执行：

```bash
python -m pip install -r requirements.txt
python preprocess.py
swanlab login
python train.py
```

仅在本地运行时，将 `use_swanlab` 设为 `false` 并跳过登录。每次更换实验配置时使用不同的 `experiment_name`，避免覆盖已有结果。

## 三、项目结构

```text
bert-toutiao-classification/
├── configs/bert_config.json   # 数据路径和超参数
├── bert-base-chinese/         # 本地模型和词表
├── data/                      # train_3k.txt、dev_1k.txt、test_1k.txt、label_map.json
├── preprocess.py              # 解析原始数据，生成标签映射
├── dataset.py                 # Dataset、批量分词和 DataLoader
├── model.py                   # BERT 和分类头
├── utils.py                   # 配置、随机种子、设备和目录
├── train.py                   # 训练、验证、早停、测试及 SwanLab 记录
├── requirements.txt
└── output/                    # 模型权重、实验配置、分类报告和混淆矩阵
```

## 四、实验配置

以 `bert-optimized` 为基准，每次调整一个配置项。优化器为 AdamW，损失函数为交叉熵。各组固定最大序列长度 128、权重衰减 0.01、梯度裁剪上限 1.0、随机种子 42。验证准确率连续两轮未超过历史最高值时早停。

| 配置项                 |  基准组 | 对比取值      |  最终配置 |
| ------------------- | ---: | --------- | ----: |
| BERT 学习率 `bert_lr`  | 2e-5 | 1e-5、3e-5 |  2e-5 |
| 分类层学习率 `fc_lr`      | 1e-4 | 5e-5、5e-4 |  1e-4 |
| 批次大小 `batch_size`   |   16 | 8、32      |    16 |
| 分类头 `dropout`       |  0.1 | 0.2、0.3   |   0.1 |
| 预热比例 `warmup_ratio` |  0.1 | 0、0.2     | **0** |
| 最大训练轮数 `epochs`     |    6 | 10        |     6 |

## 五、实验结果

按验证准确率选择每组权重，持平时保留较早的一轮。表中验证和测试指标均对应所选权重，F1 为 15 类宏平均。下表列出各组实验的核心指标；完整训练过程、指标变化曲线及实验配置可通过 [SwanLab 实验结果总览](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/v1/8gwjhf/runs) 查看，点击实验名也可查看对应的单次运行记录。

| 实验                                                                                     | 最优轮 / 实际轮数 | 验证 Acc |  验证 F1 | 验证 Loss | 测试 Acc |  测试 F1 | 测试 Loss |
| -------------------------------------------------------------------------------------- | ---------: | -----: | -----: | ------: | -----: | -----: | ------: |
| [bert-optimized](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/runs/zdku9scq)   |      5 / 6 | 84.10% | 0.8293 |  0.8171 | 83.93% | 0.8235 |  0.8347 |
| [bert-lr-1e-5](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/runs/7ip56r26)     |      3 / 5 | 84.00% | 0.8180 |  0.6238 | 82.61% | 0.8049 |  0.6260 |
| [bert-lr-3e-5](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/runs/r8u96tjq)     |      2 / 4 | 82.90% | 0.8174 |  0.6551 | 81.11% | 0.7922 |  0.6811 |
| [bert-bs-8](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/runs/9uhu1mfm)        |      3 / 5 | 83.10% | 0.8180 |  0.8374 | 82.24% | 0.8108 |  0.9028 |
| [bert-bs-32](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/runs/x30hd2de)       |      2 / 4 | 83.30% | 0.8160 |  0.5959 | 82.80% | 0.8112 |  0.6169 |
| [bert-dropout-0.2](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/runs/8b9bux2x) |      6 / 6 | 83.80% | 0.8320 |  0.8800 | 83.55% | 0.8231 |  0.8697 |
| [bert-dropout-0.3](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/runs/sv865t0i) |      6 / 6 | 84.30% | 0.8361 |  0.8667 | 83.18% | 0.8177 |  0.8626 |
| [bert-fc-lr-5e-5](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/runs/dd1kn2yv)  |      3 / 5 | 83.20% | 0.7839 |  0.6769 | 83.18% | 0.8077 |  0.6962 |
| [bert-fc-lr-5e-4](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/runs/4cb21wrt)  |      5 / 6 | 83.40% | 0.8231 |  0.9057 | 83.08% | 0.8110 |  0.8960 |
| [bert-warmup-0](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/runs/0k132u5s)    |      3 / 5 | 84.60% | 0.8258 |  0.6860 | 83.55% | 0.8229 |  0.7100 |
| [bert-warmup-0.2](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/runs/40nevhs2)  |      5 / 6 | 83.50% | 0.8204 |  0.8184 | 83.65% | 0.8214 |  0.8097 |
| [bert-epochs-10](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/runs/ee2xm6hx)   |      3 / 5 | 83.80% | 0.8164 |  0.6909 | 82.52% | 0.8066 |  0.7031 |

**最终选择无预热组。** 该组在验证集上比基准组多判对 5 条，测试集上少判对 4 条。基准组测试准确率最高（83.93%），选模仍沿用验证集标准。[bert-final1](https://swanlab.cn/@wangluyao0218/bert-toutiao-Demo1/runs/wqwzvjbe) 使用无预热配置重新训练，复现了第 3 轮验证准确率 84.60%、测试准确率 83.55% 和测试 Macro-F1 0.8229。

## 六、超参数分析

### 1. BERT 学习率

将学习率从 1e-5 提高到 2e-5、3e-5，首轮训练准确率依次为 46.60%、54.50%、56.40%。3e-5 组起步最快，但验证准确率在第 2 轮达到 82.90% 后连续下降，第 4 轮早停。2e-5 组的最佳验证准确率为 84.10%，只比 1e-5 组多判对 1 条。两组差距很小，1e-5 组所选轮次的验证损失还更低（0.6238 对 0.8171）。

### 2. 分类层学习率

固定 BERT 学习率为 2e-5。分类层学习率从 5e-5 提高至 1e-4、5e-4 时，首轮训练损失依次降至 1.5835、1.5455、1.4429。到第 5 轮，5e-4 组的训练损失已降至 0.0369，验证损失却升至 0.9057，验证准确率比基准组低 0.70 个百分点。加快分类层更新改善了训练集拟合，验证集表现以 1e-4 最好。

### 3. Batch Size

| 批次大小 | 每轮更新次数 | 每轮训练耗时 | 首轮训练 Acc |   最佳验证 Acc |
| ---: | -----: | -----: | -------: | ---------: |
|    8 |    375 | 约 87 秒 |   58.97% |     83.10% |
|   16 |    188 | 约 62 秒 |   54.50% | **84.10%** |
|   32 |     94 | 约 49 秒 |   48.00% |     83.30% |

在本机上，批次从 8 增至 32，每轮训练耗时缩短约 44%。同样遍历 3,000 条新闻，批次为 8 时的更新次数约为 32 时的 4 倍，首轮训练准确率也更高。比较曲线时应按 Epoch 对齐，相同 Step 下各组看过的样本数量不同。批次 16 的验证准确率最高，批次 32 的单轮耗时最短。

### 4. Dropout

仅调整 CLS 向量进入分类层前的 Dropout。取值为 0.1、0.2、0.3 时，三组验证损失都在第 2 轮最低，到第 6 轮分别升至 0.8520、0.8800、0.8667。0.3 组的验证准确率比基准组提高 0.20 个百分点，所选轮次的验证 Macro-F1 达到全部 12 组中最高的 0.8361。三组末轮训练准确率均超过 98%，增大分类头 Dropout 后仍有过拟合迹象。

### 5. Warmup Ratio

| 预热比例 | 预热步数 | 首轮训练 Acc | 首轮验证 Acc |   最佳验证 Acc | 最优轮次 |
| ---: | ---: | -------: | -------: | ---------: | ---: |
|    0 |    0 |   68.60% |   83.20% | **84.60%** |    3 |
|  0.1 |  112 |   54.50% |   81.90% |     84.10% |    5 |
|  0.2 |  225 |   45.20% |   81.40% |     83.50% |    5 |

无预热组从峰值学习率开始线性衰减。0.2 组在第一轮结束时只完成了 188 步，仍处于预热阶段。两组首轮训练准确率相差 23.40 个百分点，最佳验证准确率仅相差 1.10 个百分点。预热比例对前期学习进度的影响更明显，本次无预热组更早达到最高验证准确率。

### 6. Epochs 与早停

最大轮数从 6 提高至 10，计划更新次数由 1,128 增至 1,880，预热步数由 112 增至 188。10 轮组在第 3 轮达到 83.80%，随后两轮为 81.40% 和 82.90%，第 5 轮早停。实际只更新 940 次，比基准组少 188 次。修改轮数上限也改变了学习率调度周期，因此这次比较只能说明两种训练计划的表现，无法判断跑满 10 轮的效果。
