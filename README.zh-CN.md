# CamoFlow

[English](README.md) · 简体中文

CamoFlow 只需运行一次速度预测头，就能精修冻结的伪装目标检测器所输出的概率图。推理时，预测头接收解码器特征、初始概率图和时间参数 0。

| 检测器 ID | 输入尺寸 | 解码器特征 | 主检查点 |
|---|---|---|---|
| `zoomnext_b2` | 384², 尺度 0.5/1/1.5 | `hmu_2`, 64 通道 | `camoflow.pth` |
| `zoomnext_b4` | 384², 尺度 0.5/1/1.5 | `hmu_2`, 64 通道 | `camoflow.pth` |
| `sinet_v2` | 352² | `RS3.medium_gra[0]`, 32 通道 | `camoflow.pth` |
| `bgnet` | 416² | `reduce1`, 64 通道 | `camoflow.pth` |
| `birefnet_v2_cod` | 1024² | `decoder.decoder_blocks[3]`, 96 通道 | `camoflow_seed2026.pth` |

## 快速开始

以 ZoomNeXt-B2 为例，配置环境、下载检测器权重并解压仓库内的精修权重后，即可运行单图推理。无需下载训练集或其他模型源码。

| 输出 | 计算方式 |
|---|---|
| `frozen` | 冻结检测器的初始概率 p |
| `full` | 将 p 与预测速度相加，截断至 [0, 1] |
| `controlled` | 0.1 × frozen + 0.9 × full |

## 环境配置

推荐使用 Python 3.10 或 3.11 和 CUDA GPU。以下示例使用 CUDA 12.6，请根据驱动版本选择对应的 PyTorch 安装包。

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

仓库已包含 ZoomNeXt 实现及其 MIT 许可证。使用其他检测器时，只需执行对应的两条命令，也可以用 `--repo` 指定已有源码目录。

```bash
git clone https://github.com/GewelsJI/SINet-V2 third_party/SINet-V2
git -C third_party/SINet-V2 checkout 5b9844c94d10a03b815c7c7039c194166a9a8ba3
git clone https://github.com/thograce/BGNet third_party/BGNet
git -C third_party/BGNet checkout 54e412f5d111075d1d7f59ad8cb01846c38f68f1
git clone https://github.com/ZhengPeng7/BiRefNet-V2 third_party/BiRefNet-V2
git -C third_party/BiRefNet-V2 checkout fe4a684e7fbc2b2740115b5139728d1e6d1364d2
```

根据[权重指南](weights/README.md)下载冻结检测器权重。以 ZoomNeXt-B2 为例，将 `pvtv2-b2-zoomnext.pth` 放入 `weights/`，再校验并解压随仓库提供的精修权重。加载器会检查检测器文件的 SHA-256，并严格匹配模型参数。

```bash
python scripts/verify_weights.py --detector zoomnext_b2
unzip weights/ZoomNeXt-B2-CamoFlow.zip -d weights
```

## 单图推理

```bash
python -m camoflow infer --detector zoomnext_b2 \
  --detector-weights weights/pvtv2-b2-zoomnext.pth \
  --head weights/zoomnext_b2/camoflow.pth \
  --image path/to/image.jpg --output outputs/example.npz
```

将示例路径替换为实际图片路径。输出的 NPZ 文件包含上表中的三张连续概率图，分辨率与检测器输出一致。切换模型时，请同步更换检测器 ID 和对应的权重路径。

### 空间支持（Spatial Support，SS）

在上述命令末尾添加 `--spatial-support`，即可额外保存 `spatial_support` 概率图。原有三张图保持不变。SS 复用同一检查点和同一次前向计算。

设 Δ = full − frozen。在检测器原始网格上，以步长 1 取 7×7 邻域内的 frozen 最大概率。仅当 Δ 为正时，才将 Δ 乘以这个最大值。两个方向都在调整图像尺寸前乘以 α = 0.9。例如，邻域最大值为 0.2 时，+0.1 的修正会增加 0.018，而 −0.1 的修正会减少 0.09。

## 官方测试集评估

按 [ZoomNeXt 数据集指南](https://github.com/lartpang/ZoomNeXt#datasets)下载数据。根据 CSV 清单中相对于 `--data-root` 的图像和掩码路径放置文件或创建符号链接。训练集和开发集固定为 3,232 和 808 张。排除 COD10K 中训练集与测试集完全重复的 7 张图片后，测试集包含 COD10K 2,019 张、CAMO 250 张、CHAMELEON 76 张、NC4K 4,121 张。

```bash
python -m camoflow evaluate --detector zoomnext_b2 \
  --detector-weights weights/pvtv2-b2-zoomnext.pth \
  --head weights/zoomnext_b2/camoflow.pth \
  --head weights/zoomnext_b2/direct.pth \
  --head weights/zoomnext_b2/dice.pth \
  --data-root . --output outputs/zoomnext_b2 --batch-size 4
```

添加 `--spatial-support` 后，每个精修头会多出一组 `Spatial_Support` 结果。`cache` 命令不接受该选项。

评估输出逐图分数和各数据集等权平均值。Exp14 先以 FP16 保存预测，再用原实验的 Pillow/SciPy 兼容实现缩放至标注尺寸，逐图做最小值–最大值归一化并转换为 uint8，最后用 PySODMetrics 1.7.1 和辅助指标评分。BiRefNet 使用原生 OpenCV 做 1024² 预处理，启用 BF16 自动混合精度，在精修前将概率和特征舍入至 FP16。复现其缓存时请使用批大小 1。

## 生成缓存与训练

```bash
python -m camoflow cache --detector zoomnext_b2 \
  --detector-weights weights/pvtv2-b2-zoomnext.pth --data-root . --batch-size 4
python -m training.train_zoomnext_b2 --group camoflow

python -m camoflow cache --detector sinet_v2 \
  --detector-weights weights/SINet_V2_Net_epoch_best.pth --data-root .
python -m training.train_standard --detector sinet_v2 --method camoflow

python -m camoflow cache --detector birefnet_v2_cod \
  --detector-weights weights/BiRefNet-V2-COD-epoch_12.pth --data-root .
python -m training.train_birefnet --method camoflow --seed 2026
```

ZoomNeXt-B4 请用 `--batch-size 1` 生成缓存，与 BGNet 均使用 `training.train_standard` 训练。该训练器也支持 `--method direct` 和 `--method dice`。BiRefNet 支持 direct 和 camoflow，随机种子可选 42、123、2026。四分片缓存可用 `--shard 0` 至 `--shard 3` 分别生成。BiRefNet 完整缓存约占 60 GiB，训练结果保存在 `outputs/`。

默认训练 10 轮，批大小 16，使用 AdamW，学习率 3e-4，权重衰减 1e-4。首轮线性预热，随后采用余弦衰减，梯度范数上限为 1。损失为速度均方误差加 0.1 倍初始状态 Dice 损失。线性路径以 0.3 的概率采样时间 0，其余时间均匀采样。

只使用本地生成且可信的训练缓存。旧入口 `training.train_b2 --group B0_linear_full` 和 `training.train_exp14` 仍可用，输出目录和检查点键名保持兼容。

## 复现与署名

参见[复现结果与限制](REPRODUCIBILITY.md)、[第三方致谢](THIRD_PARTY.md)和[权利声明](NOTICE.md)。
