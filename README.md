## 气泡音检测（Creaky Voice / Vocal Fry）

本项目使用传统机器学习模型（默认 `random_forest`）对音频帧进行二分类，并在后处理中将帧级概率转换为**气泡音段**。

---

## 1. 数据准备

### 1.1 训练/交叉验证数据目录
使用 `--data_dir <DIR>`（或 `batch_eval --input_dir <DIR>`）时，目录中需要存在配对文件：

- 音频：`*.wav`
- 标注：与音频同名的 `*.TextGrid`

TextGrid 需要包含 `creaky` 层；缺失会报错（例如：`在 TextGrid 中未找到 'creaky' 层`）。

### 1.2 可选：外部 F0 特征
如需启用 F0 特征：

- 添加参数：`--use_f0 --f0_dir <F0_DIR>`
- `<F0_DIR>` 下存放与音频对应的 F0 文件，文件名格式（按代码约定）：`歌名.f0.npy`

**注意**：训练与推理必须使用相同的特征开关（见第 2 节），否则会出现特征维度不一致（例如 StandardScaler 提示期待 64 维、实际 54 维）。

---

## 2. 特征开关（必须与训练保持一致）

当前特征按组控制：

### 2.1 特征模式（--feature_mode）

支持两种特征提取模式：

- **frame（默认）**：传统帧级特征，约 43~64 维
  - MFCC 相关（始终启用）：MFCC + Δ + ΔΔ + 窗级统计
  - 额外特征（默认启用）：RMS、谱特征、时域特征、HNR 等
  - F0 特征（可选）：通过 `--use_f0 --f0_dir` 启用

- **image（图像特征）**：基于 log-mel 频谱图的 HOG/LBP 特征
  - 以每帧为中心，取前后 15 帧（共 31 帧，约 310ms）构成 patch
  - 对 patch 提取 HOG（方向梯度直方图）和 LBP（局部二值模式）特征
  - 适合检测 mel 谱上有明显视觉特征的气泡音
  - **需要额外安装**：`pip install scikit-image`

使用图像特征模式：

```bash
# 训练
python main.py train --data_dir data --feature_mode image

# 交叉验证
python main.py cv --data_dir data --feature_mode image --sweep_threshold

# 推理
python main.py infer --audio test.wav --feature_mode image
```

**注意**：训练和推理必须使用**相同的 feature_mode**，否则特征维度不一致会报错。

### 2.2 其他特征开关

- **MFCC 相关特征**：始终启用
- **F0 特征组**：通过 `--use_f0 --f0_dir` 启用（仅 frame 模式有效）
- **额外特征组（除 MFCC/F0 外）**：默认启用（仅 frame 模式有效）
  - 关闭额外特征：`--no_extra`
  - （默认启用的参数名为 `--use_extra`，一般不需要手动写）

---

## 3. 常用命令

### 3.1 训练（train）
训练会：加载数据 → 平衡数据（负类下采样 + 可选增强/SMOTE）→ 标准化 → 训练模型 → 保存模型。

```bash
python main.py train --data_dir data --neg_ratio 5 --use_f0 --f0_dir pitch
```

关闭额外特征（只用 MFCC + 可选 F0）：

```bash
python main.py train --data_dir data --neg_ratio 5 --use_f0 --f0_dir pitch --no_extra
```

输出模型到指定目录：

```bash
python main.py train --data_dir data --output_dir models_out
```

训练子命令支持的模型类型：`random_forest`（默认）、`extra_trees`、`logistic`、`svm`

> 说明：`train` **不接受** `--threshold`（阈值只用于推理/评估阶段的段生成与指标统计）。

### 3.2 交叉验证（cv）
按歌曲分组的 K-Fold，输出帧级/段级指标汇总，可用于选择阈值。

```bash
python main.py cv --data_dir data --folds 5 --neg_ratio 5 --use_f0 --f0_dir pitch
```

指定固定阈值评估：

```bash
python main.py cv --data_dir data --threshold 0.80
```

扫多个阈值并自动选择段级 F1 最优者：

```bash
python main.py cv --data_dir data --threshold_sweep 0.6 0.7 0.75 0.8 0.85 0.9
```

或使用预置范围自动扫描：

```bash
python main.py cv --data_dir data --sweep_threshold
```

#### 多模型对比（--compare_models）

一次性跑完所有支持的分类器，输出对比结果，自动推荐最优模型：

```bash
python main.py cv --data_dir data --compare_models
```

支持的分类器：
- `random_forest`：随机森林（默认，适合帧级特征）
- `extra_trees`：ExtraTrees（更“激进”，召回可能更高）
- `logistic`：逻辑回归（**图像特征推荐**）
- `svm`：线性 SVM（**图像特征推荐**）

图像特征模式下推荐使用 `logistic` 或 `svm`：

```bash
# 一次性对比所有模型（图像特征）
python main.py cv --data_dir data --feature_mode image --compare_models

# 单独跑 logistic（图像特征推荐）
python main.py cv --data_dir data --feature_mode image --model logistic
```

### 3.3 推理（infer）：输出 TextGrid
对单个音频进行检测，输出 `*_creaky.TextGrid`（默认同目录）。

```bash
python main.py infer --audio test.wav --threshold 0.80 --use_f0 --f0_dir pitch
```

指定输出路径：

```bash
python main.py infer --audio test.wav --output result.TextGrid
```

### 3.4 评估（eval）：对比标注 TextGrid
对单个音频 + 标注进行评估，输出帧级/段级指标。

```bash
python main.py eval --audio test.wav --textgrid test.TextGrid --threshold 0.80 --use_f0 --f0_dir pitch
```

### 3.5 批量推理（batch）
对目录内所有 `*.wav` 生成预测 TextGrid：

```bash
python main.py batch --input_dir ./audios --output_dir ./results --use_f0 --f0_dir pitch
```

### 3.6 批量评估（batch_eval）
对目录内所有 `*.wav` + 同名 `*.TextGrid` 汇总指标：

```bash
python main.py batch_eval --input_dir ./data --threshold 0.80 --use_f0 --f0_dir pitch
```

---

## 4. 关键参数说明

### 4.1 数据平衡相关
- `--neg_ratio <int>`：负类下采样比例（默认 5）。目标近似使训练集达到 `负类:正类 ≈ neg_ratio:1`。
- `--augment`：启用特征级数据增强（扩充正类样本），**默认开启**。
- `--no_augment`：关闭数据增强（如果你想禁用）。
- `--augment_factor <int>`：数据增强倍数（默认 3），例如 3 表示正类数量扩展到约 3 倍。

### 4.2 SMOTE（默认关闭）
- `--use_smote`：启用 SMOTE 过采样（默认关闭）。
- `--no_smote`：显式禁用 SMOTE（一般不需要；用于兼容/强制覆盖）。
- `--smote_ratio <float>`：SMOTE 目标比例（默认 0.3）。

### 4.3 后处理（段生成）参数
适用于 `cv / infer / eval / batch_eval`：

- `--threshold <float>`：帧概率阈值（0~1）。
- `--min_duration <ms>`：预测段最短时长（毫秒）。
- `--merge_gap <ms>`：相邻预测段合并间隔阈值（毫秒）。

---

## 5. 依赖
见 `requirements.txt`。

---

## 如何训练 / 交叉验证 / 推理

### 训练（train）

`train` 模式用于**用全量数据训练并保存模型**，默认**不输出评估指标**（避免“同一首歌的帧同时出现在训练/测试”导致指标虚高）。

- 基本训练：

```bash
python main.py train --data_dir data
```

- 使用外部 F0 特征：

```bash
python main.py train --data_dir data --use_f0 --f0_dir pitch
```

- 控制负类下采样比例 / 特征级增强：

```bash
python main.py train --data_dir data --neg_ratio 5
```

- 可选开启 SMOTE（默认关闭）：

```bash
python main.py train --data_dir data --use_smote --smote_ratio 0.3
```

### 交叉验证（cv）

`cv` 模式是**按歌曲分组**的 K-Fold（同一首歌不会同时出现在 train/test），用于评估模型泛化能力与选择阈值。

```bash
python main.py cv --data_dir data --folds 5 --use_f0 --f0_dir pitch --neg_ratio 5 --threshold 0.75
```

也可以做阈值扫描：

```bash
python main.py cv --data_dir data --threshold_sweep 0.6 0.7 0.75 0.8 0.85
```

### 推理（infer）

对单个音频输出检测结果 TextGrid：

```bash
python main.py infer --audio xxx.wav --threshold 0.8
```

### 评估（eval / batch_eval）

- 单文件对比标注：

```bash
python main.py eval --audio xxx.wav --textgrid xxx.TextGrid --threshold 0.8
```

- 全目录批量评估（汇总帧级/段级指标）：

```bash
python main.py batch_eval --input_dir data --threshold 0.8
```