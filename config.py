"""
气泡音检测 - 配置文件
"""

# ============== 音频参数 ==============
SAMPLE_RATE = 16000          # 采样率
WINDOW_SIZE_MS = 25          # 窗长(毫秒)
HOP_SIZE_MS = 10             # 帧移(毫秒)

# 计算采样点数
WINDOW_SIZE = int(SAMPLE_RATE * WINDOW_SIZE_MS / 1000)  # 400 点
HOP_SIZE = int(SAMPLE_RATE * HOP_SIZE_MS / 1000)        # 160 点

# ============== 特征参数 ==============
N_MFCC = 13                  # MFCC维度
N_MELS = 40                  # 梅尔滤波器数量
N_FFT = 2048                 # FFT点数（大窗口提高频率分辨率，谐波更清晰）
USE_DELTA = True             # 是否使用Δ特征
USE_DELTA2 = False           # 是否使用ΔΔ特征（已禁用，对气泡音检测作用不大）

# Mel频谱频率范围（针对气泡音检测优化）
# 气泡音主要在低频（30-80Hz脉冲），人声基频范围约80-500Hz
# 聚焦人声范围可以提高分辨率，减少高频噪声干扰
MEL_FMIN = 50                # 最低频率(Hz)，覆盖气泡音
MEL_FMAX = 2000              # 最高频率(Hz)，覆盖人声基频+低次谐波

# ============== TextGrid 标注参数 ==============
CREAKY_TIER_NAME = "creaky"  # 气泡音标注层名称
POSITIVE_LABELS = ["1", "c", "C"]  # 正类标签（气泡音）
OVERLAP_THRESHOLD = 0.3      # 窗口与标注重叠比例阈值

# ============== 训练参数 ==============
NEGATIVE_SAMPLE_RATIO = 5    # 负类下采样比例 (正:负 = 1:5)
POSITIVE_CLASS_WEIGHT = 3    # 正类权重（配合SMOTE使用，不需要太高）

# SMOTE 过采样参数
USE_SMOTE = False            # 是否使用SMOTE过采样（默认关闭，避免帧级SMOTE导致分布漂移）
SMOTE_RATIO = 0.3            # SMOTE目标比例（正类数量/负类数量）
TEST_SIZE = 0.2              # 测试集比例
RANDOM_STATE = 42            # 随机种子

# RandomForest 参数
N_ESTIMATORS = 200           # 树的数量
MAX_DEPTH = 15               # 最大深度
MIN_SAMPLES_SPLIT = 5        # 最小分裂样本数
MIN_SAMPLES_LEAF = 2         # 叶子最小样本数

# ============== 后处理参数 ==============
# 调高阈值 + 增强平滑，减少假阳性，提高Precision
PROBABILITY_THRESHOLD = 0.5  # 概率阈值（调高以减少假阳性）
MEDIAN_FILTER_SIZE = 7       # 中值滤波窗口大小（帧数，增大以平滑零散预测）
MIN_DURATION_MS = 80         # 最短持续时长(毫秒)，过滤短暂噪声
MERGE_GAP_MS = 80            # 合并间隔阈值(毫秒)

# ============== 路径配置 ==============
MODEL_SAVE_PATH = "models/creaky_detector.pkl"
SCALER_SAVE_PATH = "models/scaler.pkl"