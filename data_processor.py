"""
气泡音检测 - 数据处理模块
负责解析 TextGrid 标注文件、生成训练样本
"""

import os
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
import textgrid

# 尝试导入 SMOTE
try:
    from imblearn.over_sampling import SMOTE, BorderlineSMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

from config import (
    SAMPLE_RATE, HOP_SIZE_MS, WINDOW_SIZE_MS,
    CREAKY_TIER_NAME, POSITIVE_LABELS, OVERLAP_THRESHOLD,
    NEGATIVE_SAMPLE_RATIO, RANDOM_STATE,
    USE_SMOTE, SMOTE_RATIO
)
from feature_extractor import load_audio, extract_frame_features

# 尝试导入图像特征提取
try:
    from feature_extractor import extract_image_patch_features, HAS_SKIMAGE
except ImportError:
    HAS_SKIMAGE = False
    extract_image_patch_features = None


def _load_f0_for_song(f0_dir: str, song_stem: str):
    """加载某首歌对应的F0文件（song.f0.npy）。

    Returns:
        np.ndarray 或 None
    """
    if not f0_dir:
        return None
    f0_path = Path(f0_dir) / f"{song_stem}.f0.npy"
    if not f0_path.exists():
        return None
    try:
        return np.load(str(f0_path))
    except Exception as e:
        print(f"警告: F0文件加载失败 {f0_path.name}: {e}")
        return None


def parse_textgrid(textgrid_path: str) -> List[Tuple[float, float]]:
    """
    解析 TextGrid 文件，提取气泡音时间段
    
    Args:
        textgrid_path: TextGrid 文件路径
    
    Returns:
        intervals: [(start_time, end_time), ...] 气泡音时间段列表
    """
    tg = textgrid.TextGrid.fromFile(textgrid_path)
    
    # 查找 creaky 层
    creaky_tier = None
    for tier in tg:
        if tier.name.lower() == CREAKY_TIER_NAME.lower():
            creaky_tier = tier
            break
    
    if creaky_tier is None:
        raise ValueError(f"在 TextGrid 中未找到 '{CREAKY_TIER_NAME}' 层")
    
    # 提取正类时间段
    intervals = []
    for interval in creaky_tier:
        # 检查标签是否为正类
        label = interval.mark.strip()
        if label in POSITIVE_LABELS:
            intervals.append((interval.minTime, interval.maxTime))
    
    return intervals


def calculate_overlap_ratio(frame_start: float, frame_end: float,
                            intervals: List[Tuple[float, float]]) -> float:
    """
    计算帧与标注时间段的重叠比例
    
    Args:
        frame_start: 帧起始时间
        frame_end: 帧结束时间
        intervals: 气泡音时间段列表
    
    Returns:
        overlap_ratio: 重叠比例 (0~1)
    """
    frame_duration = frame_end - frame_start
    if frame_duration <= 0:
        return 0.0
    
    total_overlap = 0.0
    for (int_start, int_end) in intervals:
        # 计算重叠部分
        overlap_start = max(frame_start, int_start)
        overlap_end = min(frame_end, int_end)
        if overlap_end > overlap_start:
            total_overlap += (overlap_end - overlap_start)
    
    return total_overlap / frame_duration


def assign_frame_labels(frame_times: np.ndarray,
                        intervals: List[Tuple[float, float]],
                        window_ms: float = WINDOW_SIZE_MS) -> np.ndarray:
    """
    为每个帧分配标签

    Args:
        frame_times: 帧中心时间数组
        intervals: 气泡音时间段列表
        window_ms: 用于计算帧覆盖区间的窗口长度（毫秒）。
            - frame 特征模式：默认使用 WINDOW_SIZE_MS（25ms）
            - image patch 特征模式：建议使用 patch 覆盖的时长（例如 310ms），
              使标签语义与 patch 语义一致。

    Returns:
        labels: 标签数组 (0 或 1)
    """
    n_frames = len(frame_times)
    labels = np.zeros(n_frames, dtype=np.int32)

    # 计算帧的起止时间
    half_window = float(window_ms) / 2000.0  # 转换为秒

    for i, center_time in enumerate(frame_times):
        frame_start = center_time - half_window
        frame_end = center_time + half_window

        # 计算与气泡音的重叠比例
        overlap_ratio = calculate_overlap_ratio(frame_start, frame_end, intervals)

        # 重叠超过阈值则标记为正类
        if overlap_ratio >= OVERLAP_THRESHOLD:
            labels[i] = 1

    return labels


def process_single_file(wav_path: str, tg_path: str,
                        use_f0: bool = False, f0_dir: str = None,
                        use_extra: bool = True,
                        return_frame_times: bool = False,
                        feature_mode: str = "frame"):
    """处理单个音频+标注文件，提取特征并生成标签。

    Args:
        wav_path: wav 路径
        tg_path: TextGrid 路径
        use_f0: 是否使用外部 F0 特征（仅frame模式有效）
        f0_dir: F0 目录（仅frame模式有效）
        use_extra: 是否启用额外特征组（仅frame模式有效）
        return_frame_times: 是否额外返回 frame_times（用于段级评估/可视化）
        feature_mode: 特征模式 "frame"(默认64维帧特征) 或 "image"(HOG/LBP图像特征)

    Returns:
        - return_frame_times=False: (features, labels)
        - return_frame_times=True: (features, labels, frame_times)
    """

    # 加载音频
    y, sr = load_audio(wav_path)

    # 可选加载F0（两种模式都可能用到）
    f0 = None
    if use_f0:
        song_stem = Path(wav_path).stem
        f0 = _load_f0_for_song(f0_dir, song_stem)
        if f0 is None:
            raise ValueError(f"启用F0特征但未找到对应F0文件: {song_stem}.f0.npy")

    if feature_mode == "image":
        # 图像特征模式：log-mel patch + HOG/LBP + 可选F0融合
        if not HAS_SKIMAGE or extract_image_patch_features is None:
            raise ImportError("图像特征模式需要安装 scikit-image: pip install scikit-image")
        
        features, frame_times = extract_image_patch_features(y, sr, f0=f0, wav_path=wav_path)
    else:
        # 默认帧级特征模式
        # 提取特征
        features, frame_times = extract_frame_features(y, sr, f0=f0, use_extra=use_extra)

    # 解析标注
    intervals = parse_textgrid(tg_path)

    # 分配标签
    if feature_mode == "image":
        # image patch 的“语义覆盖”远大于单帧窗长（25ms）。
        # 用 patch 覆盖时长来打标签，避免大量“看起来像正类的 patch”却被标成负类。
        try:
            from feature_extractor import IMAGE_PATCH_CONTEXT
            patch_window_ms = (2 * int(IMAGE_PATCH_CONTEXT) + 1) * float(HOP_SIZE_MS)
        except Exception:
            patch_window_ms = (2 * 15 + 1) * float(HOP_SIZE_MS)  # 兜底：与默认常量一致

        labels = assign_frame_labels(frame_times, intervals, window_ms=patch_window_ms)
    else:
        labels = assign_frame_labels(frame_times, intervals)

    if return_frame_times:
        return features, labels, frame_times
    return features, labels


def find_matching_files(data_dir: str) -> List[Tuple[str, str]]:
    """
    在数据目录中查找匹配的 wav 和 TextGrid 文件对
    
    Args:
        data_dir: 数据目录路径
    
    Returns:
        file_pairs: [(wav_path, textgrid_path), ...]
    """
    data_path = Path(data_dir)
    file_pairs = []
    
    # 查找所有 wav 文件
    for wav_file in data_path.rglob("*.wav"):
        # 查找对应的 TextGrid 文件
        textgrid_file = wav_file.with_suffix(".TextGrid")
        if not textgrid_file.exists():
            # 尝试小写扩展名
            textgrid_file = wav_file.with_suffix(".textgrid")
        
        if textgrid_file.exists():
            file_pairs.append((str(wav_file), str(textgrid_file)))
        else:
            print(f"警告: 未找到 {wav_file.name} 对应的 TextGrid 文件")
    
    return file_pairs


def load_dataset(data_dir: str, verbose: bool = True, use_f0: bool = False, f0_dir: str = None, 
                 use_extra: bool = True, feature_mode: str = "frame") -> Tuple[np.ndarray, np.ndarray]:
    """加载整个数据集并合并为训练用矩阵。
    
    Args:
        data_dir: 数据目录
        verbose: 是否打印详细信息
        use_f0: 是否使用外部F0特征（仅frame模式有效）
        f0_dir: F0目录（仅frame模式有效）
        use_extra: 是否启用额外特征组（仅frame模式有效）
        feature_mode: 特征模式 "frame" 或 "image"
    
    Returns:
        X: 特征矩阵
        y: 标签数组
    """
    file_pairs = find_matching_files(data_dir)

    if len(file_pairs) == 0:
        raise ValueError(f"在 {data_dir} 中未找到匹配的文件对")

    if verbose:
        print(f"找到 {len(file_pairs)} 对文件")
        print(f"特征模式: {feature_mode}")

    all_features = []
    all_labels = []

    for i, (wav_path, tg_path) in enumerate(file_pairs):
        if verbose:
            print(f"处理 [{i+1}/{len(file_pairs)}]: {Path(wav_path).name}")

        try:
            features, labels = process_single_file(
                wav_path, tg_path, 
                use_f0=use_f0, f0_dir=f0_dir, 
                use_extra=use_extra,
                feature_mode=feature_mode
            )
            all_features.append(features)
            all_labels.append(labels)

            if verbose:
                pos_count = np.sum(labels == 1)
                neg_count = np.sum(labels == 0)
                print(f"  - 帧数: {len(labels)}, 正类: {pos_count}, 负类: {neg_count}")

        except Exception as e:
            print(f"  - 处理失败: {e}")
            continue

    if len(all_features) == 0:
        raise ValueError("没有成功处理任何文件")

    # 合并所有数据
    X = np.vstack(all_features)
    y = np.concatenate(all_labels)

    if verbose:
        print(f"\n数据集统计:")
        print(f"  - 总样本数: {len(y)}")
        print(f"  - 正类样本: {np.sum(y == 1)} ({100 * np.mean(y):.2f}%)")
        print(f"  - 负类样本: {np.sum(y == 0)} ({100 * (1 - np.mean(y)):.2f}%)")
        print(f"  - 特征维度: {X.shape[1]}")

    return X, y


# ============== 数据增强模块 ==============

def augment_positive_samples(X_pos: np.ndarray, 
                              augment_factor: int = 3,
                              noise_level: float = 0.02,
                              scale_range: Tuple[float, float] = (0.9, 1.1),
                              use_mixup: bool = True,
                              mixup_alpha: float = 0.4,
                              random_state: int = RANDOM_STATE) -> np.ndarray:
    """
    对正类样本进行数据增强
    
    Args:
        X_pos: 正类特征矩阵 (n_samples, n_features)
        augment_factor: 增强倍数（生成多少倍的增强样本）
        noise_level: 高斯噪声标准差（相对于特征标准差的比例）
        scale_range: 特征缩放范围
        use_mixup: 是否使用mixup增强
        mixup_alpha: mixup的alpha参数
        random_state: 随机种子
    
    Returns:
        X_augmented: 增强后的正类样本（包含原始样本）
    """
    np.random.seed(random_state)
    
    n_samples, n_features = X_pos.shape
    augmented_list = [X_pos]  # 保留原始样本
    
    # 计算每个特征的标准差，用于确定噪声幅度
    feature_std = np.std(X_pos, axis=0) + 1e-8
    
    for aug_idx in range(augment_factor):
        # 每轮增强使用不同的随机种子
        np.random.seed(random_state + aug_idx + 1)
        
        augmented_batch = np.zeros_like(X_pos)
        
        for i in range(n_samples):
            sample = X_pos[i].copy()
            
            # 1. 加高斯噪声
            noise = np.random.randn(n_features) * feature_std * noise_level
            sample = sample + noise
            
            # 2. 特征随机缩放
            scale = np.random.uniform(scale_range[0], scale_range[1])
            sample = sample * scale
            
            # 3. 随机特征扰动（针对部分特征）
            perturb_mask = np.random.random(n_features) < 0.3  # 30%的特征进行扰动
            perturb_factor = np.random.uniform(0.95, 1.05, n_features)
            sample[perturb_mask] *= perturb_factor[perturb_mask]
            
            augmented_batch[i] = sample
        
        augmented_list.append(augmented_batch)
    
    # Mixup增强：将两个正样本混合生成新样本
    if use_mixup and n_samples > 1:
        n_mixup = n_samples  # 生成与原始数量相同的mixup样本
        mixup_samples = np.zeros((n_mixup, n_features))
        
        for i in range(n_mixup):
            # 随机选择两个不同的样本
            idx1, idx2 = np.random.choice(n_samples, 2, replace=False)
            
            # 生成mixup系数
            lam = np.random.beta(mixup_alpha, mixup_alpha)
            
            # 混合
            mixup_samples[i] = lam * X_pos[idx1] + (1 - lam) * X_pos[idx2]
        
        
        augmented_list.append(mixup_samples)
    
    X_augmented = np.vstack(augmented_list)
    
    return X_augmented


def augment_image_features(X_pos: np.ndarray,
                           augment_factor: int = 3,
                           random_state: int = RANDOM_STATE) -> np.ndarray:
    """
    针对图像特征（HOG+LBP）的数据增强
    
    由于图像特征是从频谱图patch提取的，直接在特征空间做增强不太合理。
    这里采用以下策略来模拟频谱图级变换的效果：
    
    1. 特征遮蔽（模拟频率/时间遮蔽）：随机将部分特征置零
    2. 特征扰动（模拟噪声）：对特征添加少量噪声
    3. 特征插值（模拟时间平移）：将相邻正样本特征进行插值
    
    Args:
        X_pos: 正类特征矩阵 (n_samples, n_features)
        augment_factor: 增强倍数
        random_state: 随机种子
    
    Returns:
        X_augmented: 增强后的正类样本（包含原始样本）
    """
    np.random.seed(random_state)
    
    n_samples, n_features = X_pos.shape
    augmented_list = [X_pos]  # 保留原始样本
    
    # 获取HOG和LBP特征的分界点（假设LBP是最后10维）
    # HOG特征对应频谱图的纹理方向，LBP对应局部模式
    lbp_dim = 10  # LBP_N_BINS 默认值
    hog_dim = n_features - lbp_dim
    
    # 【性能优化】预计算标准差，避免在循环内重复计算
    feature_std = np.std(X_pos, axis=0) + 1e-8
    noise_scale = 0.02 * feature_std
    
    for aug_idx in range(augment_factor):
        np.random.seed(random_state + aug_idx + 1)
        
        # 【性能优化】使用向量化操作代替逐样本循环
        augmented_batch = X_pos.copy()
        
        # 增强策略1: HOG特征遮蔽（模拟频率/时间遮蔽）
        # 对每个样本随机遮蔽5-15%的HOG特征
        for i in range(n_samples):
            mask_ratio = np.random.uniform(0.05, 0.15)
            n_mask = int(hog_dim * mask_ratio)
            mask_indices = np.random.choice(hog_dim, n_mask, replace=False)
            augmented_batch[i, mask_indices] = 0
        
        # 增强策略2: 添加微小噪声（向量化）
        noise = np.random.randn(n_samples, n_features) * noise_scale
        augmented_batch = augmented_batch + noise
        
        # 增强策略3: 特征轻微缩放（向量化）
        scales = np.random.uniform(0.9, 1.1, size=(n_samples, 1))
        augmented_batch = augmented_batch * scales
        
        augmented_list.append(augmented_batch)
    
    # 增强策略4: Mixup - 正样本之间的插值（模拟时间平移/边界模糊）
    if n_samples > 1:
        n_mixup = n_samples
        mixup_samples = np.zeros((n_mixup, n_features))
        
        for i in range(n_mixup):
            idx1, idx2 = np.random.choice(n_samples, 2, replace=False)
            # 使用较大的lambda使mixup结果更接近原始样本
            lam = np.random.beta(0.8, 0.8)  # beta(0.8, 0.8)让分布更集中于0.5附近
            mixup_samples[i] = lam * X_pos[idx1] + (1 - lam) * X_pos[idx2]
        
        augmented_list.append(mixup_samples)
    
    X_augmented = np.vstack(augmented_list)
    
    return X_augmented


def augment_with_time_context(X_pos: np.ndarray,
                               X_all: np.ndarray,
                               y_all: np.ndarray,
                               context_frames: int = 2,
                               n_augments: int = None,
                               random_state: int = RANDOM_STATE) -> np.ndarray:
    """
    基于时序上下文的增强：从正类帧附近提取可能被漏标的帧
    
    Args:
        X_pos: 正类特征矩阵
        X_all: 所有样本的特征矩阵
        y_all: 所有样本的标签
        context_frames: 上下文帧数
        n_augments: 额外生成的样本数量，None则自动
        random_state: 随机种子
    
    Returns:
        X_context_aug: 上下文增强的样本
    """
    np.random.seed(random_state)
    
    # 找到正类的索引
    pos_indices = np.where(y_all == 1)[0]
    
    # 收集正类附近的负类帧（可能是边界帧）
    boundary_candidates = []
    
    for idx in pos_indices:
        # 检查前后context_frames帧
        for offset in range(-context_frames, context_frames + 1):
            neighbor_idx = idx + offset
            if 0 <= neighbor_idx < len(y_all) and y_all[neighbor_idx] == 0:
                # 这是一个负类邻居，可能是边界帧
                boundary_candidates.append(X_all[neighbor_idx])
    
    if len(boundary_candidates) == 0:
        return np.array([]).reshape(0, X_pos.shape[1])
    
    boundary_candidates = np.array(boundary_candidates)
    
    # 如果候选太多，随机采样
    if n_augments is None:
        n_augments = min(len(boundary_candidates), len(X_pos) // 2)
    
    if len(boundary_candidates) > n_augments:
        indices = np.random.choice(len(boundary_candidates), n_augments, replace=False)
        boundary_candidates = boundary_candidates[indices]
    
    return boundary_candidates


def balance_dataset(X: np.ndarray, y: np.ndarray,
                    ratio: int = 5,
                    use_smote: bool = False,
                    smote_ratio: float = 1.0,
                    augment: bool = False,
                    augment_factor: int = 3,
                    random_state: int = 42,
                    use_augmentation: bool = None,
                    feature_mode: str = 'frame'):
    """对训练集做负类下采样 +（可选）正类增强/SMOTE。

    兼容说明：旧代码/命令行可能使用 use_augmentation 作为参数名。
    - 若显式传入 use_augmentation，则以它为准覆盖 augment。
    
    Args:
        feature_mode: 'frame' 使用普通特征增强，'image' 使用针对图像特征的增强
    """

    # 兼容参数名
    if use_augmentation is not None:
        augment = bool(use_augmentation)

    np.random.seed(random_state)
    
    # 分离正负类
    pos_mask = (y == 1)
    neg_mask = (y == 0)
    
    X_pos = X[pos_mask]
    y_pos = y[pos_mask]
    X_neg = X[neg_mask]
    y_neg = y[neg_mask]
    
    original_pos_count = len(y_pos)
    original_neg_count = len(y_neg)
    original_ratio = original_neg_count / max(original_pos_count, 1)
    
    print(f"\n原始数据分布:")
    print(f"  - 正类: {original_pos_count}")
    print(f"  - 负类: {original_neg_count}")
    print(f"  - 原始比例: 1:{original_ratio:.1f}")
    
    # ========== Step 1: SMOTE 过采样正类 ==========
    if use_smote and HAS_SMOTE:
        # 计算SMOTE目标数量
        # smote_ratio 表示过采样后 正类/负类 的比例
        smote_target = int(original_neg_count * smote_ratio)
        
        # 确保至少翻倍，但不要过度
        smote_target = max(smote_target, original_pos_count * 2)
        smote_target = min(smote_target, original_pos_count * 10)  # 最多10倍
        
        if smote_target > original_pos_count:
            print(f"\n应用 SMOTE 过采样...")
            print(f"  - 目标正类数量: {smote_target}")
            
            # 使用 BorderlineSMOTE，对边界样本更友好
            try:
                # 先尝试 BorderlineSMOTE（效果更好）
                smote = BorderlineSMOTE(
                    sampling_strategy={1: smote_target},
                    random_state=random_state,
                    k_neighbors=min(5, original_pos_count - 1)  # 确保k不超过样本数
                )
                X_resampled, y_resampled = smote.fit_resample(X, y)
            except Exception as e:
                print(f"  - BorderlineSMOTE 失败 ({e})，尝试标准 SMOTE...")
                smote = SMOTE(
                    sampling_strategy={1: smote_target},
                    random_state=random_state,
                    k_neighbors=min(5, original_pos_count - 1)
                )
                X_resampled, y_resampled = smote.fit_resample(X, y)
            
            # 更新正负类
            pos_mask = (y_resampled == 1)
            neg_mask = (y_resampled == 0)
            X_pos = X_resampled[pos_mask]
            y_pos = y_resampled[pos_mask]
            X_neg = X_resampled[neg_mask]  # 负类保持不变
            y_neg = y_resampled[neg_mask]
            
            print(f"  - SMOTE 后正类数量: {len(y_pos)}")
        else:
            print(f"\n跳过 SMOTE（正类已足够多）")
    elif use_smote and not HAS_SMOTE:
        print(f"\n警告: SMOTE 未安装，跳过过采样")
        print(f"  安装命令: pip install imbalanced-learn")
    
    # ========== Step 2: 特征级数据增强（可选）==========
    if augment:
        if feature_mode == 'image':
            # 图像特征模式：使用针对HOG/LBP的专门增强
            print(f"\n应用图像特征数据增强（SpecAugment风格）...")
            print(f"  - 原始正类样本: {len(y_pos)}")
            
            X_pos_aug = augment_image_features(
                X_pos,
                augment_factor=augment_factor,
                random_state=random_state
            )
        else:
            # 帧特征模式：使用标准特征增强
            print(f"\n应用特征级数据增强...")
            print(f"  - 原始正类样本: {len(y_pos)}")
            
            X_pos_aug = augment_positive_samples(
                X_pos, 
                augment_factor=augment_factor,
                noise_level=0.01,  # 降低噪声，避免生成不真实样本
                scale_range=(0.95, 1.05),  # 缩小缩放范围
                use_mixup=True,
                random_state=random_state
            )
        
        X_pos = X_pos_aug
        y_pos = np.ones(len(X_pos), dtype=np.int32)
        
        print(f"  - 增强后正类样本: {len(X_pos)}")
    
    # ========== Step 3: 负类下采样 ==========
    n_pos = len(y_pos)
    
    # 下采样负类到指定比例
    n_neg_target = min(len(y_neg), n_pos * ratio)
    
    if n_neg_target < len(y_neg):
        # 随机采样负类
        neg_indices = np.random.choice(len(y_neg), size=n_neg_target, replace=False)
        X_neg_sampled = X_neg[neg_indices]
        y_neg_sampled = y_neg[neg_indices]
    else:
        X_neg_sampled = X_neg
        y_neg_sampled = y_neg
    
    # ========== Step 4: 合并并打乱 ==========
    X_balanced = np.vstack([X_pos, X_neg_sampled])
    y_balanced = np.concatenate([y_pos, y_neg_sampled])
    
    # 打乱顺序
    shuffle_indices = np.random.permutation(len(y_balanced))
    X_balanced = X_balanced[shuffle_indices]
    y_balanced = y_balanced[shuffle_indices]
    
    final_ratio = np.sum(y_balanced == 0) / max(np.sum(y_balanced == 1), 1)
    
    print(f"\n数据平衡后:")
    print(f"  - 正类: {np.sum(y_balanced == 1)}")
    print(f"  - 负类: {np.sum(y_balanced == 0)}")
    print(f"  - 最终比例: 1:{final_ratio:.1f}")
    
    return X_balanced, y_balanced


def analyze_creaky_durations(data_dir: str,
                             tier_name: str = CREAKY_TIER_NAME,
                             positive_labels: List[str] = None,
                             hist_bins_ms: List[int] = None,
                             verbose: bool = True) -> Dict:
    """统计数据集中气泡音(段)时长分布。

    说明：这里统计的是 TextGrid 里的标注段时长（interval.maxTime-interval.minTime），
    与帧级标签、窗长无关。

    Args:
        data_dir: 数据目录（递归查找 .TextGrid/.textgrid）
        tier_name: tier 名称（默认 creaky）
        positive_labels: 正类标签（默认使用 config.POSITIVE_LABELS）
        hist_bins_ms: 直方图分桶边界（毫秒），例如 [20,50,100,200,500]
        verbose: 是否打印摘要

    Returns:
        stats: 统计信息字典
    """
    if positive_labels is None:
        positive_labels = POSITIVE_LABELS

    data_path = Path(data_dir)
    tg_files = list(data_path.rglob("*.TextGrid")) + list(data_path.rglob("*.textgrid"))

    durations_ms: List[float] = []
    per_file_counts: Dict[str, int] = {}
    skipped_files: List[str] = []

    for tg_path in tg_files:
        try:
            tg = textgrid.TextGrid.fromFile(str(tg_path))
            target_tier = None
            for tier in tg:
                if tier.name.lower() == tier_name.lower():
                    target_tier = tier
                    break
            if target_tier is None:
                skipped_files.append(f"{tg_path.name}: no tier '{tier_name}'")
                continue

            cnt = 0
            for interval in target_tier:
                label = interval.mark.strip()
                if label in positive_labels:
                    dur_ms = (float(interval.maxTime) - float(interval.minTime)) * 1000.0
                    if dur_ms > 0:
                        durations_ms.append(dur_ms)
                        cnt += 1
            per_file_counts[tg_path.name] = cnt
        except Exception as e:
            skipped_files.append(f"{tg_path.name}: {e}")

    stats: Dict = {
        "data_dir": str(data_path),
        "tier_name": tier_name,
        "positive_labels": list(positive_labels),
        "n_textgrids": len(tg_files),
        "n_segments": len(durations_ms),
        "durations_ms": durations_ms,
        "per_file_counts": per_file_counts,
        "skipped": skipped_files,
    }

    if len(durations_ms) == 0:
        if verbose:
            print("未找到任何气泡音标注段。")
            if len(skipped_files) > 0:
                print(f"跳过/失败文件数: {len(skipped_files)}")
        return stats

    arr = np.array(durations_ms, dtype=float)

    # 基本统计
    stats.update({
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p05_ms": float(np.percentile(arr, 5)),
        "p25_ms": float(np.percentile(arr, 25)),
        "p75_ms": float(np.percentile(arr, 75)),
        "p95_ms": float(np.percentile(arr, 95)),
    })

    # 直方图分桶（默认按你当前后处理的关键尺度来分）
    if hist_bins_ms is None:
        hist_bins_ms = [10, 20, 30, 50, 80, 100, 150, 200, 300, 500, 800, 1200]

    bins = [0] + sorted(list(set(int(b) for b in hist_bins_ms if b > 0))) + [int(np.ceil(stats["max_ms"])) + 1]
    hist_counts = {}
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        c = int(np.sum((arr >= lo) & (arr < hi)))
        hist_counts[f"[{lo},{hi})"] = c

    stats["hist_bins_ms"] = bins
    stats["hist_counts"] = hist_counts

    if verbose:
        print("=" * 60)
        print("气泡音标注段时长分布统计 (TextGrid interval)")
        print("=" * 60)
        print(f"数据目录: {data_path}")
        print(f"TextGrid 数量: {len(tg_files)}")
        print(f"气泡音段数量: {len(arr)}")
        print("")
        print(f"最小/最大: {stats['min_ms']:.1f}ms / {stats['max_ms']:.1f}ms")
        print(f"均值/中位: {stats['mean_ms']:.1f}ms / {stats['median_ms']:.1f}ms")
        print(f"P05/P25/P75/P95: {stats['p05_ms']:.1f} / {stats['p25_ms']:.1f} / {stats['p75_ms']:.1f} / {stats['p95_ms']:.1f} ms")
        print("")
        print("直方图(毫秒):")
        for k, v in hist_counts.items():
            print(f"  {k:<12} {v}")
        if len(skipped_files) > 0:
            print("")
            print(f"跳过/失败文件数: {len(skipped_files)}")

    return stats


if __name__ == "__main__":
    # 便捷用法：统计某个数据目录下 TextGrid 的气泡音段时长分布
    import argparse

    parser = argparse.ArgumentParser(description="统计 TextGrid 气泡音段时长分布")
    parser.add_argument("--data_dir", required=False, default="data", help="数据目录（默认 data）")
    parser.add_argument("--tier", default=CREAKY_TIER_NAME, help="tier名称（默认 creaky）")
    parser.add_argument("--bins", type=int, nargs='*', default=None, help="自定义直方图分桶边界(毫秒)，如: --bins 20 50 100 200 500")

    args = parser.parse_args()

    analyze_creaky_durations(
        data_dir=args.data_dir,
        tier_name=args.tier,
        hist_bins_ms=args.bins,
        verbose=True
    )