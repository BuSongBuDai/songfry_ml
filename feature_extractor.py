"""
气泡音检测 - 特征提取模块
"""

import numpy as np
import librosa
import hashlib
from pathlib import Path
from config import (
    SAMPLE_RATE, N_MFCC, N_MELS, N_FFT, HOP_SIZE, WINDOW_SIZE,
    USE_DELTA, USE_DELTA2, MEL_FMIN, MEL_FMAX
)

# 尝试导入图像特征库
try:
    from skimage.feature import hog, local_binary_pattern
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

# 尝试导入joblib用于并行计算
try:
    from joblib import Parallel, delayed
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

# 特征缓存目录
FEATURE_CACHE_DIR = Path(".feature_cache")


# F0特征相关常量
F0_CONTEXT_FRAMES = 5  # 上下文窗口半径（前后各8帧，总共17帧约170ms）
F0_JUMP_THRESHOLD = 0.2  # log-f0跳变阈值（用于计算跳变次数）

# 窗级特征相关常量
WINDOW_CONTEXT_FRAMES = 5  # MFCC/时域窗级特征的上下文半径（前后各10帧，总共21帧约310ms）

# 声门特征相关常量（Jitter/Shimmer/HNR）
VOICE_QUALITY_WIN_FRAMES = 5  # 声门特征计算的窗口半径

# ============== 图像特征相关常量 ==============
# Patch参数（以帧为中心的上下文窗口）
IMAGE_PATCH_CONTEXT = 15  # 前后各15帧，共31帧（约310ms @ 10ms hop）
IMAGE_N_MELS = 64         # mel bins数量（图像高度）

# HOG参数
HOG_ORIENTATIONS = 9      # 方向bins
HOG_PIXELS_PER_CELL = (8, 4)   # 每个cell的像素（mel_bins方向, time方向）
HOG_CELLS_PER_BLOCK = (2, 2)   # 每个block的cells

# LBP参数
LBP_RADIUS = 1
LBP_N_POINTS = 8
LBP_N_BINS = 10           # LBP直方图bins

# ============== 图像特征路径的F0融合参数 ==============
IMAGE_F0_CONTEXT = 15     # F0特征的上下文半径（与图像patch一致）
F0_OCTAVE_THRESHOLD = 0.6 # 八度跳变阈值（log2比值）
F0_ZERO_THRESHOLD = 0.3   # 零值比例阈值（认定为断裂）

# ============== SpecAugment 数据增强参数 ==============
SPEC_AUG_TIME_MASK_MAX = 3      # 时间遮蔽最大帧数
SPEC_AUG_FREQ_MASK_MAX = 8      # 频率遮蔽最大mel bins
SPEC_AUG_TIME_SHIFT_MAX = 2     # 时间平移最大帧数
SPEC_AUG_NOISE_SCALE = 0.02     # 噪声缩放系数


def apply_spec_augment(log_mel: np.ndarray, 
                       time_mask: bool = True,
                       freq_mask: bool = True,
                       time_shift: bool = True,
                       noise: bool = True) -> np.ndarray:
    """对log-mel频谱图应用SpecAugment风格的数据增强。
    
    这是频谱图级别的增强，在特征提取之前应用，比特征级增强更有效。
    
    Args:
        log_mel: (n_mels, n_frames) 的log-mel频谱图
        time_mask: 是否应用时间遮蔽（随机将连续几帧置零）
        freq_mask: 是否应用频率遮蔽（随机将连续几个频带置零）
        time_shift: 是否应用时间平移（随机平移±几帧）
        noise: 是否添加随机噪声
    
    Returns:
        augmented: 增强后的频谱图
    """
    augmented = log_mel.copy()
    n_mels, n_frames = augmented.shape
    
    # 1. 时间遮蔽 (Time Masking) - 模拟气泡音可能出现在任意时间位置
    if time_mask and n_frames > SPEC_AUG_TIME_MASK_MAX:
        mask_width = np.random.randint(1, SPEC_AUG_TIME_MASK_MAX + 1)
        mask_start = np.random.randint(0, n_frames - mask_width)
        augmented[:, mask_start:mask_start + mask_width] = 0
    
    # 2. 频率遮蔽 (Frequency Masking) - 增强对部分频带缺失的鲁棒性
    if freq_mask and n_mels > SPEC_AUG_FREQ_MASK_MAX:
        mask_height = np.random.randint(1, SPEC_AUG_FREQ_MASK_MAX + 1)
        mask_start = np.random.randint(0, n_mels - mask_height)
        augmented[mask_start:mask_start + mask_height, :] = 0
    
    # 3. 时间平移 (Time Shift) - 增强对标注边界误差的鲁棒性
    if time_shift and SPEC_AUG_TIME_SHIFT_MAX > 0:
        shift = np.random.randint(-SPEC_AUG_TIME_SHIFT_MAX, SPEC_AUG_TIME_SHIFT_MAX + 1)
        if shift != 0:
            augmented = np.roll(augmented, shift, axis=1)
            # 边界填充（避免信息从另一端循环过来）
            if shift > 0:
                augmented[:, :shift] = 0
            else:
                augmented[:, shift:] = 0
    
    # 4. 添加随机噪声 - 增强对录音环境变化的鲁棒性
    if noise:
        noise_scale = SPEC_AUG_NOISE_SCALE * np.std(augmented)
        augmented += np.random.randn(*augmented.shape).astype(np.float32) * noise_scale
    
    return augmented


def _compute_window_features(data: np.ndarray, n_frames: int, ctx: int) -> dict:
    """计算窗级统计特征的通用函数
    
    Args:
        data: (n_features, n_frames) 或 (n_frames,) 的数据
        n_frames: 帧数
        ctx: 上下文窗口半径
    
    Returns:
        dict: 包含 mean, std, delta_var 等统计量
    """
    if data.ndim == 1:
        data = data.reshape(1, -1)
    
    n_feat = data.shape[0]
    
    # 初始化输出
    win_std = np.zeros((n_feat, n_frames), dtype=np.float32)
    win_delta_var = np.zeros((n_feat, n_frames), dtype=np.float32)
    
    for i in range(n_frames):
        start = max(0, i - ctx)
        end = min(n_frames, i + ctx + 1)
        
        win_data = data[:, start:end]
        
        # 窗口内标准差
        win_std[:, i] = np.std(win_data, axis=1)
        
        # 窗口内差分的方差（变化剧烈程度）
        if win_data.shape[1] > 1:
            win_delta = np.diff(win_data, axis=1)
            win_delta_var[:, i] = np.var(win_delta, axis=1)
    
    return {
        'std': win_std,
        'delta_var': win_delta_var
    }


def _prepare_f0_features(f0: np.ndarray, n_frames: int) -> np.ndarray:
    """将外部F0(10ms一帧)对齐到特征帧数并构造F0相关特征。

    返回形状: (n_frames, n_f0_features)

    特征说明：
    - 帧级特征（6维）：
      - f0_hz: 原始基频值
      - voiced: 有声标志(0/1)
      - log_f0: 对数基频（无声帧为0）
      - d1: log_f0一阶差分
      - d2: log_f0二阶差分
      - jump: 跳变幅度（|d1|）
    
    - 窗级统计特征（4维，上下文窗口内的统计量）：
      - win_voiced_ratio: 窗口内有声帧比例（气泡音处可能断断续续）
      - win_log_f0_std: 窗口内log_f0标准差（气泡音处F0不稳定）
      - win_jump_count: 窗口内跳变次数（超过阈值的跳变频率）
      - win_f0_range: 窗口内F0范围（max-min，归一化后）
    """
    if f0 is None:
        return np.zeros((n_frames, 0), dtype=np.float32)

    f0 = np.asarray(f0)
    if f0.ndim != 1:
        f0 = f0.reshape(-1)

    # 对齐长度（简单截断/补齐最后值）
    if len(f0) >= n_frames:
        f0_aligned = f0[:n_frames].astype(np.float32, copy=False)
    else:
        pad_val = float(f0[-1]) if len(f0) > 0 else 0.0
        f0_aligned = np.pad(f0.astype(np.float32, copy=False), (0, n_frames - len(f0)), mode='constant', constant_values=pad_val)

    # ========== 帧级特征 ==========
    # voiced: f0>0 视为有声
    voiced = (f0_aligned > 0).astype(np.float32)

    # log-f0：无声置0，避免-inf
    safe_f0 = np.where(f0_aligned > 0, f0_aligned, 1.0)
    log_f0 = np.log(safe_f0).astype(np.float32)
    log_f0 = np.where(f0_aligned > 0, log_f0, 0.0).astype(np.float32)

    # 一阶/二阶差分（用np.diff实现，首帧补0）
    d1 = np.concatenate([[0.0], np.diff(log_f0)]).astype(np.float32)
    d2 = np.concatenate([[0.0], np.diff(d1)]).astype(np.float32)

    # 跳变幅度（相邻帧绝对差）
    jump = np.abs(d1).astype(np.float32)

    # ========== 窗级统计特征 ==========
    ctx = F0_CONTEXT_FRAMES
    win_size = 2 * ctx + 1  # 窗口大小
    
    # 初始化窗级特征数组
    win_voiced_ratio = np.zeros(n_frames, dtype=np.float32)
    win_log_f0_std = np.zeros(n_frames, dtype=np.float32)
    win_jump_count = np.zeros(n_frames, dtype=np.float32)
    win_f0_range = np.zeros(n_frames, dtype=np.float32)
    
    for i in range(n_frames):
        # 确定窗口边界
        start = max(0, i - ctx)
        end = min(n_frames, i + ctx + 1)
        actual_win_size = end - start
        
        # 窗口内数据
        win_voiced = voiced[start:end]
        win_log_f0 = log_f0[start:end]
        win_jump = jump[start:end]
        win_f0_vals = f0_aligned[start:end]
        
        # 1. 有声帧比例
        win_voiced_ratio[i] = np.mean(win_voiced)
        
        # 2. log_f0 标准差（只考虑有声帧）
        voiced_mask = win_voiced > 0
        if np.sum(voiced_mask) > 1:
            win_log_f0_std[i] = np.std(win_log_f0[voiced_mask])
        else:
            win_log_f0_std[i] = 0.0
        
        # 3. 跳变次数（超过阈值的次数，归一化到窗口大小）
        win_jump_count[i] = np.sum(win_jump > F0_JUMP_THRESHOLD) / actual_win_size
        
        # 4. F0 范围（只考虑有声帧）
        voiced_f0 = win_f0_vals[voiced_mask]
        if len(voiced_f0) > 1:
            # 归一化到均值，避免绝对值影响
            f0_mean = np.mean(voiced_f0)
            if f0_mean > 0:
                win_f0_range[i] = (np.max(voiced_f0) - np.min(voiced_f0)) / f0_mean
            else:
                win_f0_range[i] = 0.0
        else:
            win_f0_range[i] = 0.0

    # 合并所有特征（6帧级 + 4窗级 = 10维）
    return np.stack([
        f0_aligned, voiced, log_f0, d1, d2, jump,  # 帧级特征
        win_voiced_ratio, win_log_f0_std, win_jump_count, win_f0_range  # 窗级特征
    ], axis=1)


def _compute_voice_quality_features(y: np.ndarray, sr: int, n_frames: int, f0: np.ndarray = None) -> np.ndarray:
    """计算声门质量特征：HNR（谐波噪声比）
    
    注意：Jitter/Shimmer 对歌声效果不佳（歌声有颤音、滑音导致周期变化大），
    因此只保留更稳健的 HNR 特征。
    
    HNR 对气泡音检测的意义：
    - 气泡音处谐波结构弱、噪声成分多，HNR 较低
    - 正常发声处谐波清晰，HNR 较高
    
    Args:
        y: 音频信号
        sr: 采样率
        n_frames: 帧数
        f0: 可选的外部基频数组（暂未使用）
    
    Returns:
        features: (n_frames, 2) 的特征矩阵
            - hnr: 谐波噪声比
            - hnr_std: 窗口内HNR标准差（稳定性指标）
    """
    # 初始化输出
    hnr = np.zeros(n_frames, dtype=np.float32)
    
    # 计算每帧对应的采样点位置
    frame_length = WINDOW_SIZE
    hop_length = HOP_SIZE
    
    # 使用自相关方法计算HNR
    for i in range(n_frames):
        # 当前帧的起始位置
        start = i * hop_length
        end = start + frame_length
        
        if end > len(y):
            break
            
        frame = y[start:end]
        
        # 计算自相关
        autocorr = np.correlate(frame, frame, mode='full')
        autocorr = autocorr[len(autocorr)//2:]  # 取正半部分
        
        # 归一化
        if autocorr[0] > 0:
            autocorr = autocorr / autocorr[0]
        
        # 在合理范围内找周期（50Hz-500Hz 对应的延迟）
        min_lag = int(sr / 500)  # 500Hz
        max_lag = int(sr / 50)   # 50Hz
        
        if max_lag > len(autocorr):
            max_lag = len(autocorr) - 1
        if min_lag < 1:
            min_lag = 1
            
        if min_lag < max_lag:
            search_region = autocorr[min_lag:max_lag]
            if len(search_region) > 0:
                peak_val = np.max(search_region)
                
                # HNR = 10 * log10(r / (1 - r))，其中 r 是归一化自相关峰值
                if peak_val > 0 and peak_val < 1:
                    hnr[i] = 10 * np.log10(peak_val / (1 - peak_val + 1e-10))
                elif peak_val >= 1:
                    hnr[i] = 30  # 上限
                else:
                    hnr[i] = -10  # 下限
    
    # 计算窗口内HNR标准差（稳定性指标）
    ctx = VOICE_QUALITY_WIN_FRAMES
    hnr_std = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        start = max(0, i - ctx)
        end = min(n_frames, i + ctx + 1)
        hnr_std[i] = np.std(hnr[start:end])
    
    # 归一化处理（避免极端值）
    hnr = np.clip(hnr, -10, 30)
    
    return np.stack([hnr, hnr_std], axis=1)


def extract_frame_features(y, sr=SAMPLE_RATE, f0: np.ndarray = None, use_extra: bool = True):
    """
    对整段音频提取逐帧特征
    
    Args:
        y: 音频信号
        sr: 采样率
        f0: 可选的外部基频数组(10ms一帧)，文件通常为 song.f0.npy
        use_extra: 是否启用“额外特征组”（非MFCC相关、非F0相关）。
    
    Returns:
        features: (n_frames, n_features) 特征矩阵
        frame_times: 每帧的中心时间点
    """
    # 确保音频为单声道
    if len(y.shape) > 1:
        y = y.mean(axis=1)

    # ========== MFCC 特征 (13维) ==========
    # 使用与图像特征相同的频率范围，聚焦人声区域
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_SIZE,
        win_length=WINDOW_SIZE,
        n_mels=N_MELS,
        fmin=MEL_FMIN,    # 最低频率，默认50Hz
        fmax=MEL_FMAX     # 最高频率，默认2000Hz
    )

    feature_list = [mfcc]

    # ========== Δ MFCC (13维) ==========
    if USE_DELTA:
        delta_mfcc = librosa.feature.delta(mfcc)
        feature_list.append(delta_mfcc)

    # ========== ΔΔ MFCC (13维) ==========
    if USE_DELTA2:
        delta2_mfcc = librosa.feature.delta(mfcc, order=2)
        feature_list.append(delta2_mfcc)

    # ========== MFCC 窗级特征 (4维) ==========
    # 计算MFCC的窗级统计量
    n_audio_frames = mfcc.shape[1]
    mfcc_win_stats = _compute_window_features(mfcc, n_audio_frames, WINDOW_CONTEXT_FRAMES)
    
    # 1. MFCC整体的窗口内标准差均值（频谱稳定性）
    mfcc_mean_std = np.mean(mfcc_win_stats['std'], axis=0, keepdims=True)  # (1, n_frames)
    feature_list.append(mfcc_mean_std)
    
    # 2. MFCC整体的窗口内差分方差均值（变化剧烈程度）
    mfcc_delta_var = np.mean(mfcc_win_stats['delta_var'], axis=0, keepdims=True)  # (1, n_frames)
    feature_list.append(mfcc_delta_var)
    
    # 3. 低频MFCC (1-4) 的窗口内标准差（低频稳定性，与基频相关）
    mfcc_low_std = np.mean(mfcc_win_stats['std'][1:5, :], axis=0, keepdims=True)  # (1, n_frames)
    feature_list.append(mfcc_low_std)
    
    # 4. MFCC的谱通量（帧间变化）窗口统计
    mfcc_flux = np.sqrt(np.sum(np.diff(mfcc, axis=1) ** 2, axis=0))
    mfcc_flux = np.concatenate([[mfcc_flux[0]], mfcc_flux])  # 补齐长度
    mfcc_flux_win = _compute_window_features(mfcc_flux, n_audio_frames, WINDOW_CONTEXT_FRAMES)
    mfcc_flux_std = mfcc_flux_win['std']  # (1, n_frames)
    feature_list.append(mfcc_flux_std)

    # ========== RMS 能量 (1维) ==========
    rms = librosa.feature.rms(
        y=y,
        frame_length=WINDOW_SIZE,
        hop_length=HOP_SIZE
    )
    feature_list.append(rms)

    # ========== 时域特征增强 ==========
    # 峰值因子 Crest Factor (1维) - 捕捉脉冲性
    # 计算每帧的峰值（需要先pad信号以对齐librosa的center=True行为）
    y_padded = np.pad(y, int(WINDOW_SIZE // 2), mode='reflect')
    frames = librosa.util.frame(y_padded, frame_length=WINDOW_SIZE, hop_length=HOP_SIZE)
    frame_peaks = np.max(np.abs(frames), axis=0)
    # 对齐到n_audio_frames（可能有微小差异）
    if len(frame_peaks) > n_audio_frames:
        frame_peaks = frame_peaks[:n_audio_frames]
    elif len(frame_peaks) < n_audio_frames:
        frame_peaks = np.pad(frame_peaks, (0, n_audio_frames - len(frame_peaks)), mode='edge')
    # 避免除零
    rms_safe = np.maximum(rms.flatten(), 1e-10)
    crest_factor = (frame_peaks / rms_safe).reshape(1, -1)
    feature_list.append(crest_factor)

    # ========== 时域窗级特征 (2维) ==========
    # 1. RMS 一阶差分的窗口内标准差（能量变化剧烈程度）
    rms_delta = np.abs(np.diff(rms.flatten()))
    rms_delta = np.concatenate([[rms_delta[0]], rms_delta])
    rms_delta_win = _compute_window_features(rms_delta, n_audio_frames, WINDOW_CONTEXT_FRAMES)
    rms_delta_std = rms_delta_win['std']  # (1, n_frames)
    feature_list.append(rms_delta_std)
    
    # 2. 峰值因子的窗口内标准差（脉冲稳定性）
    crest_win = _compute_window_features(crest_factor.flatten(), n_audio_frames, WINDOW_CONTEXT_FRAMES)
    crest_std = crest_win['std']  # (1, n_frames)
    feature_list.append(crest_std)

    # 注：谱质心和谱滚降点已移除（对气泡音检测作用不大，反而增加噪声）

    # ========== 谱通量 Spectral Flux (1维) ==========
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_SIZE, win_length=WINDOW_SIZE))
    spectral_flux = np.sqrt(np.sum(np.diff(S, axis=1) ** 2, axis=0))
    spectral_flux = np.concatenate([[spectral_flux[0]], spectral_flux])
    spectral_flux = spectral_flux.reshape(1, -1)
    feature_list.append(spectral_flux)

    # ========== 过零率 Zero Crossing Rate (1维) ==========
    zcr = librosa.feature.zero_crossing_rate(
        y=y,
        frame_length=WINDOW_SIZE,
        hop_length=HOP_SIZE
    )
    feature_list.append(zcr)

    # ========== 谱平坦度 Spectral Flatness (1维) ==========
    spectral_flatness = librosa.feature.spectral_flatness(
        y=y,
        n_fft=N_FFT,
        hop_length=HOP_SIZE,
        win_length=WINDOW_SIZE
    )
    feature_list.append(spectral_flatness)

    # 合并所有声学特征 (n_features, n_frames) -> (n_frames, n_features)
    features = np.vstack(feature_list).T

    if use_extra:
        # ========== 声门质量特征 (2维) ==========
        # HNR - 气泡音的关键区分特征
        voice_quality_feat = _compute_voice_quality_features(y, sr, features.shape[0], f0)
        features = np.hstack([features, voice_quality_feat])

    # 追加F0特征（可选）
    if f0 is not None:
        f0_feat = _prepare_f0_features(f0, features.shape[0])
        features = np.hstack([features, f0_feat])

    # 计算每帧的中心时间
    n_frames = features.shape[0]
    frame_times = librosa.frames_to_time(
        np.arange(n_frames),
        sr=sr,
        hop_length=HOP_SIZE
    )

    return features, frame_times


def get_feature_dim(use_f0: bool = False, use_extra: bool = True):
    """获取特征维度。

    MFCC相关特征:
    - MFCC: 13维
    - Δ MFCC: 13维（可选，见 config.USE_DELTA）
    - ΔΔ MFCC: 13维（可选，见 config.USE_DELTA2）
    - MFCC窗级: 4维

    extra特征（可开关，use_extra=True时启用）:
    - RMS: 1维
    - 峰值因子: 1维
    - 时域窗级: 2维
    - 谱质心: 1维
    - 谱滚降点: 1维
    - 谱通量: 1维
    - 过零率: 1维
    - 谱平坦度: 1维
    - HNR/HNR_std: 2维

    F0特征 (10维，可选):
    - 帧级: f0_hz, voiced, log_f0, d1, d2, jump (6维)
    - 窗级: win_voiced_ratio, win_log_f0_std, win_jump_count, win_f0_range (4维)
    """
    dim = N_MFCC  # MFCC: 13
    if USE_DELTA:
        dim += N_MFCC  # Δ MFCC: 13
    if USE_DELTA2:
        dim += N_MFCC  # ΔΔ MFCC: 13

    # MFCC窗级特征: 4维
    dim += 4

    if use_extra:
        # RMS + 峰值因子 + 时域窗级(2) + flux + zcr + flatness = 7维
        # 注：谱质心和谱滚降点已移除
        dim += 7

        # 声门质量特征: 2维（只保留HNR）
        dim += 2

    if use_f0:
        dim += 10  # F0帧级(6) + F0窗级(4)

    return dim


def get_image_feature_dim(use_f0: bool = False) -> int:
    """获取图像特征的维度。
    
    图像特征由HOG + LBP + 可选F0融合组成：
    - HOG: 取决于patch大小和HOG参数
    - LBP: LBP_N_BINS维直方图
    - F0融合: 12维（可选）
    
    Args:
        use_f0: 是否包含F0融合特征
    
    Returns:
        dim: 特征维度
    """
    if not HAS_SKIMAGE:
        raise ImportError("图像特征需要安装 scikit-image: pip install scikit-image")
    
    # 计算patch大小
    patch_width = 2 * IMAGE_PATCH_CONTEXT + 1  # 时间方向帧数
    patch_height = IMAGE_N_MELS                 # mel bins
    
    # HOG特征维度（通过实际计算获得，因为边界处理复杂）
    # 先用一个dummy patch估算
    dummy_patch = np.zeros((patch_height, patch_width), dtype=np.float32)
    hog_features = hog(
        dummy_patch,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        feature_vector=True
    )
    hog_dim = len(hog_features)
    
    # LBP特征维度
    lbp_dim = LBP_N_BINS
    
    dim = hog_dim + lbp_dim
    
    # F0融合特征维度
    if use_f0:
        dim += get_image_f0_feature_dim()  # 12维
    
    return dim


def _compute_log_mel_spectrogram(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """计算log-mel频谱图。
    
    频率范围说明：
    - fmin: 最低频率，覆盖气泡音的低频脉冲（30-80Hz）
    - fmax: 最高频率，覆盖人声基频+低次谐波（建议2000Hz以内）
    
    聚焦人声范围的好处：
    - 64个mel bins集中在更小的频率范围，分辨率更高
    - 去除高频噪声（气息、环境噪声）
    - 特征更聚焦于气泡音的"脉冲纹理"
    
    Args:
        y: 音频信号
        sr: 采样率
    
    Returns:
        log_mel: (n_mels, n_frames) 的log-mel频谱图
    """
    # 计算mel频谱（使用配置文件中的频率范围）
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_SIZE,
        win_length=WINDOW_SIZE,
        n_mels=IMAGE_N_MELS,
        fmin=MEL_FMIN,    # 从config读取，默认50Hz
        fmax=MEL_FMAX     # 从config读取，默认2000Hz
    )
    
    # 转换为log scale（添加小值避免log(0)）
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    
    return log_mel


def _extract_hog_features(patch: np.ndarray) -> np.ndarray:
    """提取单个patch的HOG特征。
    
    Args:
        patch: (n_mels, n_frames) 的图像patch
    
    Returns:
        hog_feat: HOG特征向量
    """
    hog_feat = hog(
        patch,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        feature_vector=True
    )
    return hog_feat.astype(np.float32)


def _extract_lbp_features(patch: np.ndarray) -> np.ndarray:
    """提取单个patch的LBP直方图特征。
    
    Args:
        patch: (n_mels, n_frames) 的图像patch
    
    Returns:
        lbp_hist: LBP直方图特征
    """
    # 归一化到0-255（LBP需要整数图像）
    patch_norm = patch - patch.min()
    if patch_norm.max() > 0:
        patch_norm = (patch_norm / patch_norm.max() * 255).astype(np.uint8)
    else:
        patch_norm = patch_norm.astype(np.uint8)
    
    # 计算LBP
    lbp = local_binary_pattern(patch_norm, LBP_N_POINTS, LBP_RADIUS, method='uniform')
    
    # 计算直方图（uniform LBP有 n_points + 2 个bins，我们截取前 LBP_N_BINS 个）
    hist, _ = np.histogram(lbp.ravel(), bins=LBP_N_BINS, range=(0, LBP_N_BINS))
    
    # 归一化
    hist = hist.astype(np.float32)
    if hist.sum() > 0:
        hist = hist / hist.sum()
    
    return hist


def _prepare_f0_features_for_image(f0: np.ndarray, n_frames: int) -> np.ndarray:
    """为图像特征路径准备F0融合特征。
    
    专门针对气泡音在F0上的异常表现设计：
    1. 半频/倍频跳变 - 气泡音处F0检测算法容易出现八度误差
    2. 断裂为零 - 气泡音的非周期性导致F0检测失败
    3. 不稳定性 - 气泡音处F0值波动剧烈
    
    特征说明（共12维）：
    帧级特征（4维）：
    - log_f0: 对数基频（归一化后）
    - voiced: 有声标志
    - f0_delta: F0变化率（帧间差分）
    - f0_delta2: F0加速度（二阶差分）
    
    窗级异常特征（8维）：
    - win_voiced_ratio: 窗口内有声比例（断裂检测）
    - win_zero_burst: 零值突变次数（有声->无声->有声的断裂模式）
    - win_f0_std: 窗口内F0标准差（不稳定性）
    - win_octave_jump: 窗口内八度跳变次数（半频/倍频检测）
    - win_f0_range: 窗口内F0范围（归一化）
    - win_f0_entropy: 窗口内F0熵（混乱程度）
    - win_sudden_drop: 突然下降次数（F0骤降到一半以下）
    - win_sudden_rise: 突然上升次数（F0骤升到两倍以上）
    
    Args:
        f0: 外部F0数组（10ms一帧）
        n_frames: 目标帧数
    
    Returns:
        features: (n_frames, 12) 的特征矩阵
    """
    if f0 is None:
        return np.zeros((n_frames, 0), dtype=np.float32)
    
    f0 = np.asarray(f0).flatten()
    
    # 对齐长度
    if len(f0) >= n_frames:
        f0_aligned = f0[:n_frames].astype(np.float32)
    else:
        pad_val = f0[-1] if len(f0) > 0 else 0.0
        f0_aligned = np.pad(f0.astype(np.float32), (0, n_frames - len(f0)), 
                           mode='constant', constant_values=pad_val)
    
    # ========== 帧级特征 ==========
    # 有声标志
    voiced = (f0_aligned > 0).astype(np.float32)
    
    # log-F0（无声置0）
    safe_f0 = np.where(f0_aligned > 0, f0_aligned, 1.0)
    log_f0 = np.log2(safe_f0)  # 使用log2方便八度计算
    log_f0 = np.where(f0_aligned > 0, log_f0, 0.0).astype(np.float32)
    
    # 归一化log_f0（只对有声部分）
    voiced_mask = voiced > 0
    if np.sum(voiced_mask) > 0:
        log_f0_mean = np.mean(log_f0[voiced_mask])
        log_f0_std = np.std(log_f0[voiced_mask]) + 1e-6
        log_f0_norm = np.where(voiced_mask, (log_f0 - log_f0_mean) / log_f0_std, 0.0)
    else:
        log_f0_norm = log_f0
    
    # F0变化率（一阶差分）
    f0_delta = np.concatenate([[0.0], np.diff(log_f0)]).astype(np.float32)
    
    # F0加速度（二阶差分）
    f0_delta2 = np.concatenate([[0.0], np.diff(f0_delta)]).astype(np.float32)
    
    # ========== 窗级异常特征 ==========
    ctx = IMAGE_F0_CONTEXT
    
    win_voiced_ratio = np.zeros(n_frames, dtype=np.float32)
    win_zero_burst = np.zeros(n_frames, dtype=np.float32)
    win_f0_std = np.zeros(n_frames, dtype=np.float32)
    win_octave_jump = np.zeros(n_frames, dtype=np.float32)
    win_f0_range = np.zeros(n_frames, dtype=np.float32)
    win_f0_entropy = np.zeros(n_frames, dtype=np.float32)
    win_sudden_drop = np.zeros(n_frames, dtype=np.float32)
    win_sudden_rise = np.zeros(n_frames, dtype=np.float32)
    
    for i in range(n_frames):
        start = max(0, i - ctx)
        end = min(n_frames, i + ctx + 1)
        win_size = end - start
        
        win_voiced = voiced[start:end]
        win_log_f0 = log_f0[start:end]
        win_f0 = f0_aligned[start:end]
        win_delta = f0_delta[start:end]
        
        # 1. 有声比例
        win_voiced_ratio[i] = np.mean(win_voiced)
        
        # 2. 零值突变（有声->无声->有声的断裂模式）
        voiced_diff = np.diff(win_voiced)
        # 统计 1->0 和 0->1 的转换次数
        win_zero_burst[i] = np.sum(np.abs(voiced_diff)) / (2 * win_size)
        
        # 3. F0标准差（只对有声部分）
        win_voiced_mask = win_voiced > 0
        if np.sum(win_voiced_mask) > 1:
            win_f0_std[i] = np.std(win_log_f0[win_voiced_mask])
        
        # 4. 八度跳变检测（|Δlog2(f0)| > 0.6 约等于半频或倍频）
        # 只在连续有声帧之间检测
        voiced_indices = np.where(win_voiced > 0)[0]
        if len(voiced_indices) > 1:
            octave_jumps = 0
            for j in range(1, len(voiced_indices)):
                if voiced_indices[j] - voiced_indices[j-1] == 1:  # 连续有声
                    idx_curr = voiced_indices[j]
                    idx_prev = voiced_indices[j-1]
                    delta_log = abs(win_log_f0[idx_curr] - win_log_f0[idx_prev])
                    if delta_log > F0_OCTAVE_THRESHOLD:  # 约为八度的60%
                        octave_jumps += 1
            win_octave_jump[i] = octave_jumps / win_size
        
        # 5. F0范围（归一化到均值）
        voiced_f0 = win_f0[win_voiced_mask]
        if len(voiced_f0) > 1:
            f0_mean = np.mean(voiced_f0)
            if f0_mean > 0:
                win_f0_range[i] = (np.max(voiced_f0) - np.min(voiced_f0)) / f0_mean
        
        # 6. F0熵（衡量混乱程度，使用直方图）
        if len(voiced_f0) > 3:
            # 将F0分成5个bins
            try:
                hist, _ = np.histogram(voiced_f0, bins=5)
                hist = hist / (hist.sum() + 1e-10)
                entropy = -np.sum(hist * np.log(hist + 1e-10))
                win_f0_entropy[i] = entropy / np.log(5)  # 归一化到[0,1]
            except:
                pass
        
        # 7. 突然下降次数（F0骤降到一半以下，即Δlog2 < -1）
        sudden_drops = np.sum(win_delta < -1.0)
        win_sudden_drop[i] = sudden_drops / win_size
        
        # 8. 突然上升次数（F0骤升到两倍以上，即Δlog2 > 1）
        sudden_rises = np.sum(win_delta > 1.0)
        win_sudden_rise[i] = sudden_rises / win_size
    
    # 合并所有特征
    return np.stack([
        log_f0_norm.astype(np.float32),      # 归一化log_f0
        voiced,                               # 有声标志
        f0_delta,                             # 一阶差分
        f0_delta2,                            # 二阶差分
        win_voiced_ratio,                     # 窗口有声比例
        win_zero_burst,                       # 零值突变
        win_f0_std,                           # F0标准差
        win_octave_jump,                      # 八度跳变
        win_f0_range,                         # F0范围
        win_f0_entropy,                       # F0熵
        win_sudden_drop,                      # 突然下降
        win_sudden_rise                       # 突然上升
    ], axis=1)


def get_image_f0_feature_dim() -> int:
    """获取图像特征路径中F0融合特征的维度。
    
    Returns:
        dim: F0特征维度（12维）
    """
    return 12


def _get_cache_path(wav_path: str, use_f0: bool = False) -> Path:
    """获取特征缓存文件路径。
    
    缓存key基于：文件名 + 文件修改时间 + 参数hash
    这样当文件内容修改后，会自动重新计算特征。
    """
    import os
    FEATURE_CACHE_DIR.mkdir(exist_ok=True)
    
    # 生成缓存key
    stem = Path(wav_path).stem
    
    # 获取文件修改时间（作为内容变化的标识）
    try:
        mtime = os.path.getmtime(wav_path)
        mtime_str = f"_{int(mtime)}"
    except OSError:
        mtime_str = ""
    
    # 参数hash：包含影响特征的关键参数
    params_str = f"hog{HOG_ORIENTATIONS}_{HOG_PIXELS_PER_CELL}_{HOG_CELLS_PER_BLOCK}_lbp{LBP_RADIUS}_{LBP_N_POINTS}_{LBP_N_BINS}_ctx{IMAGE_PATCH_CONTEXT}_f0{use_f0}"
    params_hash = hashlib.md5(params_str.encode()).hexdigest()[:8]
    
    cache_name = f"{stem}{mtime_str}_img_{params_hash}.npz"
    return FEATURE_CACHE_DIR / cache_name


def _extract_patch_features_batch(log_mel_padded: np.ndarray, n_frames: int, ctx: int, 
                                   n_jobs: int = -1) -> np.ndarray:
    """批量提取图像patch特征（并行化版本）。
    
    Args:
        log_mel_padded: 填充后的log-mel频谱图
        n_frames: 原始帧数
        ctx: 上下文半径
        n_jobs: 并行进程数（-1表示使用所有核心）
    
    Returns:
        features: (n_frames, feat_dim) 特征矩阵
    """
    def extract_single_frame(i):
        patch = log_mel_padded[:, i:i + 2*ctx + 1]
        hog_feat = _extract_hog_features(patch)
        lbp_feat = _extract_lbp_features(patch)
        return np.concatenate([hog_feat, lbp_feat])
    
    if HAS_JOBLIB and n_frames > 1000:
        # 对于大量帧，使用并行计算
        # 使用较大的batch_size减少调度开销
        results = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(extract_single_frame)(i) for i in range(n_frames)
        )
        features = np.array(results, dtype=np.float32)
    else:
        # 对于少量帧，使用向量化循环
        feat_dim = get_image_feature_dim()
        features = np.zeros((n_frames, feat_dim), dtype=np.float32)
        for i in range(n_frames):
            features[i] = extract_single_frame(i)
    
    return features


def extract_image_patch_features(y, sr=SAMPLE_RATE, normalize_utterance: bool = True, 
                                  augment: bool = False, f0: np.ndarray = None,
                                  wav_path: str = None, use_cache: bool = True):
    """
    对整段音频提取逐帧的图像patch特征（HOG + LBP + 可选F0融合）。
    
    每帧以该帧为中心，取前后 IMAGE_PATCH_CONTEXT 帧构成一个 (n_mels, patch_width) 的图像patch，
    然后提取 HOG 和 LBP 特征并拼接。可选地融合 F0 异常特征。
    
    性能优化：
    - 支持特征缓存（首次提取后保存到磁盘，后续直接加载）
    - 支持并行计算（使用joblib加速HOG/LBP提取）
    
    Args:
        y: 音频信号
        sr: 采样率
        normalize_utterance: 是否对整首歌的log-mel做均值方差标准化（推荐True）
        augment: 是否应用频谱图级数据增强（SpecAugment）
        f0: 可选的外部F0数组，用于融合F0异常特征（气泡音检测增强）
        wav_path: 原始wav文件路径（用于缓存key）
        use_cache: 是否使用缓存（默认True）
    
    Returns:
        features: (n_frames, n_features) 特征矩阵
        frame_times: 每帧的中心时间点
    """
    if not HAS_SKIMAGE:
        raise ImportError("图像特征需要安装 scikit-image: pip install scikit-image")
    
    use_f0_flag = f0 is not None
    
    # 尝试加载缓存（仅非增强模式且有wav_path时）
    if use_cache and wav_path and not augment:
        cache_path = _get_cache_path(wav_path, use_f0=use_f0_flag)
        if cache_path.exists():
            try:
                cached = np.load(cache_path)
                return cached['features'], cached['frame_times']
            except Exception:
                pass  # 缓存损坏，重新计算
    
    # 确保音频为单声道
    if len(y.shape) > 1:
        y = y.mean(axis=1)
    
    # 计算log-mel频谱图
    log_mel = _compute_log_mel_spectrogram(y, sr)  # (n_mels, n_frames)
    
    # 整体归一化（Utterance-level CMVN）
    if normalize_utterance:
        mel_mean = np.mean(log_mel, axis=1, keepdims=True)
        mel_std = np.std(log_mel, axis=1, keepdims=True) + 1e-8
        log_mel = (log_mel - mel_mean) / mel_std
    
    # 应用频谱图级数据增强（仅对训练数据）
    if augment:
        log_mel = apply_spec_augment(log_mel)
    
    n_mels, n_frames = log_mel.shape
    ctx = IMAGE_PATCH_CONTEXT
    
    # 预先pad频谱图，方便边界帧也能取到完整patch
    log_mel_padded = np.pad(log_mel, ((0, 0), (ctx, ctx)), mode='reflect')
    
    # 【性能优化】使用批量/并行提取
    features = _extract_patch_features_batch(log_mel_padded, n_frames, ctx)
    
    # 融合F0特征（可选）
    if f0 is not None:
        f0_features = _prepare_f0_features_for_image(f0, n_frames)
        if f0_features.shape[1] > 0:
            features = np.hstack([features, f0_features])
    
    # 计算每帧的中心时间
    frame_times = librosa.frames_to_time(
        np.arange(n_frames),
        sr=sr,
        hop_length=HOP_SIZE
    )
    
    # 保存缓存（仅非增强模式且有wav_path时）
    if use_cache and wav_path and not augment:
        cache_path = _get_cache_path(wav_path, use_f0=use_f0_flag)
        try:
            np.savez_compressed(cache_path, features=features, frame_times=frame_times)
        except Exception:
            pass  # 保存失败不影响正常流程
    
    return features, frame_times


def load_audio(audio_path, sr=SAMPLE_RATE):
    """
    加载音频文件
    
    Args:
        audio_path: 音频文件路径
        sr: 目标采样率
    
    Returns:
        y: 音频信号
        sr: 采样率
    """
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    return y, sr


if __name__ == "__main__":
    # 测试特征提取
    print(f"帧级特征维度（无F0）: {get_feature_dim()}")
    print(f"帧级特征维度（有F0）: {get_feature_dim(use_f0=True)}")
    
    if HAS_SKIMAGE:
        print(f"图像特征维度（无F0）: {get_image_feature_dim()}")
        print(f"图像特征维度（有F0）: {get_image_feature_dim(use_f0=True)}")
        print(f"图像F0融合特征维度: {get_image_f0_feature_dim()}")
    else:
        print("图像特征: scikit-image 未安装")
    
    # 生成测试信号
    test_signal = np.random.randn(SAMPLE_RATE * 2)  # 2秒随机信号
    test_f0 = np.random.rand(200) * 200 + 100  # 模拟F0（100-300Hz）
    test_f0[50:60] = 0  # 模拟断裂
    test_f0[100] = test_f0[99] * 2  # 模拟倍频跳变
    test_f0[150] = test_f0[149] * 0.5  # 模拟半频跳变
    
    # 测试帧级特征
    features, times = extract_frame_features(test_signal)
    print(f"帧级特征矩阵形状: {features.shape}")
    print(f"时间点数量: {len(times)}")
    
    # 测试图像特征
    if HAS_SKIMAGE:
        img_features, img_times = extract_image_patch_features(test_signal)
        print(f"图像特征矩阵形状（无F0）: {img_features.shape}")
        
        # 测试带F0的图像特征
        img_features_f0, _ = extract_image_patch_features(test_signal, f0=test_f0)
        print(f"图像特征矩阵形状（有F0）: {img_features_f0.shape}")
        print(f"图像特征时间点数量: {len(img_times)}")