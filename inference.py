"""
气泡音检测 - 推理与后处理模块
"""

import numpy as np
from scipy.ndimage import median_filter
from typing import List, Tuple, Optional, Dict
import os

from config import (
    SAMPLE_RATE, HOP_SIZE_MS,
    PROBABILITY_THRESHOLD, MEDIAN_FILTER_SIZE,
    MIN_DURATION_MS, MERGE_GAP_MS
)
from feature_extractor import load_audio, extract_frame_features

# 尝试导入图像特征提取
try:
    from feature_extractor import extract_image_patch_features, HAS_SKIMAGE
except ImportError:
    HAS_SKIMAGE = False
    extract_image_patch_features = None

from model_trainer import load_model


def _load_f0_for_audio(f0_dir: str, audio_path: str):
    if not f0_dir:
        return None
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    f0_path = os.path.join(f0_dir, f"{stem}.f0.npy")
    if not os.path.exists(f0_path):
        return None
    try:
        return np.load(f0_path)
    except Exception as e:
        print(f"警告: F0文件加载失败 {f0_path}: {e}")
        return None


class CreakVoiceDetector:
    """
    气泡音检测器
    """

    def __init__(self, model_path: str = None, scaler_path: str = None, 
                 use_f0: bool = False, f0_dir: str = None, use_extra: bool = True,
                 feature_mode: str = "frame"):
        """
        初始化检测器

        Args:
            model_path: 模型文件路径
            scaler_path: 标准化器文件路径
            use_f0: 是否启用外部F0特征（仅frame模式有效）
            f0_dir: 外部F0文件目录（仅frame模式有效）
            use_extra: 是否使用额外特征（仅frame模式有效）
            feature_mode: 特征模式 "frame" 或 "image"
        """
        self.model, self.scaler = load_model(model_path, scaler_path) if model_path else (None, None)

        self.use_f0 = bool(use_f0)
        self.f0_dir = f0_dir
        self.use_extra = bool(use_extra)
        self.feature_mode = feature_mode

        # 后处理参数
        self.prob_threshold = PROBABILITY_THRESHOLD
        self.median_filter_size = MEDIAN_FILTER_SIZE
        self.min_duration_ms = MIN_DURATION_MS
        self.merge_gap_ms = MERGE_GAP_MS

    def set_model(self, model, scaler=None):
        """设置模型"""
        self.model = model
        self.scaler = scaler

    def predict_frames(self, audio_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        对音频进行逐帧预测

        Args:
            audio_path: 音频文件路径

        Returns:
            frame_times: 帧时间点数组
            raw_probs: 原始预测概率
            smoothed_probs: 平滑后的概率
        """
        if self.model is None:
            raise ValueError("模型未加载，请先调用 set_model() 或初始化时指定 model_path")

        # 加载音频并提取特征
        y, sr = load_audio(audio_path)

        # 可选加载F0（两种模式都可能用到）
        f0 = None
        if self.use_f0:
            f0 = _load_f0_for_audio(self.f0_dir, audio_path)
            if f0 is None:
                raise ValueError(f"启用F0特征但未找到对应F0文件: {os.path.splitext(os.path.basename(audio_path))[0]}.f0.npy")

        if self.feature_mode == "image":
            # 图像特征模式（可融合F0）
            if not HAS_SKIMAGE or extract_image_patch_features is None:
                raise ImportError("图像特征模式需要安装 scikit-image: pip install scikit-image")
            features, frame_times = extract_image_patch_features(y, sr, f0=f0)
        else:
            # 默认帧级特征模式
            features, frame_times = extract_frame_features(y, sr, f0=f0, use_extra=self.use_extra)

        # 标准化
        if self.scaler is not None:
            features = self.scaler.transform(features)

        # 预测概率
        raw_probs = self.model.predict_proba(features)[:, 1]

        # 中值滤波平滑
        smoothed_probs = median_filter(raw_probs, size=self.median_filter_size)

        return frame_times, raw_probs, smoothed_probs
    
    def detect(self, audio_path: str,
               prob_threshold: float = None,
               min_duration_ms: float = None,
               merge_gap_ms: float = None) -> List[Tuple[float, float, float]]:
        """
        检测气泡音时间段
        
        Args:
            audio_path: 音频文件路径
            prob_threshold: 概率阈值 (可覆盖默认值)
            min_duration_ms: 最短持续时长 (可覆盖默认值)
            merge_gap_ms: 合并间隔阈值 (可覆盖默认值)
        
        Returns:
            segments: [(start_time, end_time, avg_prob), ...] 检测到的气泡音时间段
        """
        # 使用参数或默认值
        threshold = prob_threshold if prob_threshold is not None else self.prob_threshold
        min_dur = min_duration_ms if min_duration_ms is not None else self.min_duration_ms
        merge_gap = merge_gap_ms if merge_gap_ms is not None else self.merge_gap_ms
        
        # 获取帧级预测
        frame_times, raw_probs, smoothed_probs = self.predict_frames(audio_path)
        
        # 阈值化
        binary_pred = (smoothed_probs >= threshold).astype(int)
        
        # 提取连续片段
        segments = self._extract_segments(frame_times, binary_pred, smoothed_probs)
        
        # 过滤过短片段
        min_dur_sec = min_dur / 1000.0
        segments = [(s, e, p) for (s, e, p) in segments if (e - s) >= min_dur_sec]
        
        # 合并相近片段
        segments = self._merge_segments(segments, merge_gap / 1000.0)
        
        return segments
    
    def _extract_segments(self, frame_times: np.ndarray,
                          binary_pred: np.ndarray,
                          probs: np.ndarray) -> List[Tuple[float, float, float]]:
        """
        从二值预测中提取连续片段
        
        Args:
            frame_times: 帧时间点
            binary_pred: 二值预测 (0/1)
            probs: 概率值
        
        Returns:
            segments: [(start, end, avg_prob), ...]
        """
        segments = []
        hop_sec = HOP_SIZE_MS / 1000.0
        # 根据 feature_mode 动态计算 half_window
        if self.feature_mode == 'image':
            from feature_extractor import IMAGE_PATCH_CONTEXT
            half_window = (2 * IMAGE_PATCH_CONTEXT + 1) * hop_sec / 2.0  # 155ms for IMAGE_PATCH_CONTEXT=15
        else:
            half_window = hop_sec / 2.0  # 5ms for frame mode
        
        in_segment = False
        segment_start = 0
        segment_probs = []
        
        for i, (t, pred, prob) in enumerate(zip(frame_times, binary_pred, probs)):
            if pred == 1 and not in_segment:
                # 开始新片段
                in_segment = True
                segment_start = t - half_window
                segment_probs = [prob]
            elif pred == 1 and in_segment:
                # 继续当前片段
                segment_probs.append(prob)
            elif pred == 0 and in_segment:
                # 结束当前片段
                in_segment = False
                segment_end = frame_times[i - 1] + half_window
                avg_prob = np.mean(segment_probs)
                segments.append((segment_start, segment_end, avg_prob))
                segment_probs = []
        
        # 处理最后一个片段
        if in_segment:
            segment_end = frame_times[-1] + half_window
            avg_prob = np.mean(segment_probs)
            segments.append((segment_start, segment_end, avg_prob))
        
        return segments
    
    def _merge_segments(self, segments: List[Tuple[float, float, float]],
                        max_gap: float) -> List[Tuple[float, float, float]]:
        """
        合并间隔小于阈值的相邻片段
        
        Args:
            segments: 片段列表
            max_gap: 最大合并间隔（秒）
        
        Returns:
            merged: 合并后的片段列表
        """
        if len(segments) == 0:
            return []
        
        # 按起始时间排序
        segments = sorted(segments, key=lambda x: x[0])
        
        merged = [segments[0]]
        
        for (start, end, prob) in segments[1:]:
            last_start, last_end, last_prob = merged[-1]
            
            if start - last_end <= max_gap:
                # 合并
                new_end = end
                new_prob = (last_prob + prob) / 2  # 平均概率
                merged[-1] = (last_start, new_end, new_prob)
            else:
                merged.append((start, end, prob))
        
        return merged


def detect_creaky_voice(audio_path: str,
                        model_path: str = None,
                        scaler_path: str = None,
                        **kwargs) -> List[Tuple[float, float, float]]:
    """
    便捷函数：检测音频中的气泡音
    
    Args:
        audio_path: 音频文件路径
        model_path: 模型路径
        scaler_path: 标准化器路径
        **kwargs: 其他参数传递给 detect()
    
    Returns:
        segments: [(start, end, prob), ...] 气泡音时间段
    """
    detector = CreakVoiceDetector(model_path, scaler_path)
    return detector.detect(audio_path, **kwargs)


def format_segments(segments: List[Tuple[float, float, float]],
                    format_type: str = "readable") -> str:
    """
    格式化输出检测结果
    
    Args:
        segments: 检测结果
        format_type: 输出格式 ("readable", "csv", "json")
    
    Returns:
        formatted: 格式化字符串
    """
    if format_type == "readable":
        lines = ["检测到的气泡音片段:"]
        for i, (start, end, prob) in enumerate(segments, 1):
            lines.append(f"  [{i}] {start:.3f}s ~ {end:.3f}s (置信度: {prob:.2f}, 时长: {(end-start)*1000:.0f}ms)")
        lines.append(f"\n共检测到 {len(segments)} 个气泡音片段")
        return "\n".join(lines)
    
    elif format_type == "csv":
        lines = ["start,end,probability,duration_ms"]
        for (start, end, prob) in segments:
            lines.append(f"{start:.3f},{end:.3f},{prob:.3f},{(end-start)*1000:.0f}")
        return "\n".join(lines)
    
    elif format_type == "json":
        import json
        data = [
            {"start": round(s, 3), "end": round(e, 3), 
             "probability": round(p, 3), "duration_ms": round((e-s)*1000)}
            for (s, e, p) in segments
        ]
        return json.dumps(data, indent=2, ensure_ascii=False)
    
    else:
        raise ValueError(f"未知的格式类型: {format_type}")


# ==================== TextGrid 输出功能 ====================

def segments_to_textgrid(segments: List[Tuple[float, float, float]], 
                         audio_duration: float,
                         tier_name: str = "creaky") -> str:
    """
    将检测结果转换为 TextGrid 格式
    
    Args:
        segments: [(start, end, prob), ...] 检测到的气泡音时间段
        audio_duration: 音频总时长（秒）
        tier_name: TextGrid 中的 tier 名称
    
    Returns:
        textgrid_content: TextGrid 格式的字符串
    """
    # 构建 intervals：需要在气泡音段之间填充非气泡音段
    intervals = []
    current_time = 0.0
    
    for (start, end, prob) in sorted(segments, key=lambda x: x[0]):
        # 如果当前位置到气泡音开始有间隔，填充空白
        if start > current_time:
            intervals.append((current_time, start, ""))
        # 添加气泡音段
        intervals.append((start, end, "1"))
        current_time = end
    
    # 填充最后的空白
    if current_time < audio_duration:
        intervals.append((current_time, audio_duration, ""))
    
    # 如果没有检测到任何气泡音，创建一个空白段
    if len(intervals) == 0:
        intervals.append((0.0, audio_duration, ""))
    
    # 生成 TextGrid 文件内容
    lines = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        '',
        f'xmin = 0',
        f'xmax = {audio_duration}',
        'tiers? <exists>',
        'size = 1',
        'item []:',
        '    item [1]:',
        '        class = "IntervalTier"',
        f'        name = "{tier_name}"',
        '        xmin = 0',
        f'        xmax = {audio_duration}',
        f'        intervals: size = {len(intervals)}'
    ]
    
    for i, (start, end, label) in enumerate(intervals, 1):
        lines.extend([
            f'        intervals [{i}]:',
            f'            xmin = {start}',
            f'            xmax = {end}',
            f'            text = "{label}"'
        ])
    
    return '\n'.join(lines)


def save_textgrid(segments: List[Tuple[float, float, float]],
                  audio_path: str,
                  output_path: str,
                  tier_name: str = "creaky"):
    """
    将检测结果保存为 TextGrid 文件
    
    Args:
        segments: 检测到的气泡音时间段
        audio_path: 原始音频文件路径（用于获取时长）
        output_path: TextGrid 输出路径
        tier_name: tier 名称
    """
    import librosa
    
    # 获取音频时长
    duration = librosa.get_duration(path=audio_path)
    
    # 生成 TextGrid 内容
    content = segments_to_textgrid(segments, duration, tier_name)
    
    # 保存
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(content)


# ==================== 评估功能 ====================

def load_ground_truth_from_textgrid(textgrid_path: str, 
                                    tier_name: str = "creaky",
                                    positive_labels: List[str] = None) -> List[Tuple[float, float]]:
    """
    从 TextGrid 文件加载气泡音标注
    
    Args:
        textgrid_path: TextGrid 文件路径
        tier_name: tier 名称
        positive_labels: 正类标签列表
    
    Returns:
        segments: [(start, end), ...] 气泡音时间段
    """
    import textgrid
    
    if positive_labels is None:
        positive_labels = ["1", "c", "C"]
    
    tg = textgrid.TextGrid.fromFile(textgrid_path)
    
    # 查找目标 tier
    target_tier = None
    for tier in tg.tiers:
        if tier.name.lower() == tier_name.lower():
            target_tier = tier
            break
    
    if target_tier is None:
        raise ValueError(f"未找到 tier: {tier_name}")
    
    # 提取正类段
    segments = []
    for interval in target_tier:
        if interval.mark.strip() in positive_labels:
            segments.append((interval.minTime, interval.maxTime))
    
    return segments


def evaluate_detection(pred_segments: List[Tuple[float, float, float]],
                       gt_segments: List[Tuple[float, float]],
                       audio_duration: float,
                       iou_threshold: float = 0.3) -> Dict:
    """
    评估检测结果
    
    Args:
        pred_segments: 预测的气泡音时间段 [(start, end, prob), ...]
        gt_segments: 标注的气泡音时间段 [(start, end), ...]
        audio_duration: 音频总时长
        iou_threshold: 段级匹配的 IoU 阈值
    
    Returns:
        metrics: 评估指标字典
    """
    # ===== 1. 帧级评估 (基于时间点采样) =====
    # 以 10ms 为单位采样
    sample_step = 0.01  # 10ms
    time_points = np.arange(0, audio_duration, sample_step)
    
    # 生成帧级标签
    gt_frames = np.zeros(len(time_points), dtype=int)
    pred_frames = np.zeros(len(time_points), dtype=int)
    
    for (start, end) in gt_segments:
        mask = (time_points >= start) & (time_points < end)
        gt_frames[mask] = 1
    
    for (start, end, _) in pred_segments:
        mask = (time_points >= start) & (time_points < end)
        pred_frames[mask] = 1
    
    # 计算帧级指标
    tp_frames = np.sum((pred_frames == 1) & (gt_frames == 1))
    fp_frames = np.sum((pred_frames == 1) & (gt_frames == 0))
    fn_frames = np.sum((pred_frames == 0) & (gt_frames == 1))
    tn_frames = np.sum((pred_frames == 0) & (gt_frames == 0))
    
    frame_precision = tp_frames / (tp_frames + fp_frames) if (tp_frames + fp_frames) > 0 else 0
    frame_recall = tp_frames / (tp_frames + fn_frames) if (tp_frames + fn_frames) > 0 else 0
    frame_f1 = 2 * frame_precision * frame_recall / (frame_precision + frame_recall) if (frame_precision + frame_recall) > 0 else 0
    
    # ===== 2. 段级评估 (基于 IoU 匹配) =====
    def calc_iou(seg1, seg2):
        """计算两个时间段的 IoU"""
        s1, e1 = seg1
        s2, e2 = seg2
        inter_start = max(s1, s2)
        inter_end = min(e1, e2)
        if inter_start >= inter_end:
            return 0.0
        inter = inter_end - inter_start
        union = (e1 - s1) + (e2 - s2) - inter
        return inter / union if union > 0 else 0.0
    
    # 对每个 GT 段找最佳匹配的预测段
    gt_matched = [False] * len(gt_segments)
    pred_matched = [False] * len(pred_segments)
    
    for i, gt_seg in enumerate(gt_segments):
        best_iou = 0
        best_j = -1
        for j, pred_seg in enumerate(pred_segments):
            iou = calc_iou(gt_seg, (pred_seg[0], pred_seg[1]))
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= iou_threshold and best_j >= 0:
            gt_matched[i] = True
            pred_matched[best_j] = True
    
    tp_segments = sum(gt_matched)
    fn_segments = len(gt_segments) - tp_segments  # 漏检的 GT 段
    fp_segments = len([m for m in pred_matched if not m])  # 误报的预测段
    
    segment_precision = tp_segments / len(pred_segments) if len(pred_segments) > 0 else 0
    segment_recall = tp_segments / len(gt_segments) if len(gt_segments) > 0 else 0
    segment_f1 = 2 * segment_precision * segment_recall / (segment_precision + segment_recall) if (segment_precision + segment_recall) > 0 else 0
    
    return {
        # 帧级指标
        "frame_precision": frame_precision,
        "frame_recall": frame_recall,
        "frame_f1": frame_f1,
        "frame_tp": int(tp_frames),
        "frame_fp": int(fp_frames),
        "frame_fn": int(fn_frames),
        "frame_tn": int(tn_frames),
        
        # 段级指标
        "segment_precision": segment_precision,
        "segment_recall": segment_recall,
        "segment_f1": segment_f1,
        "segment_tp": tp_segments,
        "segment_fp": fp_segments,
        "segment_fn": fn_segments,
        
        # 统计
        "gt_count": len(gt_segments),
        "pred_count": len(pred_segments),
    }


def format_evaluation_report(metrics: Dict, 
                              gt_segments: List[Tuple[float, float]],
                              pred_segments: List[Tuple[float, float, float]]) -> str:
    """
    格式化评估报告
    
    Args:
        metrics: 评估指标
        gt_segments: 标注时间段
        pred_segments: 预测时间段
    
    Returns:
        report: 格式化的报告字符串
    """
    lines = [
        "=" * 60,
        "气泡音检测 - 评估报告",
        "=" * 60,
        "",
        "【统计信息】",
        f"  标注气泡音段数: {metrics['gt_count']}",
        f"  预测气泡音段数: {metrics['pred_count']}",
        "",
        "【帧级指标】(10ms 采样)",
        f"  Recall (召回率):    {metrics['frame_recall']:.4f}  <- 不漏检指标",
        f"  Precision (精确率): {metrics['frame_precision']:.4f}",
        f"  F1 Score:           {metrics['frame_f1']:.4f}",
        f"  TP: {metrics['frame_tp']}, FP: {metrics['frame_fp']}, FN: {metrics['frame_fn']}, TN: {metrics['frame_tn']}",
        "",
        "【段级指标】(IoU >= 0.3 视为匹配)",
        f"  Recall (召回率):    {metrics['segment_recall']:.4f}  <- 不漏检指标",
        f"  Precision (精确率): {metrics['segment_precision']:.4f}",
        f"  F1 Score:           {metrics['segment_f1']:.4f}",
        f"  命中: {metrics['segment_tp']}, 误报: {metrics['segment_fp']}, 漏检: {metrics['segment_fn']}",
        "",
    ]
    
    # 详细对比
    if len(gt_segments) > 0 or len(pred_segments) > 0:
        lines.append("【标注 vs 预测 对比】")
        lines.append("-" * 60)
        lines.append("标注气泡音:")
        if len(gt_segments) == 0:
            lines.append("  (无)")
        else:
            for i, (s, e) in enumerate(gt_segments, 1):
                lines.append(f"  [{i}] {s:.3f}s ~ {e:.3f}s (时长: {(e-s)*1000:.0f}ms)")
        
        lines.append("")
        lines.append("预测气泡音:")
        if len(pred_segments) == 0:
            lines.append("  (无)")
        else:
            for i, (s, e, p) in enumerate(pred_segments, 1):
                lines.append(f"  [{i}] {s:.3f}s ~ {e:.3f}s (置信度: {p:.2f}, 时长: {(e-s)*1000:.0f}ms)")
    
    lines.append("=" * 60)
    
    return "\n".join(lines)


if __name__ == "__main__":
    print("推理模块测试")
    print(f"默认概率阈值: {PROBABILITY_THRESHOLD}")
    print(f"默认最短时长: {MIN_DURATION_MS}ms")
    print(f"默认合并间隔: {MERGE_GAP_MS}ms")