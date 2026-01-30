"""
数据检查脚本 - 在训练前验证数据处理流程是否正确

用法:
    python check_data.py --wav <wav文件> --tg <textgrid文件> [--mode frame|image]
    python check_data.py --data_dir data [--mode frame|image]  # 检查整个目录
"""

import argparse
import numpy as np
from pathlib import Path
from typing import List, Tuple
import sys

from config import (
    HOP_SIZE_MS, WINDOW_SIZE_MS, OVERLAP_THRESHOLD, POSITIVE_LABELS, CREAKY_TIER_NAME
)
from data_processor import (
    parse_textgrid, process_single_file, find_matching_files,
    calculate_overlap_ratio
)
from feature_extractor import IMAGE_PATCH_CONTEXT


def format_time(seconds: float) -> str:
    """格式化时间为 mm:ss.mmm"""
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes:02d}:{secs:06.3f}"


def check_single_file(wav_path: str, tg_path: str, feature_mode: str = "frame",
                      verbose: bool = True, show_details: int = 10):
    """
    检查单个文件的数据处理是否正确
    
    Args:
        wav_path: wav 文件路径
        tg_path: TextGrid 文件路径
        feature_mode: 特征模式 "frame" 或 "image"
        verbose: 是否打印详细信息
        show_details: 显示多少个样本详情
    """
    print("=" * 70)
    print(f"数据检查: {Path(wav_path).name}")
    print(f"特征模式: {feature_mode}")
    print("=" * 70)
    
    # 1. 解析 TextGrid 标注
    print("\n【1. TextGrid 标注解析】")
    intervals = parse_textgrid(tg_path)
    print(f"  找到 {len(intervals)} 个气泡音标注段:")
    
    total_creaky_duration = 0
    for i, (start, end) in enumerate(intervals):
        duration_ms = (end - start) * 1000
        total_creaky_duration += duration_ms
        if verbose and i < 20:  # 最多显示20个
            print(f"    [{i+1}] {format_time(start)} ~ {format_time(end)} (时长: {duration_ms:.1f}ms)")
    
    if len(intervals) > 20:
        print(f"    ... (还有 {len(intervals) - 20} 个未显示)")
    
    print(f"  总气泡音时长: {total_creaky_duration:.1f}ms ({total_creaky_duration/1000:.2f}s)")
    
    # 2. 提取特征和标签
    print("\n【2. 特征提取与标签分配】")
    
    features, labels, frame_times = process_single_file(
        wav_path, tg_path,
        feature_mode=feature_mode,
        return_frame_times=True
    )
    
    # 计算使用的窗口大小
    if feature_mode == "image":
        window_ms = (2 * IMAGE_PATCH_CONTEXT + 1) * HOP_SIZE_MS
        window_desc = f"(2*{IMAGE_PATCH_CONTEXT}+1)*{HOP_SIZE_MS}ms = {window_ms}ms (patch覆盖)"
    else:
        window_ms = WINDOW_SIZE_MS
        window_desc = f"{window_ms}ms (STFT窗长)"
    
    print(f"  帧数: {len(frame_times)}")
    print(f"  特征维度: {features.shape[1]}")
    print(f"  标签窗口: {window_desc}")
    print(f"  重叠阈值: {OVERLAP_THRESHOLD * 100:.0f}%")
    
    # 3. 标签统计
    print("\n【3. 标签统计】")
    pos_count = np.sum(labels == 1)
    neg_count = np.sum(labels == 0)
    pos_ratio = pos_count / len(labels) * 100
    
    print(f"  正类(气泡音): {pos_count} ({pos_ratio:.2f}%)")
    print(f"  负类(正常):   {neg_count} ({100-pos_ratio:.2f}%)")
    print(f"  正负比例:     1:{neg_count/max(pos_count,1):.1f}")
    
    # 4. 验证标签是否合理
    print("\n【4. 标签合理性验证】")
    
    # 计算理论上应该有多少正类帧
    half_window_s = window_ms / 2000.0
    theoretical_positive_frames = 0
    
    for center_time in frame_times:
        frame_start = center_time - half_window_s
        frame_end = center_time + half_window_s
        overlap_ratio = calculate_overlap_ratio(frame_start, frame_end, intervals)
        if overlap_ratio >= OVERLAP_THRESHOLD:
            theoretical_positive_frames += 1
    
    print(f"  理论正类帧数: {theoretical_positive_frames}")
    print(f"  实际正类帧数: {pos_count}")
    if theoretical_positive_frames == pos_count:
        print(f"  ✅ 标签计算正确!")
    else:
        print(f"  ⚠️ 标签计算不一致!")
    
    # 5. 抽样检查具体帧的标签
    print(f"\n【5. 抽样检查 (前{show_details}个正类帧)】")
    
    pos_indices = np.where(labels == 1)[0]
    
    if len(pos_indices) == 0:
        print("  ⚠️ 没有正类帧!")
    else:
        check_indices = pos_indices[:show_details]
        print(f"  {'帧序号':<8} {'中心时间':<12} {'窗口范围':<25} {'重叠比例':<10} {'标签':<6} {'对应标注段'}")
        print("  " + "-" * 90)
        
        for idx in check_indices:
            center_time = frame_times[idx]
            frame_start = center_time - half_window_s
            frame_end = center_time + half_window_s
            overlap_ratio = calculate_overlap_ratio(frame_start, frame_end, intervals)
            
            # 找到对应的标注段
            matched_intervals = []
            for (int_start, int_end) in intervals:
                if frame_start < int_end and frame_end > int_start:
                    matched_intervals.append(f"[{format_time(int_start)}~{format_time(int_end)}]")
            
            matched_str = ", ".join(matched_intervals) if matched_intervals else "无"
            
            print(f"  {idx:<8} {format_time(center_time):<12} "
                  f"[{format_time(frame_start)}~{format_time(frame_end)}] "
                  f"{overlap_ratio*100:>6.1f}%    {labels[idx]:<6} {matched_str}")
    
    # 6. 检查边界帧
    print(f"\n【6. 边界帧检查 (标签从0→1或1→0的位置)】")
    
    boundaries = []
    for i in range(1, len(labels)):
        if labels[i] != labels[i-1]:
            boundaries.append((i, labels[i-1], labels[i]))
    
    print(f"  发现 {len(boundaries)} 个边界点")
    
    if boundaries:
        show_boundaries = boundaries[:8]  # 最多显示8个
        print(f"  {'位置':<8} {'变化':<10} {'帧时间':<12} {'窗口范围':<25} {'重叠比例':<10}")
        print("  " + "-" * 70)
        
        for idx, prev_label, curr_label in show_boundaries:
            center_time = frame_times[idx]
            frame_start = center_time - half_window_s
            frame_end = center_time + half_window_s
            overlap_ratio = calculate_overlap_ratio(frame_start, frame_end, intervals)
            
            change_str = f"{prev_label}→{curr_label}"
            print(f"  {idx:<8} {change_str:<10} {format_time(center_time):<12} "
                  f"[{format_time(frame_start)}~{format_time(frame_end)}] {overlap_ratio*100:>6.1f}%")
    
    # 7. 特征检查
    print(f"\n【7. 特征值检查】")
    print(f"  特征形状: {features.shape}")
    print(f"  特征范围: [{features.min():.4f}, {features.max():.4f}]")
    print(f"  特征均值: {features.mean():.4f}")
    print(f"  特征标准差: {features.std():.4f}")
    print(f"  NaN数量: {np.isnan(features).sum()}")
    print(f"  Inf数量: {np.isinf(features).sum()}")
    
    # 检查是否有问题
    issues = []
    if pos_count == 0:
        issues.append("没有正类样本")
    if np.isnan(features).any():
        issues.append("特征包含NaN")
    if np.isinf(features).any():
        issues.append("特征包含Inf")
    if pos_ratio < 1:
        issues.append(f"正类比例过低 ({pos_ratio:.2f}%)")
    
    print(f"\n【8. 检查结论】")
    if issues:
        print(f"  ⚠️ 发现 {len(issues)} 个潜在问题:")
        for issue in issues:
            print(f"    - {issue}")
    else:
        print(f"  ✅ 数据处理看起来正常!")
    
    return {
        "wav_path": wav_path,
        "feature_mode": feature_mode,
        "n_frames": len(frame_times),
        "n_features": features.shape[1],
        "pos_count": pos_count,
        "neg_count": neg_count,
        "pos_ratio": pos_ratio,
        "window_ms": window_ms,
        "n_intervals": len(intervals),
        "issues": issues
    }


def check_data_dir(data_dir: str, feature_mode: str = "frame", max_files: int = 5):
    """检查整个数据目录"""
    print(f"\n检查数据目录: {data_dir}")
    print(f"特征模式: {feature_mode}")
    print("=" * 70)
    
    file_pairs = find_matching_files(data_dir)
    print(f"找到 {len(file_pairs)} 对文件\n")
    
    if len(file_pairs) == 0:
        print("⚠️ 没有找到匹配的文件对!")
        return
    
    # 检查前几个文件
    all_results = []
    for i, (wav_path, tg_path) in enumerate(file_pairs[:max_files]):
        result = check_single_file(wav_path, tg_path, feature_mode, verbose=True, show_details=5)
        all_results.append(result)
        print("\n")
    
    # 汇总
    print("=" * 70)
    print("【汇总】")
    print("=" * 70)
    
    total_pos = sum(r["pos_count"] for r in all_results)
    total_neg = sum(r["neg_count"] for r in all_results)
    total_frames = sum(r["n_frames"] for r in all_results)
    
    print(f"检查文件数: {len(all_results)}")
    print(f"总帧数: {total_frames}")
    print(f"总正类: {total_pos} ({total_pos/total_frames*100:.2f}%)")
    print(f"总负类: {total_neg} ({total_neg/total_frames*100:.2f}%)")
    
    all_issues = []
    for r in all_results:
        if r["issues"]:
            all_issues.extend([(r["wav_path"], issue) for issue in r["issues"]])
    
    if all_issues:
        print(f"\n⚠️ 发现问题:")
        for path, issue in all_issues:
            print(f"  {Path(path).name}: {issue}")
    else:
        print(f"\n✅ 所有文件检查通过!")


def compare_modes(wav_path: str, tg_path: str):
    """对比 frame 和 image 模式的标签分配"""
    print("=" * 70)
    print(f"对比 frame vs image 模式: {Path(wav_path).name}")
    print("=" * 70)
    
    # Frame 模式
    features_frame, labels_frame, times_frame = process_single_file(
        wav_path, tg_path, feature_mode="frame", return_frame_times=True
    )
    
    # Image 模式
    features_image, labels_image, times_image = process_single_file(
        wav_path, tg_path, feature_mode="image", return_frame_times=True
    )
    
    frame_window_ms = WINDOW_SIZE_MS
    image_window_ms = (2 * IMAGE_PATCH_CONTEXT + 1) * HOP_SIZE_MS
    
    print(f"\n{'模式':<10} {'窗口':<10} {'帧数':<10} {'正类':<10} {'负类':<10} {'正类比例':<10} {'特征维度'}")
    print("-" * 80)
    
    frame_pos = np.sum(labels_frame == 1)
    frame_neg = np.sum(labels_frame == 0)
    image_pos = np.sum(labels_image == 1)
    image_neg = np.sum(labels_image == 0)
    
    print(f"{'frame':<10} {frame_window_ms:<10.0f} {len(labels_frame):<10} "
          f"{frame_pos:<10} {frame_neg:<10} {frame_pos/len(labels_frame)*100:<10.2f}% {features_frame.shape[1]}")
    print(f"{'image':<10} {image_window_ms:<10.0f} {len(labels_image):<10} "
          f"{image_pos:<10} {image_neg:<10} {image_pos/len(labels_image)*100:<10.2f}% {features_image.shape[1]}")
    
    print(f"\n关键区别:")
    print(f"  - frame 模式: 使用 {frame_window_ms}ms 窗口判断 {OVERLAP_THRESHOLD*100:.0f}% 重叠")
    print(f"  - image 模式: 使用 {image_window_ms}ms 窗口判断 {OVERLAP_THRESHOLD*100:.0f}% 重叠")
    print(f"  - image 窗口是 frame 窗口的 {image_window_ms/frame_window_ms:.1f} 倍")


def main():
    parser = argparse.ArgumentParser(description="数据检查脚本 - 验证数据处理流程")
    parser.add_argument("--wav", type=str, help="单个 wav 文件路径")
    parser.add_argument("--tg", type=str, help="单个 TextGrid 文件路径")
    parser.add_argument("--data_dir", type=str, help="数据目录路径")
    parser.add_argument("--mode", type=str, default="frame", choices=["frame", "image"],
                        help="特征模式 (默认: frame)")
    parser.add_argument("--compare", action="store_true", help="对比 frame 和 image 模式")
    parser.add_argument("--max_files", type=int, default=3, help="检查目录时最多检查几个文件")
    
    args = parser.parse_args()
    
    if args.wav and args.tg:
        if args.compare:
            compare_modes(args.wav, args.tg)
        else:
            check_single_file(args.wav, args.tg, args.mode)
    elif args.data_dir:
        if args.compare:
            # 对比模式：检查第一个文件
            file_pairs = find_matching_files(args.data_dir)
            if file_pairs:
                compare_modes(file_pairs[0][0], file_pairs[0][1])
        else:
            check_data_dir(args.data_dir, args.mode, args.max_files)
    else:
        # 默认检查 data 目录
        if Path("data").exists():
            if args.compare:
                file_pairs = find_matching_files("data")
                if file_pairs:
                    compare_modes(file_pairs[0][0], file_pairs[0][1])
            else:
                check_data_dir("data", args.mode, args.max_files)
        else:
            print("用法:")
            print("  检查单个文件: python check_data.py --wav <wav文件> --tg <textgrid文件>")
            print("  检查数据目录: python check_data.py --data_dir data")
            print("  对比两种模式: python check_data.py --data_dir data --compare")
            print("  指定特征模式: python check_data.py --data_dir data --mode image")


if __name__ == "__main__":
    main()
