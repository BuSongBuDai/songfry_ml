"""
批量扫描音频 - 筛选高气泡音概率的歌曲

用于主动学习：用已训练的模型扫描大量未标注音频，
找出最可能含有气泡音的歌曲，优先进行标注。

使用方法:
  1. 先训练模型:
     python main.py train --data_dir data --use_f0 --f0_dir pitch
  
  2. 扫描未标注音频:
     python batch_scan.py --input_dir /path/to/unlabeled --output scan_results.csv
  
  3. 查看结果，选择气泡音最多的歌曲进行标注
"""

import argparse
import os
import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm
import csv
from datetime import datetime

from config import (
    MODEL_SAVE_PATH, SCALER_SAVE_PATH,
    PROBABILITY_THRESHOLD, MIN_DURATION_MS, MERGE_GAP_MS
)
from inference import CreakVoiceDetector


def find_audio_files(input_dir: str, extensions: tuple = ('.wav', '.mp3', '.flac', '.m4a', '.ogg')) -> list:
    """
    递归查找目录下的所有音频文件
    
    Args:
        input_dir: 输入目录
        extensions: 支持的音频扩展名
    
    Returns:
        audio_files: 音频文件路径列表
    """
    audio_files = []
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(extensions):
                audio_files.append(os.path.join(root, file))
    return sorted(audio_files)


def scan_audio(detector: CreakVoiceDetector, audio_path: str, 
               prob_threshold: float = 0.5) -> dict:
    """
    扫描单个音频文件
    
    Args:
        detector: 检测器
        audio_path: 音频路径
        prob_threshold: 概率阈值
    
    Returns:
        result: 扫描结果字典
    """
    import librosa
    
    try:
        # 获取音频时长
        duration = librosa.get_duration(path=audio_path)
        
        # 获取帧级预测
        frame_times, raw_probs, smoothed_probs = detector.predict_frames(audio_path)
        
        # 统计指标
        positive_frames = np.sum(smoothed_probs >= prob_threshold)
        total_frames = len(smoothed_probs)
        positive_ratio = positive_frames / total_frames if total_frames > 0 else 0
        
        # 预测的气泡音时长（秒）
        hop_sec = 0.01  # 10ms
        predicted_creaky_duration = positive_frames * hop_sec
        
        # 检测气泡音段
        segments = detector.detect(audio_path, prob_threshold=prob_threshold)
        
        # 平均概率和最大概率
        avg_prob = np.mean(smoothed_probs)
        max_prob = np.max(smoothed_probs)
        
        # 高置信度帧数（>0.8）
        high_conf_frames = np.sum(smoothed_probs >= 0.8)
        
        return {
            'status': 'success',
            'duration': duration,
            'total_frames': total_frames,
            'positive_frames': positive_frames,
            'positive_ratio': positive_ratio,
            'predicted_creaky_duration': predicted_creaky_duration,
            'segment_count': len(segments),
            'avg_prob': avg_prob,
            'max_prob': max_prob,
            'high_conf_frames': high_conf_frames,
            'segments': segments
        }
    
    except Exception as e:
        return {
            'status': 'error',
            'error': str(e)
        }


def batch_scan(args):
    """
    批量扫描音频
    """
    print("=" * 60)
    print("气泡音检测 - 批量扫描模式")
    print("=" * 60)
    print(f"扫描目录: {args.input_dir}")
    print(f"模型路径: {args.model}")
    print(f"概率阈值: {args.threshold}")
    print(f"特征模式: {args.feature_mode}")
    
    # 查找音频文件
    audio_files = find_audio_files(args.input_dir)
    print(f"\n找到 {len(audio_files)} 个音频文件")
    
    if len(audio_files) == 0:
        print("错误: 未找到任何音频文件")
        return
    
    # 限制扫描数量
    if args.limit and args.limit > 0:
        audio_files = audio_files[:args.limit]
        print(f"限制扫描数量: {args.limit}")
    
    # 加载模型
    print(f"\n加载模型...")
    try:
        detector = CreakVoiceDetector(
            model_path=args.model,
            scaler_path=args.scaler,
            use_f0=args.use_f0,
            f0_dir=args.f0_dir,
            use_extra=not args.no_extra,
            feature_mode=args.feature_mode
        )
    except Exception as e:
        print(f"错误: 模型加载失败 - {e}")
        return
    
    # 扫描所有音频
    print(f"\n开始扫描...")
    results = []
    
    for audio_path in tqdm(audio_files, desc="扫描进度"):
        filename = os.path.basename(audio_path)
        result = scan_audio(detector, audio_path, args.threshold)
        result['filename'] = filename
        result['filepath'] = audio_path
        results.append(result)
    
    # 过滤成功的结果
    success_results = [r for r in results if r['status'] == 'success']
    failed_results = [r for r in results if r['status'] == 'error']
    
    print(f"\n扫描完成!")
    print(f"  成功: {len(success_results)}")
    print(f"  失败: {len(failed_results)}")
    
    # 如果有失败，显示前5个失败的详细错误
    if failed_results:
        print(f"\n前 {min(5, len(failed_results))} 个失败详情:")
        for r in failed_results[:5]:
            print(f"  - {r['filename']}: {r.get('error', 'Unknown error')}")
    
    # 如果没有成功结果，提前退出
    if len(success_results) == 0:
        print("\n没有成功扫描的音频，请检查:")
        print("  1. 音频文件格式是否支持（wav/mp3/flac/m4a/ogg）")
        print("  2. 模型是否与当前特征模式匹配")
        print("  3. 查看上面的失败详情了解具体原因")
        
        # 仍然保存失败列表
        if failed_results and args.output:
            failed_path = args.output.replace('.csv', '_failed.txt') if args.output else 'scan_failed.txt'
            with open(failed_path, 'w', encoding='utf-8') as f:
                for r in failed_results:
                    f.write(f"{r['filepath']}: {r.get('error', 'Unknown error')}\n")
            print(f"\n失败列表已保存到: {failed_path}")
        return
    
    # 按气泡音帧数排序（降序）
    success_results.sort(key=lambda x: x['positive_frames'], reverse=True)
    
    # 输出 Top-N
    top_n = min(args.top, len(success_results))
    print(f"\n" + "=" * 60)
    print(f"Top {top_n} 气泡音最多的音频")
    print("=" * 60)
    print(f"{'排名':<4} {'预测帧数':<10} {'时长(s)':<10} {'段数':<6} {'占比':<8} {'文件名'}")
    print("-" * 80)
    
    for i, r in enumerate(success_results[:top_n], 1):
        print(f"{i:<4} {r['positive_frames']:<10} "
              f"{r['predicted_creaky_duration']:<10.1f} "
              f"{r['segment_count']:<6} "
              f"{r['positive_ratio']*100:<7.2f}% "
              f"{r['filename']}")
    
    # 统计摘要
    print(f"\n" + "=" * 60)
    print("统计摘要")
    print("=" * 60)
    
    total_positive = sum(r['positive_frames'] for r in success_results)
    total_frames = sum(r['total_frames'] for r in success_results)
    total_creaky_duration = sum(r['predicted_creaky_duration'] for r in success_results)
    total_duration = sum(r['duration'] for r in success_results)
    
    print(f"总音频数: {len(success_results)}")
    print(f"总时长: {total_duration/60:.1f} 分钟")
    print(f"预测气泡音总时长: {total_creaky_duration:.1f} 秒 ({total_creaky_duration/60:.2f} 分钟)")
    if total_frames > 0:
        print(f"预测气泡音帧占比: {total_positive/total_frames*100:.3f}%")
    
    # 分布统计
    has_creaky = len([r for r in success_results if r['positive_frames'] > 0])
    high_creaky = len([r for r in success_results if r['positive_frames'] > 100])  # >1秒
    very_high_creaky = len([r for r in success_results if r['positive_frames'] > 500])  # >5秒
    
    num_success = len(success_results)
    print(f"\n预测含气泡音的音频: {has_creaky} ({has_creaky/num_success*100:.1f}%)")
    print(f"预测气泡音 >1秒: {high_creaky} ({high_creaky/num_success*100:.1f}%)")
    print(f"预测气泡音 >5秒: {very_high_creaky} ({very_high_creaky/num_success*100:.1f}%)")
    
    # 保存结果到 CSV
    if args.output:
        output_path = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"scan_results_{timestamp}.csv"
    
    print(f"\n保存结果到: {output_path}")
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # 表头
        writer.writerow([
            '排名', '文件名', '文件路径',
            '预测气泡音帧数', '总帧数', '气泡音占比(%)',
            '预测气泡音时长(秒)', '音频时长(秒)',
            '检测段数', '平均概率', '最大概率', '高置信度帧数(>0.8)'
        ])
        
        for i, r in enumerate(success_results, 1):
            writer.writerow([
                i,
                r['filename'],
                r['filepath'],
                r['positive_frames'],
                r['total_frames'],
                f"{r['positive_ratio']*100:.3f}",
                f"{r['predicted_creaky_duration']:.2f}",
                f"{r['duration']:.2f}",
                r['segment_count'],
                f"{r['avg_prob']:.4f}",
                f"{r['max_prob']:.4f}",
                r['high_conf_frames']
            ])
    
    # 保存失败列表
    if failed_results:
        failed_path = output_path.replace('.csv', '_failed.txt')
        with open(failed_path, 'w', encoding='utf-8') as f:
            for r in failed_results:
                f.write(f"{r['filepath']}: {r.get('error', 'Unknown error')}\n")
        print(f"失败列表保存到: {failed_path}")
    
    print("\n完成!")
    print(f"\n建议: 从结果中选择排名靠前的音频进行标注，可以更高效地扩充气泡音数据集。")


def main():
    parser = argparse.ArgumentParser(
        description="批量扫描音频，筛选高气泡音概率的歌曲",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基本用法（使用默认模型）
  python batch_scan.py --input_dir /path/to/unlabeled

  # 指定模型和输出
  python batch_scan.py --input_dir /path/to/audio --model models/creaky_detector.pkl --output results.csv

  # 使用 F0 特征
  python batch_scan.py --input_dir /path/to/audio --use_f0 --f0_dir /path/to/f0

  # 限制扫描数量（测试用）
  python batch_scan.py --input_dir /path/to/audio --limit 100

  # 使用图像特征模式
  python batch_scan.py --input_dir /path/to/audio --feature_mode image
"""
    )
    
    parser.add_argument('--input_dir', '-i', required=True,
                        help='待扫描的音频目录')
    parser.add_argument('--output', '-o', default=None,
                        help='输出 CSV 文件路径（默认: scan_results_时间戳.csv）')
    parser.add_argument('--model', '-m', default=MODEL_SAVE_PATH,
                        help=f'模型文件路径（默认: {MODEL_SAVE_PATH}）')
    parser.add_argument('--scaler', '-s', default=SCALER_SAVE_PATH,
                        help=f'标准化器路径（默认: {SCALER_SAVE_PATH}）')
    parser.add_argument('--threshold', '-t', type=float, default=0.5,
                        help='概率阈值（默认: 0.5）')
    parser.add_argument('--top', type=int, default=50,
                        help='显示 Top-N 结果（默认: 50）')
    parser.add_argument('--limit', type=int, default=0,
                        help='限制扫描数量，0 表示不限制（默认: 0）')
    
    # 特征相关参数
    parser.add_argument('--feature_mode', type=str, default='frame',
                        choices=['frame', 'image'],
                        help='特征模式（默认: frame）')
    parser.add_argument('--use_f0', action='store_true',
                        help='使用外部 F0 特征（仅 frame 模式）')
    parser.add_argument('--f0_dir', type=str, default=None,
                        help='外部 F0 文件目录')
    parser.add_argument('--no_extra', action='store_true',
                        help='不使用额外特征（仅 frame 模式）')
    
    args = parser.parse_args()
    
    # 检查输入目录
    if not os.path.isdir(args.input_dir):
        print(f"错误: 输入目录不存在: {args.input_dir}")
        sys.exit(1)
    
    # 检查模型文件
    if not os.path.exists(args.model):
        print(f"错误: 模型文件不存在: {args.model}")
        print("\n请先训练模型:")
        print("  python main.py train --data_dir data --use_f0 --f0_dir pitch")
        sys.exit(1)
    
    batch_scan(args)


if __name__ == "__main__":
    main()
