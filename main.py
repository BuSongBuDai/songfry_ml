# -*- coding: utf-8 -*-
"""
气泡音检测 - 主程序入口
用于训练模型和推理检测

推理模式:
  - infer: 输出 TextGrid 文件（不需要标注）
  - eval: 对比标注文件，输出评估指标（需要 TextGrid 标注）
"""

import argparse
import os
from pathlib import Path

from config import MODEL_SAVE_PATH, SCALER_SAVE_PATH
from data_processor import load_dataset, balance_dataset
from model_trainer import train_model, save_model, load_model, get_all_model_types
from inference import (
    CreakVoiceDetector, format_segments,
    save_textgrid, load_ground_truth_from_textgrid,
    evaluate_detection, format_evaluation_report
)


def train(args):
    """
    训练模式
    """
    print("=" * 50)
    print("气泡音检测 - 训练模式")
    print("=" * 50)
    
    data_dir = args.data_dir
    model_type = args.model
    output_dir = args.output_dir
    
    # 设置输出路径
    if output_dir:
        model_path = os.path.join(output_dir, "creaky_detector.pkl")
        scaler_path = os.path.join(output_dir, "scaler.pkl")
    else:
        model_path = MODEL_SAVE_PATH
        scaler_path = SCALER_SAVE_PATH
    
    # 加载数据集
    print(f"\n从 {data_dir} 加载数据集...")
    print(f"特征模式: {args.feature_mode}")
    X, y = load_dataset(data_dir, verbose=True, use_f0=args.use_f0, f0_dir=args.f0_dir, use_extra=args.use_extra, feature_mode=args.feature_mode)
    
    # 平衡数据集（SMOTE过采样 + 可选数据增强）
    print("\n平衡数据集...")
    use_smote = args.use_smote and not getattr(args, 'no_smote', False)
    X_balanced, y_balanced = balance_dataset(
        X, y, 
        ratio=args.neg_ratio,
        use_augmentation=args.augment,
        augment_factor=args.augment_factor,
        use_smote=use_smote,
        smote_ratio=args.smote_ratio,
        feature_mode=args.feature_mode
    )

    print("\n开始训练模型...")
    # 方案A：train 模式不做帧级随机切分评估（避免同一首歌同时出现在 train/test 导致虚高）
    # 需要泛化指标请使用：
    #   - python main.py cv ...
    #   - python main.py batch_eval ...
    from model_trainer import create_model
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_balanced)
    model = create_model(model_type)
    model.fit(X_scaled, y_balanced)
    
    # 保存模型
    print("\n保存模型...")
    save_model(model, scaler, model_path, scaler_path)

    print("\n训练完成!（未在 train 模式下输出评估指标）")
    print("说明：train 模式使用全量数据训练并保存模型，避免帧级随机切分造成指标虚高。")
    print("如需评估泛化能力，请使用：")
    print(f"  - 交叉验证：python main.py cv --data_dir {data_dir}")
    print(f"  - 批量评估：python main.py batch_eval --input_dir {data_dir}")
    print(f"模型已保存到: {model_path}")
    print(f"标准化器已保存到: {scaler_path}")


def compare_all_models(args):
    """
    批量对比所有分类器 - 一次性跑完所有模型的交叉验证
    """
    from sklearn.model_selection import GroupKFold
    from data_processor import find_matching_files, process_single_file, balance_dataset
    from model_trainer import create_model, get_all_model_types
    from config import PROBABILITY_THRESHOLD, MIN_DURATION_MS, MERGE_GAP_MS
    from scipy.ndimage import median_filter
    import numpy as np
    import time

    print("=" * 70)
    print("气泡音检测 - 多模型对比交叉验证")
    print("=" * 70)

    data_dir = args.data_dir
    n_folds = args.folds
    all_model_types = get_all_model_types()  # ["random_forest", "extra_trees", "logistic", "svm", "svm_rbf"]

    # 阈值处理：支持 --sweep_threshold
    # 优先级: --sweep_threshold > --threshold_sweep > --threshold > 默认值
    if getattr(args, 'sweep_threshold', False):
        # 自动扫描模式：使用预设阈值范围
        threshold_candidates = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
        prob_threshold = None
    elif getattr(args, 'threshold_sweep', None) is not None and len(args.threshold_sweep) > 0:
        threshold_candidates = args.threshold_sweep
        prob_threshold = None
    else:
        threshold_candidates = None
        prob_threshold = args.threshold if args.threshold is not None else PROBABILITY_THRESHOLD
    min_duration_ms = args.min_duration if args.min_duration is not None else MIN_DURATION_MS
    merge_gap_ms = args.merge_gap if args.merge_gap is not None else MERGE_GAP_MS

    print(f"\n对比配置:")
    print(f"  - 对比模型: {all_model_types}")
    print(f"  - 交叉验证折数: {n_folds}")
    print(f"  - 特征模式: {args.feature_mode}")
    if threshold_candidates is not None:
        print(f"  - 概率阈值候选: {threshold_candidates}")
    else:
        print(f"  - 概率阈值: {prob_threshold}")
    print(f"  - 最短时长: {min_duration_ms}ms")
    print(f"  - 合并间隔: {merge_gap_ms}ms")

    # ========== 数据加载（只需加载一次）==========
    file_pairs = find_matching_files(data_dir)
    if len(file_pairs) == 0:
        print(f"错误: 在 {data_dir} 中未找到匹配的文件对")
        return

    print(f"\n找到 {len(file_pairs)} 对文件")

    if len(file_pairs) < n_folds:
        print(f"警告: 文件数({len(file_pairs)})少于折数({n_folds})，调整为 {len(file_pairs)} 折")
        n_folds = len(file_pairs)

    all_features = []
    all_labels = []
    all_groups = []
    song_names = []
    song_frame_times = {}
    song_frame_labels = {}

    print("\n加载数据集...")
    for i, (wav_path, tg_path) in enumerate(file_pairs):
        song_name = Path(wav_path).stem
        song_names.append(song_name)
        print(f"  [{i+1}/{len(file_pairs)}] {song_name}", end="")

        try:
            features, labels, frame_times = process_single_file(
                wav_path, tg_path,
                return_frame_times=True,
                use_f0=args.use_f0,
                f0_dir=args.f0_dir,
                use_extra=args.use_extra,
                feature_mode=args.feature_mode
            )

            groups = np.full(len(labels), i)
            all_features.append(features)
            all_labels.append(labels)
            all_groups.append(groups)

            if frame_times is None or len(frame_times) != len(labels):
                from config import HOP_SIZE_MS
                frame_times = np.arange(len(labels)) * (HOP_SIZE_MS / 1000.0)

            song_frame_times[i] = frame_times
            song_frame_labels[i] = labels

            pos_count = np.sum(labels == 1)
            print(f" - {len(labels)} 帧, {pos_count} 正类")

        except Exception as e:
            print(f" - 失败: {e}")
            continue

    if len(all_features) == 0:
        print("错误: 没有成功处理任何文件")
        return

    # ========== 保存原始数据用于评估（不做下采样）==========
    # 评估时需要完整的帧序列，保持 frame_times 和 features 的对应关系
    original_features = {i: all_features[i] for i in range(len(all_features))}
    original_labels = {i: all_labels[i] for i in range(len(all_labels))}
    # song_frame_times 和 song_frame_labels 已经保存了原始数据

    total_samples = sum(len(f) for f in all_features)
    total_pos = sum(np.sum(lab == 1) for lab in all_labels)
    feature_dim = all_features[0].shape[1] if len(all_features) > 0 else 0
    
    print(f"\n数据集总计: {total_samples:,} 样本, 正类 {total_pos:,} ({100 * total_pos / total_samples:.2f}%)")
    
    # 构建用于 GroupKFold 的 groups 数组（只需要知道每个样本属于哪首歌）
    groups = np.concatenate([np.full(len(lab), i) for i, lab in enumerate(all_labels)])

    # ========== 构建 GT 段（与阈值无关，只需构建一次）==========
    from config import HOP_SIZE_MS
    # 根据 feature_mode 动态计算 half_window
    if args.feature_mode == 'image':
        from feature_extractor import IMAGE_PATCH_CONTEXT
        half_window = (2 * IMAGE_PATCH_CONTEXT + 1) * HOP_SIZE_MS / 2000.0  # 155ms for IMAGE_PATCH_CONTEXT=15
    else:
        half_window = HOP_SIZE_MS / 2000.0  # 5ms for frame mode
    per_song_gt_segments = {}
    for song_idx in range(len(file_pairs)):
        if song_idx not in song_frame_labels:
            continue
        y_song = song_frame_labels[song_idx]
        frame_times = song_frame_times[song_idx]
        gt_segments = []
        in_seg = False
        seg_start = 0.0
        for i_frame, label in enumerate(y_song):
            t = float(frame_times[i_frame])
            if label == 1 and not in_seg:
                in_seg = True
                seg_start = t - half_window
            elif label == 0 and in_seg:
                in_seg = False
                seg_end = float(frame_times[i_frame - 1]) + half_window
                gt_segments.append((seg_start, seg_end))
        if in_seg:
            seg_end = float(frame_times[-1]) + half_window
            gt_segments.append((seg_start, seg_end))
        per_song_gt_segments[song_idx] = gt_segments

    # ========== 按歌曲分组的 K-Fold ==========
    # 使用歌曲索引进行分组划分
    song_indices = np.arange(len(file_pairs))
    group_kfold = GroupKFold(n_splits=n_folds)
    # 每首歌作为一个样本进行划分
    fold_splits = list(group_kfold.split(song_indices, song_indices, song_indices))

    # 存储所有模型的结果
    model_results = {m: [] for m in all_model_types}

    print(f"\n开始 {n_folds} 折交叉验证，对比 {len(all_model_types)} 个模型...")
    print("=" * 70)

    total_start_time = time.time()

    for fold_idx, (train_song_idx, test_song_idx) in enumerate(fold_splits):
        test_song_names_fold = [song_names[i] for i in test_song_idx if i < len(song_names)]

        print(f"\n【Fold {fold_idx + 1}/{n_folds}】测试歌曲: {', '.join(test_song_names_fold[:3])}{'...' if len(test_song_names_fold) > 3 else ''}")

        # 收集训练集数据（来自训练歌曲）
        train_features_list = [original_features[i] for i in train_song_idx if i in original_features]
        train_labels_list = [original_labels[i] for i in train_song_idx if i in original_labels]
        
        if len(train_features_list) == 0:
            print("  警告: 没有训练数据，跳过此折")
            continue
            
        X_train = np.vstack(train_features_list)
        y_train = np.concatenate(train_labels_list)

        print(f"\n原始训练数据分布:")
        print(f"  - 正类: {np.sum(y_train == 1)}")
        print(f"  - 负类: {np.sum(y_train == 0)}")
        print(f"  - 原始比例: 1:{np.sum(y_train == 0) / max(1, np.sum(y_train == 1)):.1f}")

        # 平衡训练集（只对训练集做下采样和增强）
        use_smote = getattr(args, 'use_smote', True) and not getattr(args, 'no_smote', False)
        X_train_bal, y_train_bal = balance_dataset(
            X_train, y_train,
            ratio=args.neg_ratio,
            use_augmentation=args.augment,
            augment_factor=args.augment_factor,
            use_smote=use_smote,
            smote_ratio=getattr(args, 'smote_ratio', 0.3),
            random_state=42 + fold_idx,
            feature_mode=args.feature_mode
        )

        print(f"\n数据平衡后:")
        print(f"  - 正类: {np.sum(y_train_bal == 1)}")
        print(f"  - 负类: {np.sum(y_train_bal == 0)}")
        print(f"  - 最终比例: 1:{np.sum(y_train_bal == 0) / max(1, np.sum(y_train_bal == 1)):.1f}")

        # 标准化（各模型共享同一个 scaler）
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_bal)

        # 图像模式下使用PCA降维（已禁用：测试表明PCA会降低效果）
        pca = None
        # if feature_mode == 'image':
        #     from sklearn.decomposition import PCA
        #     n_components = min(200, X_train_scaled.shape[1], X_train_scaled.shape[0])
        #     pca = PCA(n_components=n_components, random_state=42)
        #     X_train_scaled = pca.fit_transform(X_train_scaled)
        #     explained_var = pca.explained_variance_ratio_.sum()
        #     print(f"  PCA降维: {X_train_bal.shape[1]} -> {n_components} 维 (保留 {explained_var:.1%} 方差)")

        # 准备测试歌曲的完整数据（用于评估，不做任何下采样）
        test_song_data = []
        for song_idx in test_song_idx:
            if song_idx not in original_features:
                continue
            X_song = original_features[song_idx]
            y_song = original_labels[song_idx]
            frame_times = song_frame_times.get(song_idx)
            if frame_times is None or len(frame_times) != len(y_song):
                frame_times = np.arange(len(y_song)) * (HOP_SIZE_MS / 1000.0)
            # 对测试数据应用相同的标准化
            X_song_scaled = scaler.transform(X_song)
            # 图像模式下应用PCA
            if pca is not None:
                X_song_scaled = pca.transform(X_song_scaled)
            test_song_data.append((song_idx, X_song_scaled, y_song, frame_times))

        # 对每个模型进行训练和评估
        for model_type in all_model_types:
            model_start = time.time()

            try:
                # SVM 在大数据集上有问题，限制训练样本数
                X_model_train = X_train_scaled
                y_model_train = y_train_bal
                
                max_samples_map = {
                    'svm': 50000,       # LinearSVM
                    'svm_rbf': 30000,   # RBF核SVM更慢
                }
                
                if model_type in max_samples_map:
                    max_samples = max_samples_map[model_type]
                    if len(y_train_bal) > max_samples:
                        # 保留全部正类样本，只对负类进行采样
                        pos_mask = (y_train_bal == 1)
                        neg_mask = (y_train_bal == 0)
                        X_pos = X_train_scaled[pos_mask]
                        y_pos = y_train_bal[pos_mask]
                        X_neg = X_train_scaled[neg_mask]
                        y_neg = y_train_bal[neg_mask]
                        
                        n_pos = len(y_pos)
                        n_neg_target = max_samples - n_pos  # 负类采样数量
                        
                        if n_neg_target > 0 and len(y_neg) > n_neg_target:
                            # 随机采样负类
                            neg_indices = np.random.choice(len(y_neg), n_neg_target, replace=False)
                            X_neg_sampled = X_neg[neg_indices]
                            y_neg_sampled = y_neg[neg_indices]
                        else:
                            X_neg_sampled = X_neg
                            y_neg_sampled = y_neg
                        
                        # 合并正负类
                        X_model_train = np.vstack([X_pos, X_neg_sampled])
                        y_model_train = np.hstack([y_pos, y_neg_sampled])
                        
                        # 打乱顺序
                        shuffle_idx = np.random.permutation(len(y_model_train))
                        X_model_train = X_model_train[shuffle_idx]
                        y_model_train = y_model_train[shuffle_idx]
                        
                        print(f"  {model_type}: 训练样本过多({len(y_train_bal):,})，采样后{len(y_model_train):,}条 (正类{n_pos}全部保留, 负类采样{len(y_neg_sampled)})")
                
                # 训练模型
                model = create_model(model_type)
                with np.errstate(all='ignore'):
                    import warnings
                    warnings.filterwarnings('ignore')
                    model.fit(X_model_train, y_model_train)

                # 后处理器
                from inference import CreakVoiceDetector
                post = CreakVoiceDetector(model_path=None, scaler_path=None, use_extra=args.use_extra, feature_mode=args.feature_mode)
                post.set_model(model, scaler)

                # 评估本折（支持阈值扫描）
                def eval_model_one_threshold(th):
                    """使用指定阈值评估模型"""
                    f_frame_tp, f_frame_fp, f_frame_fn = 0, 0, 0
                    f_seg_tp, f_seg_fp, f_seg_fn = 0, 0, 0
                    f_gt_count, f_pred_count = 0, 0

                    for (song_idx, X_song_scaled, y_song, frame_times) in test_song_data:
                        raw_probs = model.predict_proba(X_song_scaled)[:, 1]
                        smoothed_probs = median_filter(raw_probs, size=post.median_filter_size)
                        binary_pred = (smoothed_probs >= th).astype(int)

                        pred_segments = post._extract_segments(frame_times, binary_pred, smoothed_probs)
                        pred_segments = [(s, e, p) for (s, e, p) in pred_segments if (e - s) >= (min_duration_ms / 1000.0)]
                        pred_segments = post._merge_segments(pred_segments, merge_gap_ms / 1000.0)

                        gt_segments = per_song_gt_segments.get(song_idx, [])
                        audio_duration = float(frame_times[-1] + half_window) if len(frame_times) > 0 else 0.0

                        metrics = evaluate_detection(pred_segments, gt_segments, audio_duration)

                        f_frame_tp += metrics['frame_tp']
                        f_frame_fp += metrics['frame_fp']
                        f_frame_fn += metrics['frame_fn']
                        f_seg_tp += metrics['segment_tp']
                        f_seg_fp += metrics['segment_fp']
                        f_seg_fn += metrics['segment_fn']
                        f_gt_count += metrics['gt_count']
                        f_pred_count += metrics['pred_count']

                    # 计算指标
                    f_recall = f_frame_tp / (f_frame_tp + f_frame_fn) if (f_frame_tp + f_frame_fn) > 0 else 0
                    f_precision = f_frame_tp / (f_frame_tp + f_frame_fp) if (f_frame_tp + f_frame_fp) > 0 else 0
                    f_f1 = 2 * f_recall * f_precision / (f_recall + f_precision) if (f_recall + f_precision) > 0 else 0

                    s_recall = f_seg_tp / (f_seg_tp + f_seg_fn) if (f_seg_tp + f_seg_fn) > 0 else 0
                    s_precision = f_seg_tp / (f_seg_tp + f_seg_fp) if (f_seg_tp + f_seg_fp) > 0 else 0
                    s_f1 = 2 * s_recall * s_precision / (s_recall + s_precision) if (s_recall + s_precision) > 0 else 0

                    return {
                        'th': th,
                        'frame_recall': f_recall, 'frame_precision': f_precision, 'frame_f1': f_f1,
                        'seg_recall': s_recall, 'seg_precision': s_precision, 'seg_f1': s_f1,
                        'gt_count': f_gt_count, 'pred_count': f_pred_count
                    }

                # 根据是否有阈值候选进行评估
                if threshold_candidates is None:
                    # 固定阈值
                    best_result = eval_model_one_threshold(prob_threshold)
                else:
                    # 阈值扫描：选择段级F1最高的阈值
                    best_result = None
                    for th in threshold_candidates:
                        r = eval_model_one_threshold(float(th))
                        if best_result is None or r['seg_f1'] > best_result['seg_f1']:
                            best_result = r

                frame_recall = best_result['frame_recall']
                frame_precision = best_result['frame_precision']
                frame_f1 = best_result['frame_f1']
                seg_recall = best_result['seg_recall']
                seg_precision = best_result['seg_precision']
                seg_f1 = best_result['seg_f1']
                fold_gt_count = best_result['gt_count']
                fold_pred_count = best_result['pred_count']
                best_th = best_result['th']

                model_time = time.time() - model_start

                model_results[model_type].append({
                    'fold': fold_idx + 1,
                    'frame_recall': frame_recall,
                    'frame_precision': frame_precision,
                    'frame_f1': frame_f1,
                    'seg_recall': seg_recall,
                    'seg_precision': seg_precision,
                    'seg_f1': seg_f1,
                    'gt_count': fold_gt_count,
                    'pred_count': fold_pred_count,
                    'time': model_time,
                    'best_threshold': best_th
                })

                if threshold_candidates is not None:
                    print(f"  {model_type:<14} 段F1: {seg_f1:.4f}, 帧F1: {frame_f1:.4f}, 最优阈值: {best_th:.2f} ({model_time:.1f}s)")
                else:
                    print(f"  {model_type:<14} 段F1: {seg_f1:.4f}, 帧F1: {frame_f1:.4f} ({model_time:.1f}s)")

            except Exception as e:
                print(f"  {model_type:<14} 失败: {e}")
                # 异常时使用默认阈值或第一个候选阈值
                default_th = threshold_candidates[0] if threshold_candidates else (prob_threshold if prob_threshold else 0.5)
                model_results[model_type].append({
                    'fold': fold_idx + 1,
                    'frame_recall': 0, 'frame_precision': 0, 'frame_f1': 0,
                    'seg_recall': 0, 'seg_precision': 0, 'seg_f1': 0,
                    'gt_count': 0, 'pred_count': 0, 'time': 0,
                    'best_threshold': default_th
                })

    total_time = time.time() - total_start_time

    # ========== 汇总输出 ==========
    print("\n" + "=" * 70)
    print("多模型对比结果汇总")
    print("=" * 70)

    # 计算每个模型的平均指标
    summary = []
    for model_type in all_model_types:
        results = model_results[model_type]
        if not results:
            continue

        avg_frame_recall = np.mean([r['frame_recall'] for r in results])
        avg_frame_prec = np.mean([r['frame_precision'] for r in results])
        avg_frame_f1 = np.mean([r['frame_f1'] for r in results])
        std_frame_f1 = np.std([r['frame_f1'] for r in results])

        avg_seg_recall = np.mean([r['seg_recall'] for r in results])
        avg_seg_prec = np.mean([r['seg_precision'] for r in results])
        avg_seg_f1 = np.mean([r['seg_f1'] for r in results])
        std_seg_f1 = np.std([r['seg_f1'] for r in results])

        total_model_time = sum([r['time'] for r in results])

        summary.append({
            'model': model_type,
            'frame_recall': avg_frame_recall,
            'frame_precision': avg_frame_prec,
            'frame_f1': avg_frame_f1,
            'frame_f1_std': std_frame_f1,
            'seg_recall': avg_seg_recall,
            'seg_precision': avg_seg_prec,
            'seg_f1': avg_seg_f1,
            'seg_f1_std': std_seg_f1,
            'time': total_model_time
        })

    # 按段级 F1 排序
    summary.sort(key=lambda x: x['seg_f1'], reverse=True)

    print(f"\n【帧级指标】(平均±标准差)")
    print(f"{'排名':<4} {'模型':<16} {'Recall':<10} {'Precision':<10} {'F1':<16} {'耗时':<8}")
    print("-" * 70)
    for i, s in enumerate(summary, 1):
        print(f"{i:<4} {s['model']:<16} {s['frame_recall']:<10.4f} {s['frame_precision']:<10.4f} "
              f"{s['frame_f1']:.4f}±{s['frame_f1_std']:.4f}  {s['time']:.1f}s")

    print(f"\n【段级指标】(平均±标准差) ★推荐参考")
    print(f"{'排名':<4} {'模型':<16} {'Recall':<10} {'Precision':<10} {'F1':<16} {'耗时':<8}")
    print("-" * 70)
    for i, s in enumerate(summary, 1):
        star = "★" if i == 1 else " "
        print(f"{i:<4} {s['model']:<16} {s['seg_recall']:<10.4f} {s['seg_precision']:<10.4f} "
              f"{s['seg_f1']:.4f}±{s['seg_f1_std']:.4f}  {star}")

    # 推荐
    best = summary[0] if summary else None
    if best:
        print(f"\n【推荐】")
        print(f"  最优模型: {best['model']}")
        print(f"  段级 F1:  {best['seg_f1']:.4f} ± {best['seg_f1_std']:.4f}")
        print(f"  帧级 F1:  {best['frame_f1']:.4f} ± {best['frame_f1_std']:.4f}")
        
        # 如果是阈值扫描模式，输出阈值建议
        if threshold_candidates is not None:
            best_model_results = model_results[best['model']]
            best_thresholds = [r.get('best_threshold', 0.5) for r in best_model_results]
            from collections import Counter
            threshold_counts = Counter(best_thresholds)
            most_common_th = threshold_counts.most_common(1)[0][0]
            avg_th = np.mean(best_thresholds)
            
            print(f"\n  【阈值建议】")
            print(f"    各折最优阈值: {[f'{th:.2f}' for th in best_thresholds]}")
            print(f"    众数阈值:     {most_common_th:.2f} (出现 {threshold_counts[most_common_th]} 次)")
            print(f"    平均阈值:     {avg_th:.2f}")
            print(f"    建议阈值:     {most_common_th:.2f}")
        
        print(f"\n  训练命令:")
        extra_args = ""
        if args.feature_mode == "image":
            extra_args = " --feature_mode image"
        if args.use_f0:
            extra_args += f" --use_f0 --f0_dir {args.f0_dir}"
        if threshold_candidates is not None:
            extra_args += f" --threshold {most_common_th:.2f}"
        print(f"    python main.py train --data_dir {data_dir} --model {best['model']}{extra_args}")

    print(f"\n总耗时: {total_time:.1f}s")


def cross_validate(args):
    """
    交叉验证模式 - 按歌曲分组的 K-Fold 交叉验证
    使用与 batch_eval 一致的段级评估方式
    """
    from sklearn.model_selection import GroupKFold
    from data_processor import find_matching_files, process_single_file, balance_dataset
    from config import PROBABILITY_THRESHOLD, MIN_DURATION_MS, MERGE_GAP_MS, WINDOW_SIZE_MS
    import numpy as np

    # 如果启用了 --compare_models，则一次性跑所有分类器
    if getattr(args, 'compare_models', False):
        compare_all_models(args)
        return

    print("=" * 50)
    print("气泡音检测 - 交叉验证模式")
    print("=" * 50)

    data_dir = args.data_dir
    n_folds = args.folds
    model_type = args.model

    # 后处理参数（与 inference.CreakVoiceDetector.detect 保持一致）
    # 优先级: --sweep_threshold > --threshold_sweep > --threshold > 默认值
    if getattr(args, 'sweep_threshold', False):
        # 自动扫描模式：使用预设阈值范围
        threshold_candidates = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
        prob_threshold = None
    elif args.threshold_sweep is not None and len(args.threshold_sweep) > 0:
        threshold_candidates = args.threshold_sweep
        prob_threshold = None
    else:
        threshold_candidates = None
        prob_threshold = args.threshold if args.threshold is not None else PROBABILITY_THRESHOLD
    min_duration_ms = args.min_duration if args.min_duration is not None else MIN_DURATION_MS
    merge_gap_ms = args.merge_gap if args.merge_gap is not None else MERGE_GAP_MS

    print(f"评估参数:")
    if threshold_candidates is not None:
        print(f"  - 概率阈值候选: {threshold_candidates}")
    else:
        print(f"  - 概率阈值: {prob_threshold}")
    print(f"  - 最短时长: {min_duration_ms}ms")
    print(f"  - 合并间隔: {merge_gap_ms}ms")

    if args.use_f0:
        print(f"  - 使用外部F0特征: 是")
        print(f"  - F0目录: {args.f0_dir}")
    else:
        print(f"  - 使用外部F0特征: 否")

    # 查找所有文件对
    file_pairs = find_matching_files(data_dir)
    if len(file_pairs) == 0:
        print(f"错误: 在 {data_dir} 中未找到匹配的文件对")
        return

    print(f"\n找到 {len(file_pairs)} 对文件")

    if len(file_pairs) < n_folds:
        print(f"警告: 文件数({len(file_pairs)})少于折数({n_folds})，调整为 {len(file_pairs)} 折")
        n_folds = len(file_pairs)

    # 加载每首歌的数据，记录分组信息
    all_features = []
    all_labels = []
    all_groups = []  # 歌曲分组ID
    song_names = []

    # 用于逐曲评估时恢复时间轴
    song_frame_times: dict[int, np.ndarray] = {}
    song_frame_labels: dict[int, np.ndarray] = {}

    print("\n加载数据集...")
    for i, (wav_path, tg_path) in enumerate(file_pairs):
        song_name = Path(wav_path).stem
        song_names.append(song_name)
        print(f"  [{i+1}/{len(file_pairs)}] {song_name}")

        try:
            features, labels, frame_times = process_single_file(
                wav_path, tg_path,
                return_frame_times=True,
                use_f0=args.use_f0,
                f0_dir=args.f0_dir,
                use_extra=args.use_extra,
                feature_mode=args.feature_mode
            )

            # 为这首歌的所有帧分配相同的组ID
            groups = np.full(len(labels), i)

            all_features.append(features)
            all_labels.append(labels)
            all_groups.append(groups)

            if frame_times is None or len(frame_times) != len(labels):
                from config import HOP_SIZE_MS
                frame_times = np.arange(len(labels)) * (HOP_SIZE_MS / 1000.0)

            song_frame_times[i] = frame_times
            song_frame_labels[i] = labels

            pos_count = np.sum(labels == 1)
            print(f"      帧数: {len(labels)}, 正类: {pos_count}")

        except Exception as e:
            print(f"      处理失败: {e}")
            continue

    if len(all_features) == 0:
        print("错误: 没有成功处理任何文件")
        return

    X = np.vstack(all_features)
    y = np.concatenate(all_labels)
    groups = np.concatenate(all_groups)

    print(f"\n数据集总计:")
    print(f"  - 样本数: {len(y)}")
    print(f"  - 正类: {np.sum(y == 1)} ({100 * np.mean(y):.2f}%)")
    print(f"  - 歌曲数: {len(set(groups))}")

    # ========== 分层分组分折：确保每折都有气泡音样本 ==========
    # 统计每首歌是否有气泡音
    n_songs = len(song_names)
    song_has_positive = np.zeros(n_songs, dtype=int)
    for song_idx in range(n_songs):
        if song_idx < len(all_labels):
            song_has_positive[song_idx] = 1 if np.sum(all_labels[song_idx] == 1) > 0 else 0
    
    positive_songs = np.where(song_has_positive == 1)[0]
    negative_songs = np.where(song_has_positive == 0)[0]
    
    print(f"\n歌曲分布:")
    print(f"  - 有气泡音的歌曲: {len(positive_songs)}")
    print(f"  - 无气泡音的歌曲: {len(negative_songs)}")
    
    # 手动分层分折：确保每折的测试集都包含有/无气泡音的歌曲
    np.random.seed(42)
    np.random.shuffle(positive_songs)
    np.random.shuffle(negative_songs)
    
    # 将有气泡音和无气泡音的歌曲分别分成n_folds份
    pos_folds = np.array_split(positive_songs, n_folds)
    neg_folds = np.array_split(negative_songs, n_folds)
    
    # 构建每折的测试集索引（歌曲级别）
    fold_test_songs = []
    for i in range(n_folds):
        test_songs_i = np.concatenate([pos_folds[i], neg_folds[i]])
        fold_test_songs.append(test_songs_i)
        print(f"  Fold {i+1} 测试集: {len(pos_folds[i])} 有气泡音 + {len(neg_folds[i])} 无气泡音 = {len(test_songs_i)} 首")

    fold_results = []

    print(f"\n开始 {n_folds} 折交叉验证（分层分组）...")
    print("=" * 60)

    for fold_idx in range(n_folds):
        # 获取本折测试集和训练集的歌曲索引
        test_song_indices = fold_test_songs[fold_idx]
        train_song_indices = np.array([i for i in range(n_songs) if i not in test_song_indices])
        
        # 从歌曲索引转换为样本索引
        test_idx = np.where(np.isin(groups, test_song_indices))[0]
        train_idx = np.where(np.isin(groups, train_song_indices))[0]
        
        # 获取本折测试集包含的歌曲名
        test_song_names_fold = [song_names[i] for i in test_song_indices if i < len(song_names)]
        train_pos_songs = sum(1 for i in train_song_indices if song_has_positive[i] == 1)

        print(f"\n【Fold {fold_idx + 1}/{n_folds}】")
        print(f"  测试歌曲: {', '.join(test_song_names_fold[:5])}{'...' if len(test_song_names_fold) > 5 else ''}")
        print(f"  训练集歌曲: {len(train_song_indices)} 首 (其中 {train_pos_songs} 首有气泡音)")

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        print(f"  训练集: {len(y_train)} 样本 (正类: {np.sum(y_train == 1)})")
        print(f"  测试集: {len(y_test)} 样本 (正类: {np.sum(y_test == 1)})")

        # 平衡训练集（SMOTE过采样 + 可选数据增强）
        use_smote = getattr(args, 'use_smote', True) and not getattr(args, 'no_smote', False)
        X_train_bal, y_train_bal = balance_dataset(
            X_train, y_train,
            ratio=args.neg_ratio,
            use_augmentation=args.augment,
            augment_factor=args.augment_factor,
            use_smote=use_smote,
            smote_ratio=getattr(args, 'smote_ratio', 0.3),
            random_state=42 + fold_idx,
            feature_mode=args.feature_mode
        )

        # 训练
        from model_trainer import create_model
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_bal)
        
        # 图像模式下使用PCA降维（已禁用：测试表明PCA会降低效果）
        pca = None
        # if args.feature_mode == 'image':
        #     from sklearn.decomposition import PCA
        #     n_components = min(200, X_train_scaled.shape[1], X_train_scaled.shape[0])
        #     pca = PCA(n_components=n_components, random_state=42)
        #     X_train_scaled = pca.fit_transform(X_train_scaled)
        #     explained_var = pca.explained_variance_ratio_.sum()
        #     print(f"  PCA降维: {X_train_bal.shape[1]} -> {n_components} 维 (保留 {explained_var:.1%} 方差)")
        
        model = create_model(model_type)
        model.fit(X_train_scaled, y_train_bal)

        # ========== 按歌曲进行段级评估 ==========
        # 累计本折所有歌曲的指标
        fold_frame_tp, fold_frame_fp, fold_frame_fn = 0, 0, 0
        fold_seg_tp, fold_seg_fp, fold_seg_fn = 0, 0, 0
        fold_gt_count, fold_pred_count = 0, 0

        # 复用推理侧的后处理实现（median filter + segment extract/merge）
        from inference import CreakVoiceDetector
        from scipy.ndimage import median_filter

        post = CreakVoiceDetector(model_path=None, scaler_path=None, use_extra=args.use_extra, feature_mode=args.feature_mode)
        post.set_model(model, scaler)

        # 预先算好每首测试歌曲的 smoothed_probs / frame_times / y，避免阈值 sweep 时重复推理
        per_song_cache = []
        for song_idx in test_song_indices:
            song_mask = groups[test_idx] == song_idx
            X_song = X_test[song_mask]
            y_song = y_test[song_mask]
            
            # 跳过没有样本的歌曲（可能是特征提取失败或被过滤）
            if len(X_song) == 0:
                print(f"    ⚠ 歌曲 {song_names[song_idx]} 在测试集中无样本，跳过")
                continue

            X_song_scaled = scaler.transform(X_song)
            # 图像模式下应用PCA
            if pca is not None:
                X_song_scaled = pca.transform(X_song_scaled)
            raw_probs = model.predict_proba(X_song_scaled)[:, 1]
            smoothed_probs = median_filter(raw_probs, size=post.median_filter_size)

            frame_times = song_frame_times.get(song_idx)
            if frame_times is None or len(frame_times) != len(smoothed_probs):
                from config import HOP_SIZE_MS
                frame_times = np.arange(len(smoothed_probs)) * (HOP_SIZE_MS / 1000.0)

            per_song_cache.append((song_idx, y_song, frame_times, smoothed_probs))

        # 将 GT 段构造也放到缓存里（与阈值无关）
        per_song_gt_segments = {}
        # 与推理侧 _extract_segments() 对齐：段边界使用 hop 的 half-window
        # 注意：image 模式下每帧覆盖 (2*IMAGE_PATCH_CONTEXT+1) 帧的时间范围
        from config import HOP_SIZE_MS
        if args.feature_mode == 'image':
            from feature_extractor import IMAGE_PATCH_CONTEXT
            half_window = (2 * IMAGE_PATCH_CONTEXT + 1) * HOP_SIZE_MS / 2000.0  # 155ms for IMAGE_PATCH_CONTEXT=15
        else:
            half_window = HOP_SIZE_MS / 2000.0  # 5ms for frame mode
        for (song_idx, y_song, frame_times, _) in per_song_cache:
            gt_segments = []
            in_seg = False
            seg_start = 0.0
            for i_frame, label in enumerate(y_song):
                t = float(frame_times[i_frame])
                if label == 1 and not in_seg:
                    in_seg = True
                    seg_start = t - half_window
                elif label == 0 and in_seg:
                    in_seg = False
                    seg_end = float(frame_times[i_frame - 1]) + half_window
                    gt_segments.append((seg_start, seg_end))
            if in_seg:
                seg_end = float(frame_times[-1]) + half_window
                gt_segments.append((seg_start, seg_end))
            per_song_gt_segments[song_idx] = gt_segments

        # 评估函数：给定阈值，跑一遍本折
        def eval_one_threshold(th: float):
            f_frame_tp, f_frame_fp, f_frame_fn = 0, 0, 0
            f_seg_tp, f_seg_fp, f_seg_fn = 0, 0, 0
            f_gt_count, f_pred_count = 0, 0

            for (song_idx, y_song, frame_times, smoothed_probs) in per_song_cache:
                binary_pred = (smoothed_probs >= th).astype(int)

                pred_segments = post._extract_segments(frame_times, binary_pred, smoothed_probs)
                pred_segments = [(s, e, p) for (s, e, p) in pred_segments if (e - s) >= (min_duration_ms / 1000.0)]
                pred_segments = post._merge_segments(pred_segments, merge_gap_ms / 1000.0)

                gt_segments = per_song_gt_segments[song_idx]
                audio_duration = float(frame_times[-1] + half_window) if len(frame_times) > 0 else 0.0

                metrics = evaluate_detection(pred_segments, gt_segments, audio_duration)

                f_frame_tp += metrics['frame_tp']
                f_frame_fp += metrics['frame_fp']
                f_frame_fn += metrics['frame_fn']
                f_seg_tp += metrics['segment_tp']
                f_seg_fp += metrics['segment_fp']
                f_seg_fn += metrics['segment_fn']
                f_gt_count += metrics['gt_count']
                f_pred_count += metrics['pred_count']

            frame_recall = f_frame_tp / (f_frame_tp + f_frame_fn) if (f_frame_tp + f_frame_fn) > 0 else 0
            frame_precision = f_frame_tp / (f_frame_tp + f_frame_fp) if (f_frame_tp + f_frame_fp) > 0 else 0
            frame_f1 = 2 * frame_recall * frame_precision / (frame_recall + frame_precision) if (frame_recall + frame_precision) > 0 else 0

            seg_recall = f_seg_tp / (f_seg_tp + f_seg_fn) if (f_seg_tp + f_seg_fn) > 0 else 0
            seg_precision = f_seg_tp / (f_seg_tp + f_seg_fp) if (f_seg_tp + f_seg_fp) > 0 else 0
            seg_f1 = 2 * seg_recall * seg_precision / (seg_recall + seg_precision) if (seg_recall + seg_precision) > 0 else 0

            return {
                'frame_recall': frame_recall,
                'frame_precision': frame_precision,
                'frame_f1': frame_f1,
                'seg_recall': seg_recall,
                'seg_precision': seg_precision,
                'seg_f1': seg_f1,
                'gt_count': f_gt_count,
                'pred_count': f_pred_count,
            }

        if threshold_candidates is None:
            r = eval_one_threshold(prob_threshold)
            fold_frame_tp = 0  # 不再逐项暴露，直接用 r 的汇总结果
            fold_frame_fp = 0
            fold_frame_fn = 0
            fold_seg_tp = 0
            fold_seg_fp = 0
            fold_seg_fn = 0
            fold_gt_count = r['gt_count']
            fold_pred_count = r['pred_count']

            frame_recall = r['frame_recall']
            frame_precision = r['frame_precision']
            frame_f1 = r['frame_f1']

            seg_recall = r['seg_recall']
            seg_precision = r['seg_precision']
            seg_f1 = r['seg_f1']

        else:
            # 阈值 sweep：以"段级F1最高"为准（也可以换成 frame_f1）
            best = None
            all_th_results = []  # 存储所有阈值的结果，用于后续汇总
            
            print(f"\n  阈值扫描结果:")
            print(f"  {'阈值':<8} {'帧Recall':<10} {'帧Prec':<10} {'帧F1':<10} {'段Recall':<10} {'段Prec':<10} {'段F1':<10} {'预测段':<8}")
            print(f"  {'-'*76}")
            
            for th in threshold_candidates:
                r = eval_one_threshold(float(th))
                r['th'] = float(th)
                all_th_results.append(r)
                
                # 打印每个阈值的结果
                print(f"  {th:<8.2f} {r['frame_recall']:<10.4f} {r['frame_precision']:<10.4f} {r['frame_f1']:<10.4f} "
                      f"{r['seg_recall']:<10.4f} {r['seg_precision']:<10.4f} {r['seg_f1']:<10.4f} {r['pred_count']:<8}")
                
                if best is None or r['seg_f1'] > best['seg_f1']:
                    best = r.copy()
            
            print(f"  {'-'*76}")
            print(f"  最优阈值: {best['th']:.2f} (段级F1: {best['seg_f1']:.4f})")

            fold_gt_count = best['gt_count']
            fold_pred_count = best['pred_count']
            frame_recall, frame_precision, frame_f1 = best['frame_recall'], best['frame_precision'], best['frame_f1']
            seg_recall, seg_precision, seg_f1 = best['seg_recall'], best['seg_precision'], best['seg_f1']
        
        # 注意：frame_recall/frame_precision/frame_f1 和 seg_* 已由 eval_one_threshold() 正确计算
        # 不要用 fold_frame_tp 等计数器重算（这些计数器已被废弃，值为0）

        fold_results.append({
            'fold': fold_idx + 1,
            'test_songs': test_song_names_fold,
            'frame_recall': frame_recall,
            'frame_precision': frame_precision,
            'frame_f1': frame_f1,
            'seg_recall': seg_recall,
            'seg_precision': seg_precision,
            'seg_f1': seg_f1,
            'gt_count': fold_gt_count,
            'pred_count': fold_pred_count,
            'best_threshold': best['th'] if threshold_candidates is not None else prob_threshold
        })

        print(f"\n  结果 (标注:{fold_gt_count}段, 预测:{fold_pred_count}段):")
        print(f"    【帧级】 Recall: {frame_recall:.4f}, Precision: {frame_precision:.4f}, F1: {frame_f1:.4f}")
        print(f"    【段级】 Recall: {seg_recall:.4f}, Precision: {seg_precision:.4f}, F1: {seg_f1:.4f}")
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("交叉验证结果汇总")
    print("=" * 60)
    
    # 帧级指标
    frame_recalls = [r['frame_recall'] for r in fold_results]
    frame_precisions = [r['frame_precision'] for r in fold_results]
    frame_f1s = [r['frame_f1'] for r in fold_results]
    
    # 段级指标
    seg_recalls = [r['seg_recall'] for r in fold_results]
    seg_precisions = [r['seg_precision'] for r in fold_results]
    seg_f1s = [r['seg_f1'] for r in fold_results]
    
    print(f"\n【帧级指标】")
    print(f"{'Fold':<6} {'测试歌曲':<30} {'Recall':<10} {'Precision':<10} {'F1':<10}")
    print("-" * 66)
    for r in fold_results:
        songs_str = ', '.join(r['test_songs'][:2])
        if len(r['test_songs']) > 2:
            songs_str += f"... (+{len(r['test_songs'])-2})"
        print(f"{r['fold']:<6} {songs_str:<30} {r['frame_recall']:<10.4f} {r['frame_precision']:<10.4f} {r['frame_f1']:<10.4f}")
    print("-" * 66)
    print(f"{'平均':<6} {'':<30} {np.mean(frame_recalls):<10.4f} {np.mean(frame_precisions):<10.4f} {np.mean(frame_f1s):<10.4f}")
    print(f"{'标准差':<6} {'':<30} {np.std(frame_recalls):<10.4f} {np.std(frame_precisions):<10.4f} {np.std(frame_f1s):<10.4f}")
    
    print(f"\n【段级指标】")
    print(f"{'Fold':<6} {'标注段':<8} {'预测段':<8} {'Recall':<10} {'Precision':<10} {'F1':<10}")
    print("-" * 66)
    for r in fold_results:
        print(f"{r['fold']:<6} {r['gt_count']:<8} {r['pred_count']:<8} {r['seg_recall']:<10.4f} {r['seg_precision']:<10.4f} {r['seg_f1']:<10.4f}")
    print("-" * 66)
    print(f"{'平均':<6} {'':<8} {'':<8} {np.mean(seg_recalls):<10.4f} {np.mean(seg_precisions):<10.4f} {np.mean(seg_f1s):<10.4f}")
    print(f"{'标准差':<6} {'':<8} {'':<8} {np.std(seg_recalls):<10.4f} {np.std(seg_precisions):<10.4f} {np.std(seg_f1s):<10.4f}")
    
    print(f"\n【总体评估汇总】")
    print(f"  帧级 Recall:    {np.mean(frame_recalls):.4f} ± {np.std(frame_recalls):.4f}")
    print(f"  帧级 Precision: {np.mean(frame_precisions):.4f} ± {np.std(frame_precisions):.4f}")
    print(f"  帧级 F1:        {np.mean(frame_f1s):.4f} ± {np.std(frame_f1s):.4f}")
    print(f"  段级 Recall:    {np.mean(seg_recalls):.4f} ± {np.std(seg_recalls):.4f}")
    print(f"  段级 Precision: {np.mean(seg_precisions):.4f} ± {np.std(seg_precisions):.4f}")
    print(f"  段级 F1:        {np.mean(seg_f1s):.4f} ± {np.std(seg_f1s):.4f}")
    
    # 如果是阈值扫描模式，输出最优阈值建议
    if threshold_candidates is not None:
        best_thresholds = [r['best_threshold'] for r in fold_results]
        from collections import Counter
        threshold_counts = Counter(best_thresholds)
        most_common_th = threshold_counts.most_common(1)[0][0]
        avg_th = np.mean(best_thresholds)
        
        print(f"\n【阈值建议】")
        print(f"  各折最优阈值: {[f'{th:.2f}' for th in best_thresholds]}")
        print(f"  众数阈值:     {most_common_th:.2f} (出现 {threshold_counts[most_common_th]} 次)")
        print(f"  平均阈值:     {avg_th:.2f}")
        print(f"  建议阈值:     {most_common_th:.2f}")
        print(f"\n  使用建议阈值进行训练/推理:")
        print(f"    python main.py train --data_dir {data_dir} --threshold {most_common_th:.2f}")
        print(f"    python main.py cv --data_dir {data_dir} --threshold {most_common_th:.2f}")


def infer(args):
    """
    推理模式 - 输出 TextGrid 文件
    """
    print("=" * 50)
    print("气泡音检测 - 推理模式 (输出 TextGrid)")
    print("=" * 50)
    
    audio_path = args.audio
    model_path = args.model_path or MODEL_SAVE_PATH
    scaler_path = args.scaler_path or SCALER_SAVE_PATH
    
    # 检查文件
    if not os.path.exists(audio_path):
        print(f"错误: 音频文件不存在 - {audio_path}")
        return
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在 - {model_path}")
        print("请先运行训练模式")
        return
    
    # 加载检测器
    print(f"\n加载模型: {model_path}")
    detector = CreakVoiceDetector(model_path, scaler_path, use_f0=args.use_f0, f0_dir=args.f0_dir, use_extra=args.use_extra, feature_mode=args.feature_mode)
    
    # 可选参数覆盖
    if args.threshold:
        detector.prob_threshold = args.threshold
    if args.min_duration:
        detector.min_duration_ms = args.min_duration
    if args.merge_gap:
        detector.merge_gap_ms = args.merge_gap
    
    print(f"检测参数:")
    print(f"  - 特征模式: {args.feature_mode}")
    print(f"  - 概率阈值: {detector.prob_threshold}")
    print(f"  - 最短时长: {detector.min_duration_ms}ms")
    print(f"  - 合并间隔: {detector.merge_gap_ms}ms")
    if args.use_f0:
        print(f"  - 使用外部F0特征: 是 ({args.f0_dir})")
    
    # 检测
    print(f"\n检测音频: {audio_path}")
    segments = detector.detect(audio_path)
    
    # 确定输出路径
    if args.output:
        output_path = args.output
    else:
        # 默认输出到同目录，后缀改为 .TextGrid
        output_path = os.path.splitext(audio_path)[0] + "_creaky.TextGrid"
    
    # 保存 TextGrid
    save_textgrid(segments, audio_path, output_path)
    
    # 打印结果摘要
    print(f"\n检测结果:")
    print(format_segments(segments, "readable"))
    print(f"\nTextGrid 已保存到: {output_path}")


def evaluate(args):
    """
    评估模式 - 对比 TextGrid 标注，输出评估指标
    """
    print("=" * 50)
    print("气泡音检测 - 评估模式")
    print("=" * 50)
    
    audio_path = args.audio
    textgrid_path = args.textgrid
    model_path = args.model_path or MODEL_SAVE_PATH
    scaler_path = args.scaler_path or SCALER_SAVE_PATH
    
    # 检查文件
    if not os.path.exists(audio_path):
        print(f"错误: 音频文件不存在 - {audio_path}")
        return
    
    if not os.path.exists(textgrid_path):
        print(f"错误: TextGrid 文件不存在 - {textgrid_path}")
        return
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在 - {model_path}")
        print("请先运行训练模式")
        return
    
    # 加载检测器
    print(f"\n加载模型: {model_path}")
    detector = CreakVoiceDetector(model_path, scaler_path, use_f0=args.use_f0, f0_dir=args.f0_dir, use_extra=args.use_extra, feature_mode=args.feature_mode)
    
    # 可选参数覆盖
    if args.threshold:
        detector.prob_threshold = args.threshold
    if args.min_duration:
        detector.min_duration_ms = args.min_duration
    if args.merge_gap:
        detector.merge_gap_ms = args.merge_gap
    
    print(f"检测参数:")
    print(f"  - 特征模式: {args.feature_mode}")
    print(f"  - 概率阈值: {detector.prob_threshold}")
    print(f"  - 最短时长: {detector.min_duration_ms}ms")
    print(f"  - 合并间隔: {detector.merge_gap_ms}ms")
    
    # 加载标注
    print(f"\n加载标注: {textgrid_path}")
    gt_segments = load_ground_truth_from_textgrid(textgrid_path)
    print(f"  标注气泡音段数: {len(gt_segments)}")
    
    # 检测
    print(f"\n检测音频: {audio_path}")
    pred_segments = detector.detect(audio_path)
    print(f"  预测气泡音段数: {len(pred_segments)}")
    
    # 获取音频时长
    import librosa
    audio_duration = librosa.get_duration(path=audio_path)
    
    # 评估
    metrics = evaluate_detection(pred_segments, gt_segments, audio_duration)
    
    # 输出报告
    report = format_evaluation_report(metrics, gt_segments, pred_segments)
    print(f"\n{report}")
    
    # 保存报告
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n报告已保存到: {args.output}")


def batch_infer(args):
    """
    批量推理模式 - 输出 TextGrid 文件
    """
    print("=" * 50)
    print("气泡音检测 - 批量推理模式")
    print("=" * 50)
    
    input_dir = args.input_dir
    output_dir = args.output_dir
    model_path = args.model_path or MODEL_SAVE_PATH
    scaler_path = args.scaler_path or SCALER_SAVE_PATH
    
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 加载检测器
    print(f"加载模型: {model_path}")
    print(f"特征模式: {args.feature_mode}")
    detector = CreakVoiceDetector(model_path, scaler_path, use_f0=args.use_f0, f0_dir=args.f0_dir, use_extra=args.use_extra, feature_mode=args.feature_mode)
    
    # 查找所有音频文件
    audio_files = list(Path(input_dir).rglob("*.wav"))
    print(f"找到 {len(audio_files)} 个音频文件")
    
    # 批量处理
    for i, audio_path in enumerate(audio_files, 1):
        print(f"\n[{i}/{len(audio_files)}] 处理: {audio_path.name}")
        
        try:
            segments = detector.detect(str(audio_path))
            
            # 保存 TextGrid
            output_file = Path(output_dir) / f"{audio_path.stem}_creaky.TextGrid"
            save_textgrid(segments, str(audio_path), str(output_file))
            
            print(f"  检测到 {len(segments)} 个气泡音片段 -> {output_file.name}")
            
        except Exception as e:
            print(f"  处理失败: {e}")
    
    print(f"\n批量处理完成! TextGrid 文件保存在: {output_dir}")


def batch_eval(args):
    """
    批量评估模式 - 对比标注，统计整体指标
    """
    print("=" * 50)
    print("气泡音检测 - 批量评估模式")
    print("=" * 50)
    
    input_dir = args.input_dir
    model_path = args.model_path or MODEL_SAVE_PATH
    scaler_path = args.scaler_path or SCALER_SAVE_PATH
    
    # 加载检测器
    print(f"加载模型: {model_path}")
    print(f"特征模式: {args.feature_mode}")
    detector = CreakVoiceDetector(model_path, scaler_path, use_f0=args.use_f0, f0_dir=args.f0_dir, use_extra=args.use_extra, feature_mode=args.feature_mode)
    
    # 设置检测参数
    if args.threshold is not None:
        detector.prob_threshold = args.threshold
    if args.min_duration is not None:
        detector.min_duration_ms = args.min_duration
    if args.merge_gap is not None:
        detector.merge_gap_ms = args.merge_gap
    
    print(f"检测参数:")
    print(f"  - 概率阈值: {detector.prob_threshold}")
    print(f"  - 最短时长: {detector.min_duration_ms}ms")
    print(f"  - 合并间隔: {detector.merge_gap_ms}ms")
    
    # 查找所有 wav 文件
    audio_files = list(Path(input_dir).rglob("*.wav"))
    print(f"找到 {len(audio_files)} 个音频文件")
    
    # 统计
    total_metrics = {
        "frame_tp": 0, "frame_fp": 0, "frame_fn": 0, "frame_tn": 0,
        "segment_tp": 0, "segment_fp": 0, "segment_fn": 0,
        "gt_count": 0, "pred_count": 0
    }
    processed = 0
    skipped = 0
    
    import librosa
    
    for i, audio_path in enumerate(audio_files, 1):
        # 查找对应的 TextGrid
        textgrid_path = audio_path.with_suffix(".TextGrid")
        if not textgrid_path.exists():
            # 尝试其他常见命名
            textgrid_path = Path(str(audio_path).replace(".wav", ".TextGrid"))
        
        if not textgrid_path.exists():
            print(f"[{i}/{len(audio_files)}] 跳过 (无对应 TextGrid): {audio_path.name}")
            skipped += 1
            continue
        
        print(f"[{i}/{len(audio_files)}] 评估: {audio_path.name}")
        
        try:
            # 加载标注
            gt_segments = load_ground_truth_from_textgrid(str(textgrid_path))
            
            # 检测
            pred_segments = detector.detect(str(audio_path))
            
            # 获取时长
            audio_duration = librosa.get_duration(path=str(audio_path))
            
            # 评估
            metrics = evaluate_detection(pred_segments, gt_segments, audio_duration)
            
            # 累加
            for key in total_metrics:
                total_metrics[key] += metrics[key]
            
            processed += 1
            print(f"  标注: {len(gt_segments)}, 预测: {len(pred_segments)}, "
                  f"帧Recall: {metrics['frame_recall']:.3f}, 段Recall: {metrics['segment_recall']:.3f}")
            
        except Exception as e:
            print(f"  处理失败: {e}")
            skipped += 1
    
    # 计算总体指标
    print("\n" + "=" * 60)
    print("批量评估结果汇总")
    print("=" * 60)
    print(f"处理文件数: {processed}, 跳过: {skipped}")
    print(f"标注气泡音总段数: {total_metrics['gt_count']}")
    print(f"预测气泡音总段数: {total_metrics['pred_count']}")
    
    # 帧级
    tp, fp, fn = total_metrics['frame_tp'], total_metrics['frame_fp'], total_metrics['frame_fn']
    frame_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    frame_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    frame_f1 = 2 * frame_recall * frame_precision / (frame_recall + frame_precision) if (frame_recall + frame_precision) > 0 else 0
    
    print(f"\n【帧级指标】")
    print(f"  Recall:    {frame_recall:.4f}")
    print(f"  Precision: {frame_precision:.4f}")
    print(f"  F1:        {frame_f1:.4f}")
    
    # 段级
    tp, fp, fn = total_metrics['segment_tp'], total_metrics['segment_fp'], total_metrics['segment_fn']
    seg_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    seg_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    seg_f1 = 2 * seg_recall * seg_precision / (seg_recall + seg_precision) if (seg_recall + seg_precision) > 0 else 0
    
    print(f"\n【段级指标】")
    print(f"  Recall:    {seg_recall:.4f}")
    print(f"  Precision: {seg_precision:.4f}")
    print(f"  F1:        {seg_f1:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="气泡音检测工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 训练模型
  python main.py train --data_dir ./data --model random_forest
  
  # 训练模型 (启用数据增强)
  python main.py train --data_dir ./data --augment --augment_factor 3
  
  # 推理 (输出 TextGrid)
  python main.py infer --audio test.wav
  python main.py infer --audio test.wav --output result.TextGrid
  
  # 评估 (对比标注)
  python main.py eval --audio test.wav --textgrid test.TextGrid
  
  # 批量推理
  python main.py batch --input_dir ./audios --output_dir ./results
  
  # 批量评估
  python main.py batch_eval --input_dir ./data
  
  # 交叉验证 (评估模型泛化能力)
  python main.py cv --data_dir ./data --folds 5
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="运行模式")
    
    # ========== 训练模式 ==========
    train_parser = subparsers.add_parser("train", help="训练模型")
    train_parser.add_argument("--data_dir", required=True, help="训练数据目录 (包含 wav 和 TextGrid 文件)")
    train_parser.add_argument("--model", default="random_forest",
                              choices=["random_forest", "extra_trees", "logistic", "svm"],
                              help="模型类型 (默认: random_forest; 图像特征模式推荐 logistic/svm)")
    train_parser.add_argument("--output_dir", help="模型输出目录")
    train_parser.add_argument("--neg_ratio", type=int, default=5, help="负类下采样比例 (默认: 5)")
    train_parser.add_argument("--augment", action="store_true", default=True, help="启用数据增强 (扩充正类样本)，默认开启")
    train_parser.add_argument("--no_augment", action="store_false", dest="augment", help="关闭数据增强")
    train_parser.add_argument("--augment_factor", type=int, default=3, help="数据增强倍数 (默认: 3)")
    train_parser.add_argument("--use_smote", action="store_true", default=False, help="使用SMOTE过采样 (默认关闭)")
    train_parser.add_argument("--no_smote", action="store_true", help="禁用SMOTE过采样")
    train_parser.add_argument("--smote_ratio", type=float, default=0.3, help="SMOTE目标比例 (默认: 0.3)")
    train_parser.add_argument("--use_f0", action="store_true", help="启用外部F0特征 (需要提供 --f0_dir)")
    train_parser.add_argument("--f0_dir", help="外部F0文件目录（文件名格式: 歌名.f0.npy）")
    train_parser.add_argument("--use_extra", action="store_true", default=True, help="启用除MFCC/F0外的额外特征组(能量/谱/时域/HNR等)，默认启用")
    train_parser.add_argument("--no_extra", action="store_false", dest="use_extra", help="关闭额外特征组（只用MFCC相关 + 可选F0）")
    train_parser.add_argument("--feature_mode", default="frame", choices=["frame", "image"],
                              help="特征模式: frame(默认64维帧特征) 或 image(log-mel patch + HOG/LBP图像特征)")
    
    # ========== 交叉验证模式 ==========
    cv_parser = subparsers.add_parser("cv", help="交叉验证 - 按歌曲分组的K-Fold验证")
    cv_parser.add_argument("--data_dir", required=True, help="数据目录")
    cv_parser.add_argument("--folds", type=int, default=5, help="交叉验证折数 (默认: 5)")
    cv_parser.add_argument("--model", default="random_forest",
                           choices=["random_forest", "extra_trees", "logistic", "svm"],
                           help="模型类型 (默认: random_forest; 图像特征模式推荐 logistic/svm)")
    cv_parser.add_argument("--compare_models", action="store_true",
                           help="一次性对比所有分类器，输出综合对比结果")
    cv_parser.add_argument("--neg_ratio", type=int, default=5, help="负类下采样比例 (默认: 5)")
    cv_parser.add_argument("--augment", action="store_true", default=True, help="启用数据增强，默认开启")
    cv_parser.add_argument("--no_augment", action="store_false", dest="augment", help="关闭数据增强")
    cv_parser.add_argument("--augment_factor", type=int, default=3, help="数据增强倍数 (默认: 3)")
    cv_parser.add_argument("--use_smote", action="store_true", default=False, help="使用SMOTE过采样 (默认关闭)")
    cv_parser.add_argument("--no_smote", action="store_true", help="禁用SMOTE过采样")
    cv_parser.add_argument("--smote_ratio", type=float, default=0.3, help="SMOTE目标比例 (默认: 0.3)")
    cv_parser.add_argument("--threshold", type=float, help="概率阈值 (0~1)")
    cv_parser.add_argument(
        "--threshold_sweep",
        type=float,
        nargs='+',
        help="一次给多个阈值，自动选择段级F1最优者（例如: --threshold_sweep 0.6 0.7 0.8 0.85 0.9）"
    )
    cv_parser.add_argument("--min_duration", type=float, help="最短持续时长 (毫秒)")
    cv_parser.add_argument("--merge_gap", type=float, help="合并间隔阈值 (毫秒)")
    cv_parser.add_argument("--use_f0", action="store_true", help="启用外部F0特征 (需要提供 --f0_dir)")
    cv_parser.add_argument("--f0_dir", help="外部F0文件目录（文件名格式: 歌名.f0.npy）")
    cv_parser.add_argument("--sweep_threshold", action="store_true", 
                           help="自动扫描阈值（0.5~0.95），找出最优阈值")
    cv_parser.add_argument("--use_extra", action="store_true", default=True, help="启用除MFCC/F0外的额外特征组，默认启用")
    cv_parser.add_argument("--no_extra", action="store_false", dest="use_extra", help="关闭额外特征组")
    cv_parser.add_argument("--feature_mode", default="frame", choices=["frame", "image"],
                           help="特征模式: frame(默认) 或 image(HOG/LBP图像特征)")
    
    # ========== 推理模式 (输出 TextGrid) ==========
    infer_parser = subparsers.add_parser("infer", help="推理模式 - 输出 TextGrid 文件")
    infer_parser.add_argument("--audio", required=True, help="音频文件路径")
    infer_parser.add_argument("--output", help="TextGrid 输出路径 (默认: 同目录下 *_creaky.TextGrid)")
    infer_parser.add_argument("--model_path", help="模型文件路径")
    infer_parser.add_argument("--scaler_path", help="标准化器文件路径")
    infer_parser.add_argument("--threshold", type=float, help="概率阈值 (0~1)")
    infer_parser.add_argument("--min_duration", type=float, help="最短持续时长 (毫秒)")
    infer_parser.add_argument("--merge_gap", type=float, help="合并间隔阈值 (毫秒)")
    infer_parser.add_argument("--use_f0", action="store_true", help="启用外部F0特征 (需要提供 --f0_dir)")
    infer_parser.add_argument("--f0_dir", help="外部F0文件目录（文件名格式: 歌名.f0.npy）")
    infer_parser.add_argument("--use_extra", action="store_true", default=True, help="启用除MFCC/F0外的额外特征组，默认启用")
    infer_parser.add_argument("--no_extra", action="store_false", dest="use_extra", help="关闭额外特征组")
    infer_parser.add_argument("--feature_mode", default="frame", choices=["frame", "image"],
                              help="特征模式: frame(默认) 或 image(HOG/LBP图像特征)")
    
    # ========== 评估模式 (对比标注) ==========
    eval_parser = subparsers.add_parser("eval", help="评估模式 - 对比标注文件，输出指标")
    eval_parser.add_argument("--audio", required=True, help="音频文件路径")
    eval_parser.add_argument("--textgrid", required=True, help="TextGrid 标注文件路径")
    eval_parser.add_argument("--output", help="评估报告输出路径")
    eval_parser.add_argument("--model_path", help="模型文件路径")
    eval_parser.add_argument("--scaler_path", help="标准化器文件路径")
    eval_parser.add_argument("--threshold", type=float, help="概率阈值 (0~1)")
    eval_parser.add_argument("--min_duration", type=float, help="最短持续时长 (毫秒)")
    eval_parser.add_argument("--merge_gap", type=float, help="合并间隔阈值 (毫秒)")
    eval_parser.add_argument("--use_f0", action="store_true", help="启用外部F0特征 (需要提供 --f0_dir)")
    eval_parser.add_argument("--f0_dir", help="外部F0文件目录（文件名格式: 歌名.f0.npy）")
    eval_parser.add_argument("--use_extra", action="store_true", default=True, help="启用除MFCC/F0外的额外特征组，默认启用")
    eval_parser.add_argument("--no_extra", action="store_false", dest="use_extra", help="关闭额外特征组")
    eval_parser.add_argument("--feature_mode", default="frame", choices=["frame", "image"],
                             help="特征模式: frame(默认) 或 image(HOG/LBP图像特征)")
    
    # ========== 批量推理模式 ==========
    batch_parser = subparsers.add_parser("batch", help="批量推理 - 输出 TextGrid 文件")
    batch_parser.add_argument("--input_dir", required=True, help="音频文件目录")
    batch_parser.add_argument("--output_dir", required=True, help="TextGrid 输出目录")
    batch_parser.add_argument("--model_path", help="模型文件路径")
    batch_parser.add_argument("--scaler_path", help="标准化器文件路径")
    batch_parser.add_argument("--use_f0", action="store_true", help="启用外部F0特征 (需要提供 --f0_dir)")
    batch_parser.add_argument("--f0_dir", help="外部F0文件目录（文件名格式: 歌名.f0.npy）")
    batch_parser.add_argument("--use_extra", action="store_true", default=True, help="启用除MFCC/F0外的额外特征组，默认启用")
    batch_parser.add_argument("--no_extra", action="store_false", dest="use_extra", help="关闭额外特征组")
    batch_parser.add_argument("--feature_mode", default="frame", choices=["frame", "image"],
                              help="特征模式: frame(默认) 或 image(HOG/LBP图像特征)")
    
    # ========== 批量评估模式 ==========
    batch_eval_parser = subparsers.add_parser("batch_eval", help="批量评估 - 对比标注，统计整体指标")
    batch_eval_parser.add_argument("--input_dir", required=True, help="数据目录 (包含 wav 和对应 TextGrid)")
    batch_eval_parser.add_argument("--model_path", help="模型文件路径")
    batch_eval_parser.add_argument("--scaler_path", help="标准化器文件路径")
    batch_eval_parser.add_argument("--threshold", type=float, help="概率阈值 (0~1)")
    batch_eval_parser.add_argument("--min_duration", type=float, help="最短持续时长 (毫秒)")
    batch_eval_parser.add_argument("--merge_gap", type=float, help="合并间隔阈值 (毫秒)")
    batch_eval_parser.add_argument("--use_f0", action="store_true", help="启用外部F0特征 (需要提供 --f0_dir)")
    batch_eval_parser.add_argument("--f0_dir", help="外部F0文件目录（文件名格式: 歌名.f0.npy）")
    batch_eval_parser.add_argument("--use_extra", action="store_true", default=True, help="启用除MFCC/F0外的额外特征组，默认启用")
    batch_eval_parser.add_argument("--no_extra", action="store_false", dest="use_extra", help="关闭额外特征组")
    batch_eval_parser.add_argument("--feature_mode", default="frame", choices=["frame", "image"],
                                   help="特征模式: frame(默认) 或 image(HOG/LBP图像特征)")
    
    args = parser.parse_args()

    # 兼容写法：如果提供了 --f0_dir 但忘记写 --use_f0，则自动启用F0特征
    if getattr(args, 'f0_dir', None) and not getattr(args, 'use_f0', False):
        args.use_f0 = True

    if args.command == "train":
        train(args)
    elif args.command == "cv":
        cross_validate(args)
    elif args.command == "infer":
        infer(args)
    elif args.command == "eval":
        evaluate(args)
    elif args.command == "batch":
        batch_infer(args)
    elif args.command == "batch_eval":
        batch_eval(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()