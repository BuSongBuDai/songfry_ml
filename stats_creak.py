import argparse
import csv
import glob
import os
from typing import Dict, List, Optional, Tuple

import soundfile as sf
import textgrid as tg


def _find_textgrids(data_dir: str, split: Optional[str]) -> List[str]:
    if split is None:
        pattern = os.path.join(data_dir, "**", "*.TextGrid")
        return sorted(glob.glob(pattern, recursive=True))
    pattern = os.path.join(data_dir, split, "*.TextGrid")
    return sorted(glob.glob(pattern))


def _tier_by_name(textgrid_obj: tg.TextGrid, tier_name: str):
    """返回指定名称的层，找不到返回 None"""
    return textgrid_obj.getFirst(tier_name)


def _sum_creak_duration_seconds(creak_tier, creak_marks: List[str]) -> float:
    marks = set(m.strip() for m in creak_marks if m.strip() != "")
    total = 0.0
    for interval in creak_tier.intervals:
        if interval.mark in marks:
            dur = float(interval.maxTime) - float(interval.minTime)
            if dur > 0:
                total += dur
    return total


def _wav_duration_seconds(wav_path: str) -> float:
    info = sf.info(wav_path)
    return float(info.frames) / float(info.samplerate)


def _format_seconds(sec: float) -> str:
    # 保留3位小数，方便看毫秒级
    return f"{sec:.3f}"


def main():
    ap = argparse.ArgumentParser(description="统计数据集中气泡音时长与占比")
    ap.add_argument("--data_dir", required=True, help="数据根目录，例如 dataset")
    ap.add_argument("--split", default="train", help="子目录名：train/dev/test；如需扫描所有子目录用 all")
    ap.add_argument("--creak_tier_name", default="creak", help="TextGrid中的气泡音层名称，例如 creaky")
    ap.add_argument(
        "--creak_marks",
        default="c,1",
        help="哪些interval算气泡音，逗号分隔；例如 c,1 或 1。默认 c,1",
    )
    ap.add_argument("--csv", default=None, help="输出csv路径（可选）。默认输出到 output_dir/stats.csv")
    ap.add_argument("--output_dir", default=None, help="输出目录（可选），用于放csv")
    args = ap.parse_args()

    creak_marks = [s.strip() for s in args.creak_marks.split(",")]

    split = None if args.split == "all" else args.split
    textgrids = _find_textgrids(args.data_dir, split)
    if not textgrids:
        raise RuntimeError(f"No TextGrid found under {args.data_dir} (split={args.split})")

    rows: List[Dict[str, str]] = []
    sum_wav_sec = 0.0
    sum_creak_sec = 0.0
    missing_wav = 0

    missing_tier = 0
    for tg_path in textgrids:
        wav_path = tg_path.replace(".TextGrid", ".wav")
        if not os.path.exists(wav_path):
            missing_wav += 1
            continue

        grid = tg.TextGrid.fromFile(tg_path)
        creak_tier = _tier_by_name(grid, args.creak_tier_name)
        
        if creak_tier is None:
            # 打印该文件实际有哪些层，方便排查
            tier_names = [t.name for t in grid.tiers]
            print(f"[WARN] 跳过 {os.path.basename(tg_path)}: 没有'{args.creak_tier_name}'层, 实际层: {tier_names}")
            missing_tier += 1
            continue

        creak_sec = _sum_creak_duration_seconds(creak_tier, creak_marks=creak_marks)
        wav_sec = _wav_duration_seconds(wav_path)
        ratio = (creak_sec / wav_sec) if wav_sec > 0 else 0.0

        sum_wav_sec += wav_sec
        sum_creak_sec += creak_sec

        rows.append(
            {
                "file": os.path.basename(wav_path),
                "wav_sec": _format_seconds(wav_sec),
                "creak_sec": _format_seconds(creak_sec),
                "creak_ratio": f"{ratio:.6f}",
                "textgrid": tg_path,
            }
        )

    total_ratio = (sum_creak_sec / sum_wav_sec) if sum_wav_sec > 0 else 0.0

    # 输出到csv
    out_csv = args.csv
    if out_csv is None and args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
        out_csv = os.path.join(args.output_dir, f"creak_stats_{args.split}.csv")

    if out_csv is not None:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["file", "wav_sec", "creak_sec", "creak_ratio", "textgrid"],
            )
            writer.writeheader()
            for r in rows:
                writer.writerow(r)

    # 控制台汇总
    print(f"TextGrid files: {len(textgrids)}")
    print(f"Rows written: {len(rows)}")
    if missing_wav:
        print(f"Missing wav for {missing_wav} TextGrid(s)")
    if missing_tier:
        print(f"Missing '{args.creak_tier_name}' tier for {missing_tier} TextGrid(s)")
    print(f"Total wav duration (sec): {_format_seconds(sum_wav_sec)}")
    print(f"Total creak duration (sec): {_format_seconds(sum_creak_sec)}")
    print(f"Overall creak ratio: {total_ratio:.6f}")
    if out_csv is not None:
        print(f"CSV: {out_csv}")


if __name__ == "__main__":
    main()
