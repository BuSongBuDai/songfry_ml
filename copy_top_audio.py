"""
从筛选结果CSV中提取排名351-700的音频，复制到新文件夹
"""
import os
import csv
import shutil

# 配置路径
CSV_PATH = "筛选结果.csv"
SOURCE_DIR = "待筛音频"
TARGET_DIR = "气泡音351-700"  # 新文件夹名称
START_N = 350  # 起始位置（跳过前350个）
END_N = 700  # 结束位置

def main():
    # 创建目标文件夹
    if not os.path.exists(TARGET_DIR):
        os.makedirs(TARGET_DIR)
        print(f"创建目标文件夹: {TARGET_DIR}")
    
    # 读取CSV，获取第351-700个文件名（第二列）
    audio_files = []
    with open(CSV_PATH, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)  # 跳过表头
        print(f"CSV表头: {header}")
        
        for i, row in enumerate(reader):
            if i < START_N:  # 跳过前350个
                continue
            if i >= END_N:  # 到700停止
                break
            filename = row[1]  # 第二列是文件名
            audio_files.append(filename)
    
    print(f"\n共读取到 {len(audio_files)} 个文件名")
    
    # 复制文件
    success_count = 0
    fail_count = 0
    
    for i, filename in enumerate(audio_files, 1):
        src_path = os.path.join(SOURCE_DIR, filename)
        dst_path = os.path.join(TARGET_DIR, filename)
        
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            success_count += 1
            if i % 50 == 0:  # 每50个打印一次进度
                print(f"进度: {i}/{len(audio_files)}")
        else:
            print(f"警告: 文件不存在 - {src_path}")
            fail_count += 1
    
    print(f"\n完成!")
    print(f"成功复制: {success_count} 个文件")
    print(f"失败: {fail_count} 个文件")
    print(f"文件已保存到: {os.path.abspath(TARGET_DIR)}")

if __name__ == "__main__":
    main()
