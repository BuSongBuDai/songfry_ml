"""
诊断脚本：检查图像特征提取、PCA降维效果和快速验证
"""
import numpy as np
from data_processor import find_matching_files, process_single_file, balance_dataset

print("=" * 60)
print("气泡音检测 - 图像特征诊断")
print("=" * 60)

# 取前5个文件快速测试
file_pairs = find_matching_files('data')[:10]
print(f"\n使用 {len(file_pairs)} 个文件进行快速验证")

all_features = []
all_labels = []
for wav_path, tg_path in file_pairs:
    features, labels, _ = process_single_file(wav_path, tg_path, feature_mode='image', return_frame_times=True)
    all_features.append(features)
    all_labels.append(labels)
    pos_count = np.sum(labels == 1)
    print(f"  {wav_path.split('/')[-1].split(chr(92))[-1]}: {len(labels)} 帧, {pos_count} 正类")

X = np.vstack(all_features)
y = np.concatenate(all_labels)

print(f"\n=== 原始数据 ===")
print(f"总样本数: {len(y)}")
print(f"正类数量: {np.sum(y == 1)}")
print(f"特征维度: {X.shape[1]}")

# 平衡数据
X_bal, y_bal = balance_dataset(X, y, ratio=5, use_augmentation=True, augment_factor=3)
print(f"\n=== 平衡后 ===")
print(f"总样本数: {len(y_bal)}")
print(f"正类数量: {np.sum(y_bal == 1)}")

# 标准化
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_bal)

# PCA降维
from sklearn.decomposition import PCA
n_components = min(200, X_scaled.shape[1], X_scaled.shape[0])
pca = PCA(n_components=n_components, random_state=42)
X_pca = pca.fit_transform(X_scaled)
explained_var = pca.explained_variance_ratio_.sum()

print(f"\n=== PCA降维 ===")
print(f"原始维度: {X_scaled.shape[1]}")
print(f"降维后: {n_components}")
print(f"保留方差: {explained_var:.1%}")

# 简单训练测试
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from model_trainer import create_model

X_train, X_test, y_train, y_test = train_test_split(X_pca, y_bal, test_size=0.3, random_state=42, stratify=y_bal)

print(f"\n=== 模型训练 ===")
print(f"训练集: {len(y_train)} (正类: {np.sum(y_train==1)})")
print(f"测试集: {len(y_test)} (正类: {np.sum(y_test==1)})")

# 测试多个模型
models_to_test = ['logistic', 'svm', 'random_forest']
results = []

for model_name in models_to_test:
    model = create_model(model_name)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    f1 = f1_score(y_test, y_pred)
    
    # 正负类分离度
    pos_prob_mean = y_prob[y_test == 1].mean()
    neg_prob_mean = y_prob[y_test == 0].mean()
    
    results.append({
        'model': model_name,
        'f1': f1,
        'pos_prob': pos_prob_mean,
        'neg_prob': neg_prob_mean,
        'separation': pos_prob_mean - neg_prob_mean
    })
    print(f"\n{model_name}:")
    print(f"  F1: {f1:.4f}")
    print(f"  正类预测概率均值: {pos_prob_mean:.4f}")
    print(f"  负类预测概率均值: {neg_prob_mean:.4f}")
    print(f"  分离度: {pos_prob_mean - neg_prob_mean:.4f}")

# 对比：不使用PCA的效果
print(f"\n=== 对比：无PCA ===")
X_train_nopca, X_test_nopca, _, _ = train_test_split(X_scaled, y_bal, test_size=0.3, random_state=42, stratify=y_bal)
model_nopca = create_model('logistic')
model_nopca.fit(X_train_nopca, y_train)
y_pred_nopca = model_nopca.predict(X_test_nopca)
f1_nopca = f1_score(y_test, y_pred_nopca)
print(f"logistic (无PCA): F1 = {f1_nopca:.4f}")

# 总结
print(f"\n=== 总结 ===")
best = max(results, key=lambda x: x['f1'])
print(f"最佳模型: {best['model']}, F1={best['f1']:.4f}")
print(f"PCA降维效果: {X.shape[1]}维 -> {n_components}维, 保留{explained_var:.1%}方差")
if f1_nopca < best['f1']:
    print(f"PCA提升: {best['f1'] - f1_nopca:.4f}")
else:
    print(f"PCA无明显提升")