"""
气泡音检测 - 模型训练模块
"""

import os
import pickle
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve, average_precision_score,
    f1_score, recall_score, precision_score
)
import warnings

from config import (
    TEST_SIZE, RANDOM_STATE, POSITIVE_CLASS_WEIGHT,
    N_ESTIMATORS, MAX_DEPTH, MIN_SAMPLES_SPLIT, MIN_SAMPLES_LEAF,
    MODEL_SAVE_PATH, SCALER_SAVE_PATH
)


def get_all_model_types() -> list:
    """
    获取所有支持的模型类型列表
    
    Returns:
        list: 模型类型名称列表
    """
    return ["random_forest", "extra_trees", "logistic", "svm", "svm_rbf"]


def create_model(model_type: str = "random_forest"):
    """
    创建模型
    
    Args:
        model_type: 模型类型
            - "random_forest": 随机森林 (推荐，树模型默认)
            - "extra_trees": ExtraTrees
            - "logistic": 逻辑回归 (图像特征推荐)
            - "svm": 线性SVM (图像特征推荐)
    
    Returns:
        model: 分类器实例
    """
    if model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            min_samples_split=MIN_SAMPLES_SPLIT,
            min_samples_leaf=MIN_SAMPLES_LEAF,
            class_weight={0: 1, 1: POSITIVE_CLASS_WEIGHT},
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1
        )
    elif model_type == "extra_trees":
        model = ExtraTreesClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            min_samples_split=MIN_SAMPLES_SPLIT,
            min_samples_leaf=MIN_SAMPLES_LEAF,
            class_weight={0: 1, 1: POSITIVE_CLASS_WEIGHT},
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1
        )
    elif model_type == "logistic":
        # 逻辑回归 - 图像特征模式推荐
        model = LogisticRegression(
            C=1.0,
            class_weight={0: 1, 1: POSITIVE_CLASS_WEIGHT},
            max_iter=1000,
            solver='lbfgs',
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    elif model_type == "svm":
        # 线性SVM - 图像特征模式推荐
        # LinearSVC 不支持 predict_proba，需要用 CalibratedClassifierCV 包装
        base_svm = LinearSVC(
            C=1.0,
            class_weight={0: 1, 1: POSITIVE_CLASS_WEIGHT},
            max_iter=2000,
            random_state=RANDOM_STATE
        )
        model = CalibratedClassifierCV(base_svm, cv=3)
    elif model_type == "svm_rbf":
        # RBF核SVM - 适合中低维稠密特征，能学习非线性边界
        # SVC 原生支持 predict_proba（需要 probability=True）
        model = SVC(
            C=1.0,
            kernel='rbf',
            gamma='scale',  # 自动选择 gamma = 1 / (n_features * X.var())
            class_weight={0: 1, 1: POSITIVE_CLASS_WEIGHT},
            probability=True,  # 启用概率输出
            random_state=RANDOM_STATE,
            cache_size=500  # 增大缓存加速训练
        )
    else:
        raise ValueError(f"未知的模型类型: {model_type}，支持: {get_all_model_types()}")
    
    return model


def train_model(X: np.ndarray, y: np.ndarray,
                model_type: str = "random_forest",
                use_scaler: bool = True) -> tuple:
    """
    训练模型
    
    Args:
        X: 特征矩阵
        y: 标签数组
        model_type: 模型类型
        use_scaler: 是否使用标准化
    
    Returns:
        model: 训练好的模型
        scaler: 标准化器 (如果使用)
        metrics: 评估指标字典
    """
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"训练集: {len(y_train)} 样本")
    print(f"测试集: {len(y_test)} 样本")
    
    # 标准化
    scaler = None
    if use_scaler:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        print("已应用特征标准化")
    
    # 创建并训练模型
    print(f"\n开始训练 {model_type} 模型...")
    model = create_model(model_type)
    
    model.fit(X_train, y_train)
    
    print("训练完成!")
    
    # 评估
    print("\n========== 模型评估 ==========")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # 分类报告
    print("\n分类报告:")
    print(classification_report(y_test, y_pred, target_names=["非气泡音", "气泡音"]))
    
    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    print("\n混淆矩阵:")
    print(f"  预测非气泡音  预测气泡音")
    print(f"实际非气泡音  {cm[0, 0]:>8}  {cm[0, 1]:>8}")
    print(f"实际气泡音    {cm[1, 0]:>8}  {cm[1, 1]:>8}")
    
    # 关键指标
    recall = recall_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    ap = average_precision_score(y_test, y_prob)
    
    print(f"\n关键指标 (偏向不漏检):")
    print(f"  Recall (召回率/不漏检): {recall:.4f}")
    print(f"  Precision (精确率):     {precision:.4f}")
    print(f"  F1 Score:               {f1:.4f}")
    print(f"  Average Precision (AP): {ap:.4f}")
    
    metrics = {
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "ap": ap,
        "confusion_matrix": cm
    }
    
    return model, scaler, metrics


def save_model(model, scaler, model_path: str = MODEL_SAVE_PATH,
               scaler_path: str = SCALER_SAVE_PATH):
    """
    保存模型和标准化器
    """
    # 创建目录
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"模型已保存到: {model_path}")
    
    if scaler is not None:
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"标准化器已保存到: {scaler_path}")


def load_model(model_path: str = MODEL_SAVE_PATH,
               scaler_path: str = SCALER_SAVE_PATH):
    """
    加载模型和标准化器
    """
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    scaler = None
    if os.path.exists(scaler_path):
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
    
    return model, scaler


if __name__ == "__main__":
    print("模型训练模块测试")
    
    # 生成模拟数据测试
    np.random.seed(42)
    X_test = np.random.randn(1000, 45)
    y_test = np.random.choice([0, 1], size=1000, p=[0.9, 0.1])
    
    model, scaler, metrics = train_model(X_test, y_test, model_type="random_forest")
