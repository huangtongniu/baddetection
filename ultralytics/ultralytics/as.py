"""
from ultralytics import YOLO

# Load a pretrained YOLO model (recommended for training)
model = YOLO('yolov8n-cls.pt')

data_path = r"D:\PythonProject\BadPixelDetection\ultralytics\ultralytics\cfg\datasets\NEU-DET.yaml"
#data_path = '/content/drive/MyDrive/ultralytics/cfg/datasets/NEU-DET.yaml'

results = model.train(data="bad1.yaml", epochs=60, imgsz=1280, batch=4)

# Evaluate the model's performance on the validation set
results = model.val()

# Export the model to ONNX format
success = model.export(format="onnx")

print("Training finished.")

"""

import warnings
warnings.filterwarnings('ignore') # 忽略一些不必要的警告
from ultralytics import YOLO
import pandas as pd
import os

DATASET_ROOT = "datasets/anshi_kfold" 
PROJECT_DIR = "runs/kfold_experiment"

MODEL_NAME = "yolov8n-cls.pt" 

# 训练参数
EPOCHS = 50       # 训练轮数 (根据您的时间调整，小样本50-100通常够了)
BATCH_SIZE = 4  
IMG_SIZE = 1280   # 分类任务标准尺寸
K_FOLDS = 5       # 折数

# ====================================================================
# 🚀 K-Fold 训练主逻辑
# ====================================================================
if __name__ == "__main__":
    
    # 用于存储每一折的结果
    results_list = []

    print(f"🚀 开始 {K_FOLDS} 折交叉验证 training...")
    print(f"📂 数据集路径: {DATASET_ROOT}")
    print(f"🤖 使用模型: {MODEL_NAME}")

    for k in range(1, K_FOLDS + 1):
        fold_name = f"fold_{k}"
        data_path = os.path.join(DATASET_ROOT, fold_name)
        
        print(f"\n" + "="*40)
        print(f"   正在训练第 {k}/{K_FOLDS} 折 ({fold_name})")
        print(f"="*40)
        
        # 1. 每次循环都要重新加载一个新的预训练模型
        model = YOLO(MODEL_NAME)
        
        # 2. 开始训练
        # project: 总体项目文件夹
        # name: 这一折的子文件夹名 (例如 runs/kfold_experiment/fold_1)
        train_results = model.train(
            data=data_path,
            epochs=EPOCHS,
            imgsz=IMG_SIZE,
            batch=BATCH_SIZE,
            project=PROJECT_DIR,
            name=fold_name,
            exist_ok=True, # 如果文件夹已存在，允许覆盖
            verbose=True
        )
        
        # 3. 获取验证集指标
        metrics = model.val() 
        
        top1_acc = metrics.top1   # Top-1 准确率
        top5_acc = metrics.top5   # Top-5 准确率
        print(f"✅ 第 {k} 折结果: Top1_Acc = {top1_acc:.4f}")

        # 记录结果
        results_list.append({
            "Fold": k,
            "Top1_Accuracy": top1_acc,
            "Top5_Accuracy": top5_acc,
            "Save_Dir": os.path.join(PROJECT_DIR, fold_name)
        })


    print("\n" + "="*40)
    print("🎉 K-Fold 交叉验证完成！结果汇总：")
    print("="*40)
    
    df = pd.DataFrame(results_list)
    
    # 打印表格
    print(df[["Fold", "Top1_Accuracy", "Top5_Accuracy"]])
    
    # 计算平均值和标准差
    mean_acc = df["Top1_Accuracy"].mean()
    std_acc = df["Top1_Accuracy"].std()
    
    print("-" * 40)
    print(f"🏆 平均 Top-1 准确率: {mean_acc:.2%} (± {std_acc:.2%})")
    print("-" * 40)
    
    # 将结果保存到 CSV
    df.to_csv(f"{PROJECT_DIR}/kfold_summary.csv", index=False)
    print(f"💾 详细报告已保存至: {PROJECT_DIR}/kfold_summary.csv")