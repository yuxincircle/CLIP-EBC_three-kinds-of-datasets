import os
import sys

# 设置环境变量
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"  # 使用两个T4 GPU
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 解决OpenMP库冲突问题

# 自动检测项目根目录
try:
    # 在脚本模式下运行
    current_dir = os.path.abspath(os.path.dirname(__file__))
except NameError:
    # 在Jupyter Notebook中运行
    current_dir = os.getcwd()
project_root = current_dir

# 确保checkpoints目录存在
checkpoints_dir = os.path.join(project_root, "checkpoints")
os.makedirs(checkpoints_dir, exist_ok=True)

# 构建训练命令
cmd = [
    "python", "trainer.py",
    "--model", "clip_resnet50",
    "--input_size", "224",
    "--reduction", "8",
    "--truncation", "4",
    "--anchor_points", "average",
    "--prompt_type", "word",
    #"--dataset", "cell",
    # "--dataset", "crowd",
    "--dataset", "apple",
    "--batch_size", "4",
    "--num_crops", "2",
    "--count_loss", "dmcount",
    # "--amp",
    "--total_epochs", "20",  # 修改为50轮
    "--eval_start", "1",  # 从第1轮开始评估
    "--eval_freq", "1",  # 更频繁评估
    "--save_freq", "10",  # 更频繁保存
    "--warmup_lr", "1e-3"
]

# 执行命令
print("开始训练Cell数据集...")
print(f"执行命令: {' '.join(cmd)}")
print(f"项目根目录: {project_root}")
print(f"Checkpoints目录: {checkpoints_dir}")

# 在当前目录执行命令
os.system(' '.join(cmd))
