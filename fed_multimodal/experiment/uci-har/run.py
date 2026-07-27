import subprocess
import time

# 定义要遍历的异构率 alpha 列表
alphas = [0.3]

for alpha in alphas:
    print(f" 当前进度: 正在执行异构率 (alpha) = {alpha} 的实验")

    cmd = [
        "python", "train_fed_prism.py",
        "--dataset", "uci-har",
        "--sample_rate", "0.1",
        "--learning_rate", "0.05",
        "--num_epochs", "200",
        "--fed_alg", "fed_prism",
        "--hid_size", "128",
        "--en_missing_modality",
        "--missing_modailty_rate", "0.5",
        "--alpha", str(alpha)  # 变量需要转为字符串
    ]

    start_time = time.time()

    try:
        # 执行命令，输出会实时打印到终端
        subprocess.run(cmd, check=True)

        elapsed_time = time.time() - start_time
        print(f"成功: alpha = {alpha} 实验执行完毕！耗时: {elapsed_time / 60:.2f} 分钟。")

    except subprocess.CalledProcessError as e:
        print(f"失败: alpha = {alpha} 的实验在执行时发生错误。")
        print(f"错误码: {e.returncode}")
        # 如果某个实验失败，你可以选择继续下一个，或者用 break 终止整个脚本
        break

print("\n 实验已全部执行完成！")
