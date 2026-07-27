import subprocess
import time

# 定义要遍历的异构率 missing_modailty_rate 列表
missing_modailty_rates = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]

for missing_modailty_rate in missing_modailty_rates:
    print(f" 当前进度: 正在执行模态缺失率 = {missing_modailty_rate} 的实验")

    cmd = [
        "python", "train_fed_prism.py",
        "--dataset", "hateful_memes",
        "--sample_rate", "0.1",
        "--learning_rate", "0.05",
        "--num_epochs", "200",
        "--fed_alg", "fed_prism",
        "--hid_size", "64",
        "--en_missing_modality",
        # "--en_att",
        # "--att_name", "fuse_base",
        "--alpha", "1.0",
        "--missing_modailty_rate", str(missing_modailty_rate),
    ]

    start_time = time.time()

    try:
        # 执行命令，输出会实时打印到终端
        subprocess.run(cmd, check=True)

        elapsed_time = time.time() - start_time
        print(f"成功: missing_modailty_rate = {missing_modailty_rate} 实验执行完毕！耗时: {elapsed_time / 60:.2f} 分钟。")

    except subprocess.CalledProcessError as e:
        print(f"失败: missing_modailty_rate = {missing_modailty_rate} 的实验在执行时发生错误。")
        print(f"错误码: {e.returncode}")
        # 如果某个实验失败，你可以选择继续下一个，或者用 break 终止整个脚本
        break

print("\n 实验已全部执行完成！")