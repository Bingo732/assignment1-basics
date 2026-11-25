if __name__ == "__main__":
    from cs336_basics.train_together import trainTogther

    train_src = "/Users/ovo/本地资源/学习/CS336/作业1/assignment1-basics/my_result/ts_train_np.npy"
    valid_src = "/Users/ovo/本地资源/学习/CS336/作业1/assignment1-basics/my_result/ts_valid_np.npy"
    out_dir = "/Users/ovo/本地资源/学习/CS336/作业1/assignment1-basics/my_result/section_7"
    device = "mps"
    
    configs = [
        {"run": "ts_bs8", "dataset": "ts", "model": {}, "train": {"WARMUP_ITERS": 800, "BATCH_SIZE": 8, "STEPS": 20000}, "log": {"SAVE_INTERVAL": 10**9}},
        {"run": "ts_bs16", "dataset": "ts", "model": {}, "train": {"WARMUP_ITERS": 400, "BATCH_SIZE": 16, "STEPS": 10000}, "log": {"SAVE_INTERVAL": 10**9}},
        # {"run": "ts_bs32", "dataset": "ts", "model": {}, "train": {"BATCH_SIZE": 32, "STEPS": 5000}, "log": {}}, # 调 lr 的时候跑过一样的默认版，对应 lr1e-3
        {"run": "ts_bs64", "dataset": "ts", "model": {}, "train": {"WARMUP_ITERS": 100, "BATCH_SIZE": 64, "STEPS": 2500}, "log": {"SAVE_INTERVAL": 10**9}},
        {"run": "ts_bs128", "dataset": "ts", "model": {}, "train": {"WARMUP_ITERS": 50, "BATCH_SIZE": 128, "STEPS": 1250}, "log": {"SAVE_INTERVAL": 10**9, "EVAL_INTERVAL": 250}},
    ]

    for config in configs:
        trainTogther(train_src, valid_src, out_dir, device, config["run"], config["dataset"], config["model"], config["train"], config["log"])