if __name__ == "__main__":
    from cs336_basics.train_together import trainTogther

    train_src = "/Users/ovo/本地资源/学习/CS336/作业1/assignment1-basics/my_result/ts_train_np.npy"
    valid_src = "/Users/ovo/本地资源/学习/CS336/作业1/assignment1-basics/my_result/ts_valid_np.npy"
    out_dir = "/Users/ovo/本地资源/学习/CS336/作业1/assignment1-basics/my_result/section_7"
    device = "mps"
    
    configs = [
        {"run": "ts_lr3e-4", "dataset": "ts", "model": {}, "train": {"LR_MAX": 3e-4, "LR_MIN": 3e-5}, "log": {}},
        {"run": "ts_lr1e-3", "dataset": "ts", "model": {}, "train": {"LR_MAX": 1e-3, "LR_MIN": 1e-4}, "log": {}},
        {"run": "ts_lr3e-3", "dataset": "ts", "model": {}, "train": {"LR_MAX": 3e-3, "LR_MIN": 3e-4}, "log": {}},
        {"run": "ts_lr1e-2", "dataset": "ts", "model": {}, "train": {"LR_MAX": 1e-2, "LR_MIN": 1e-3}, "log": {"SAVE_INTERVAL": 10**9}},
        {"run": "ts_lr1e-1", "dataset": "ts", "model": {}, "train": {"LR_MAX": 1e-1, "LR_MIN": 1e-2}, "log": {"SAVE_INTERVAL": 10**9}},
        {"run": "ts_lr1e2", "dataset": "ts", "model": {}, "train": {"LR_MAX": 1e2, "LR_MIN": 1e1, "STEPS": 300}, "log": {"SAVE_INTERVAL": 10**9, "EVAL_INTERVAL": 25}},
    ]

    for config in configs:
        trainTogther(train_src, valid_src, out_dir, device, config["run"], config["dataset"], config["model"], config["train"], config["log"])