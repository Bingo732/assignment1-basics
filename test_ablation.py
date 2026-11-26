if __name__ == "__main__":
    from cs336_basics.train_together import trainTogther
    from cs336_basics.transformer_lm import TransformerLM, TransformerLM_ablate_rmsnorm, TransformerLM_ablate_postnorm, TransformerLM_ablate_silu

    train_src = "my_result/ts_train_np.npy"
    valid_src = "my_result/ts_valid_np.npy"
    out_dir = "my_result/section_7"
    device = "mps"
    
    configs = [
        {"run": "ts_ablate_rmsnorm_lr1e-3", "dataset": "ts", "model": {}, "train": {}, "log": {}, "model_class": TransformerLM_ablate_rmsnorm},
        {"run": "ts_ablate_rmsnorm_lr1e-4", "dataset": "ts", "model": {}, "train": {"LR_MAX": 1e-4, "LR_MIN": 1e-5}, "log": {}, "model_class": TransformerLM_ablate_rmsnorm},
        {"run": "ts_ablate_pos_emb", "dataset": "ts", "model": {"rope_theta": None}, "train": {}, "log": {}, "model_class": TransformerLM},
        {"run": "ts_ablate_postnorm", "dataset": "ts", "model": {}, "train": {}, "log": {}, "model_class": TransformerLM_ablate_postnorm},
        {"run": "ts_ablate_silu", "dataset": "ts", "model": {"d_ff": 2048}, "train": {}, "log": {}, "model_class": TransformerLM_ablate_silu},
    ]

    for config in configs:
        trainTogther(train_src, valid_src, out_dir, device, config["run"], config["dataset"], config["model"], config["train"], config["log"], config["model_class"])