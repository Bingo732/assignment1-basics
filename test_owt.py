if __name__ == "__main__":
    from cs336_basics.train_together import trainTogther
    from cs336_basics.transformer_lm import TransformerLM

    train_src = "my_result/owt_train_np.npy"
    valid_src = "my_result/owt_valid_np.npy"
    out_dir = "my_result/section_7"
    device = "mps"

    configs = [
        {"run": "owt_long_54k", "dataset": "owt", "model": {"vocab_size": 32000}, "train": {"STEPS": 54000}, "log": {}, "model_class": TransformerLM},
    ]

    for config in configs:
        trainTogther(train_src, valid_src, out_dir, device, config["run"], config["dataset"], config["model"], config["train"], config["log"], config["model_class"])