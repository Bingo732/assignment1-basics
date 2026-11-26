if __name__ == "__main__":
    from cs336_basics.transformer_lm import TransformerLM, TransformerLM_ablate_rmsnorm
    from cs336_basics.AdamW import AdamW
    from cs336_basics.data_loading import dataLoading
    import numpy as np

    device = "mps"

    # 模型超参
    vocab_size = 10000 
    context_length = 256 
    d_model = 512 
    num_layers = 4 
    num_heads = 16 
    d_ff = 1344 
    rope_theta = 10000

    # 训练超参
    BATCH_SIZE = 32
    STEPS = 5000
    LR_MAX = 1e-3
    LR_MIN = 1e-4
    WARMUP_ITERS = 200
    COSINE_CYCLE_ITERS = STEPS
    MAX_L2_NORM = 1.0
    WEIGHT_DECAY = 0.01
    BETAS = (0.9, 0.999)
    EPS = 1e-8

    model_normal = TransformerLM(vocab_size=vocab_size, context_length=context_length, d_model=d_model, num_layers=num_layers, num_heads=num_heads, d_ff=d_ff, rope_theta=rope_theta, device=device)
    model_rmsnorm = TransformerLM_ablate_rmsnorm(vocab_size=vocab_size, context_length=context_length, d_model=d_model, num_layers=num_layers, num_heads=num_heads, d_ff=d_ff, rope_theta=rope_theta, device=device)
    opt_normal = AdamW(params=model_normal.parameters(), lr=LR_MAX, weight_decay=WEIGHT_DECAY, betas=BETAS, eps=EPS)
    opt_rmsnorm = AdamW(params=model_rmsnorm.parameters(), lr=LR_MAX, weight_decay=WEIGHT_DECAY, betas=BETAS, eps=EPS)

    train_src = "my_result/ts_train_np.npy"
    valid_src = "my_result/ts_valid_np.npy"
    train_data = np.load(train_src, mmap_mode="r")
    valid_data = np.load(valid_src, mmap_mode="r")

    x_origin, y_origin = dataLoading(train_data, BATCH_SIZE, context_length, device)
    models = {"model_normal": model_normal, "model_rmsnorm": model_rmsnorm}
    for model_name, model in models.items():
        print(f"now at model: {model_name}")
        x = model.token_embeddings(x_origin)
        x_mean = x.norm(dim=-1).flatten().mean().item()
        x_median = x.norm(dim=-1).flatten().cpu().median().item()
        x_max = x.norm(dim=-1).flatten().max().item()
        print(f"emb - mean: {x_mean}, median: {x_median}, max: {x_max}")
        for i, layer in enumerate(model.layers, 1):
            prev = x
            x = layer(x)
            prev_mean = prev.norm(dim=-1).flatten().mean().item()
            x_mean = x.norm(dim=-1).flatten().mean().item()
            x_median = x.norm(dim=-1).flatten().cpu().median().item()
            x_max = x.norm(dim=-1).flatten().max().item()
            print(f"layer {i}: x - mean: {x_mean}, median: {x_median}, max: {x_max}")
            print(f"layer {i}: prev - mean: {prev_mean}, scaled: {x_mean / prev_mean}, r: {(x - prev).norm(dim=-1).flatten().mean().item()/ prev_mean}\n")