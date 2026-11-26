from typing import IO, BinaryIO
import os
import torch
import numpy as np
import time
import csv

from cs336_basics.transformer_lm import TransformerLM
from cs336_basics.AdamW import AdamW
from cs336_basics.data_loading import dataLoading
from cs336_basics.cross_entropy import crossEntropy
from cs336_basics.gradient_clipping import gradientClipping
from cs336_basics.lr import lrCosineSchedule
from cs336_basics.checkpoint import saveCheckPoint

def trainTogther(
    train_src: str | os.PathLike,
    valid_src: str | os.PathLike,
    out_dir: str | os.PathLike,
    device: str | None = "cpu",
    run_name: str = "run",
    dataset: str = "unknown",
    model_parameter: dict = {},
    train_parameter: dict = {},
    log_parameter: dict = {},
    model_class: type[torch.nn.Module] = TransformerLM
):
    # 模型超参
    vocab_size = 10000 if model_parameter.get("vocab_size") is None else model_parameter.get("vocab_size")
    context_length = 256 if model_parameter.get("context_length") is None else model_parameter.get("context_length")
    d_model = 512 if model_parameter.get("d_model") is None else model_parameter.get("d_model")
    num_layers = 4 if model_parameter.get("num_layers") is None else model_parameter.get("num_layers")
    num_heads = 16 if model_parameter.get("num_heads") is None else model_parameter.get("num_heads")
    d_ff = 1344 if model_parameter.get("d_ff") is None else model_parameter.get("d_ff")
    rope_theta = model_parameter.get("rope_theta", 10000)

    # 训练超参
    BATCH_SIZE = 32 if train_parameter.get("BATCH_SIZE") is None else train_parameter.get("BATCH_SIZE")
    STEPS = 5000 if train_parameter.get("STEPS") is None else train_parameter.get("STEPS")
    LR_MAX = 1e-3 if train_parameter.get("LR_MAX") is None else train_parameter.get("LR_MAX")
    LR_MIN = 1e-4 if train_parameter.get("LR_MIN") is None else train_parameter.get("LR_MIN")
    WARMUP_ITERS = 200 if train_parameter.get("WARMUP_ITERS") is None else train_parameter.get("WARMUP_ITERS")
    COSINE_CYCLE_ITERS = STEPS if train_parameter.get("COSINE_CYCLE_ITERS") is None else train_parameter.get("COSINE_CYCLE_ITERS")
    MAX_L2_NORM = 1.0 if train_parameter.get("MAX_L2_NORM") is None else train_parameter.get("MAX_L2_NORM")
    WEIGHT_DECAY = 0.01 if train_parameter.get("WEIGHT_DECAY") is None else train_parameter.get("WEIGHT_DECAY")
    BETAS = (0.9, 0.999) if train_parameter.get("BETAS") is None else train_parameter.get("BETAS")
    EPS = 1e-8 if train_parameter.get("EPS") is None else train_parameter.get("EPS")

    # 打印参数
    LOG_INTERVAL = 500 if log_parameter.get("LOG_INTERVAL") is None else log_parameter.get("LOG_INTERVAL")
    EVAL_INTERVAL = 500 if log_parameter.get("EVAL_INTERVAL") is None else log_parameter.get("EVAL_INTERVAL")
    SAVE_INTERVAL = 5000 if log_parameter.get("SAVE_INTERVAL") is None else log_parameter.get("SAVE_INTERVAL")
    EVAL_BATCHES = 100 if log_parameter.get("EVAL_BATCHES") is None else log_parameter.get("EVAL_BATCHES")

    model = model_class(vocab_size=vocab_size, context_length=context_length, d_model=d_model, num_layers=num_layers, num_heads=num_heads, d_ff=d_ff, rope_theta=rope_theta, device=device)
    opt = AdamW(params=model.parameters(), lr=LR_MAX, weight_decay=WEIGHT_DECAY, betas=BETAS, eps=EPS)

    train_data = np.load(train_src, mmap_mode="r")
    valid_data = np.load(valid_src, mmap_mode="r")

    x, y = dataLoading(train_data, BATCH_SIZE, context_length, device)
    logits = model(x)
    loss = crossEntropy(logits.view(-1, vocab_size), y.view(-1))
    valid_x, valid_y = dataLoading(valid_data, EVAL_BATCHES, context_length, device)

    print("------- init -------")
    print("train tokens:", len(train_data))
    print("params:", sum(p.numel() for p in model.parameters()))
    print("logits:", logits.shape, "loss:", loss.item())
    print("init model parameter: ", f"vocab_size: {vocab_size}, context_length: {context_length}, d_model: {d_model}, num_layers: {num_layers}, num_heads: {num_heads}, d_ff: {d_ff}, rope_theta: {rope_theta}")
    print("init train parameter: ", f"BATCH_SIZE: {BATCH_SIZE}, STEPS: {STEPS}, LR_MAX: {LR_MAX}, LR_MIN: {LR_MIN}, WARMUP_ITERS: {WARMUP_ITERS}, COSINE_CYCLE_ITERS: {COSINE_CYCLE_ITERS}, MAX_L2_NORM: {MAX_L2_NORM}, WEIGHT_DECAY: {WEIGHT_DECAY}, BETAS: {BETAS}, EPS: {EPS}")

    print("------- start -------")
    start_time = time.time()
    csv_path = os.path.join(out_dir, "log_" + run_name + ".csv")
    is_new = not os.path.exists(csv_path)
    fields = ["run", "step", "elapsed_s", "lr", "loss", "grad_norm", "eval_loss", "lr_max", "lr_min", "warmup_iters", "batch_size", "steps", "weight_decay", "dataset"]
    with open(csv_path, "a", newline="", buffering=1) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if is_new: writer.writeheader()
        for it in range(STEPS):
            x, y = dataLoading(train_data, BATCH_SIZE, context_length, device)
            opt.zero_grad()
            logits = model(x)
            loss = crossEntropy(logits.view(-1, vocab_size), y.view(-1))
            loss.backward()
            grad_norm = gradientClipping(model.parameters(), MAX_L2_NORM)
            lr = lrCosineSchedule(it, LR_MAX, LR_MIN, WARMUP_ITERS, COSINE_CYCLE_ITERS)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.step()

            if (it + 1) % LOG_INTERVAL == 0:
                print("step: ", it + 1, ", loss:", loss.item(), ", lr:", lr)

            with torch.no_grad():
                if (it + 1) % EVAL_INTERVAL == 0:
                    eval_logits = model(valid_x)
                    eval_loss = crossEntropy(eval_logits.view(-1, vocab_size), valid_y.view(-1))
                    print("step: ", it + 1, " eval_loss: ", eval_loss.item())

                if (it + 1) % SAVE_INTERVAL == 0:
                    saveCheckPoint(model, opt, it + 1, os.path.join(out_dir, f"ckpt_{run_name}_{it+1:07d}.pt"))
            writer.writerow({"run": run_name,
                             "step": it + 1,
                             "elapsed_s": time.time() - start_time,
                             "lr": lr,
                             "loss": loss.item(),
                             "grad_norm": grad_norm.item(),
                             "eval_loss": eval_loss.item() if (it + 1) % EVAL_INTERVAL == 0 else None,
                             "lr_max": LR_MAX,
                             "lr_min": LR_MIN,
                             "warmup_iters": WARMUP_ITERS,
                             "batch_size": BATCH_SIZE,
                             "steps": STEPS,
                             "weight_decay": WEIGHT_DECAY,
                             "dataset": dataset})
        
    print(f"{STEPS} steps cost time: {time.time() - start_time}")