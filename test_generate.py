if __name__ == "__main__":
    from cs336_basics.transformer_lm import TransformerLM
    from cs336_basics.AdamW import AdamW
    from cs336_basics.checkpoint import loadCheckPoint
    from cs336_basics.tokenizer import Tokenizer
    from cs336_basics.decoding import decoding


    device = "mps"

    # 模型超参
    vocab_size = 10000
    context_length = 256
    d_model = 512
    num_layers = 4
    num_heads = 16
    d_ff = 1344
    rope_theta = 10000.0

    model = TransformerLM(vocab_size=vocab_size, context_length=context_length, d_model=d_model, num_layers=num_layers, num_heads=num_heads, d_ff=d_ff, rope_theta=rope_theta, device=device)
    model_src = "my_result/section_7/ckpt_ts_lr1e-3_0005000.pt"
    loadCheckPoint(model_src, model, AdamW(model.parameters()))

    vocab_src = "my_result/TinyStoriesV2-GPT4-train_vocab.json"
    merges_src = "my_result/TinyStoriesV2-GPT4-train_merges.txt"
    tokenizer = Tokenizer.from_files(vocab_src, merges_src, ["<|endoftext|>"])

    test_str = "Once"
    generate_tokens = 300
    test_configs = [
        {"temperature": 0, "top_p": 1},
        {"temperature": 0.8, "top_p": 1},
        {"temperature": 0.8, "top_p": 0.9},
        {"temperature": 1.5, "top_p": 1},
    ]

    for config in test_configs:
        print(f"------with temperature: {config["temperature"]}, top_p: {config["top_p"]}")
        print(f"---input: {test_str}")
        prompt = tokenizer.encode(test_str)
        print(f"---prompt: {prompt}")
        result_tokens = decoding(model, prompt, generate_tokens, config["temperature"], config["top_p"], tokenizer._bytes_to_id[b"<|endoftext|>"])
        print(f"---out put tokens: {len(result_tokens)}")
        print(f"---result: {tokenizer.decode(result_tokens)}")

    test = ["toplay", "nearthe", "the big, red ball", "thebig"]
    for s in test:
        enc = tokenizer.encode(s)
        dec = tokenizer.decode(enc)
        print(f"origin: {s}, encode: {enc}, decode: {dec}")
    print(f"\"to play\": {tokenizer.encode("to play")}, \"toplay\": {tokenizer.encode("toplay")}")