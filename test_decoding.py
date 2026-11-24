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
    model_src = "/Users/ovo/本地资源/学习/CS336/作业1/assignment1-basics/my_result/ckpt_0020000.pt"
    loadCheckPoint(model_src, model, AdamW(model.parameters()))

    vocab_src = "/Users/ovo/本地资源/学习/CS336/作业1/assignment1-basics/my_result/TinyStoriesV2-GPT4-train_vocab.json"
    merges_src = "/Users/ovo/本地资源/学习/CS336/作业1/assignment1-basics/my_result/TinyStoriesV2-GPT4-train_merges.txt"
    tokenizer = Tokenizer.from_files(vocab_src, merges_src, ["<|endoftext|>"])

    test_str = ["Tom is a cute boy.", "Lucy likes play video games.", "Jack often play with his dog."]

    for text in test_str:
        print(f"----input: {text}")
        prompt = tokenizer.encode(text)
        # result_tokens = decoding(model, prompt, 300, 0, 1, tokenizer._bytes_to_id[b"<|endoftext|>"], 256)
        # result_tokens = decoding(model, prompt, 300, 0.8, 1, tokenizer._bytes_to_id[b"<|endoftext|>"], 256)
        result_tokens = decoding(model, prompt, 300, 0.8, 0.9, tokenizer._bytes_to_id[b"<|endoftext|>"], 256)
        print(f"----output_length: {len(result_tokens)}")
        result_str = tokenizer.decode(result_tokens)
        print(f"----output: {result_str}\n\n")
