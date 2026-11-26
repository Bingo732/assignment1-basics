import torch
from cs336_basics.transformer_lm import TransformerLM
from cs336_basics.softmax import softmax

def decoding(
    model: TransformerLM,
    prompt: list[int],
    max_gen_tokens: int,
    temperature: float,
    top_p: float,
    endoftext_id: int,
    window_size: int = 256
) -> list[int]:
    assert len(prompt) > 0, "输入 prompt 长度为零"
    assert temperature >= 0, "温度需要非负"
    tokens = list(prompt)
    with torch.no_grad():
        for i in range(max_gen_tokens):
            if len(tokens) >= window_size: # 改成滑动窗口
                tokens_avail = tokens[len(tokens) - window_size:]
            else: tokens_avail = tokens
            logits = model(torch.tensor(tokens_avail, device=next(model.parameters()).device).unsqueeze(0))[0,-1,:]
            
            if temperature == 0:
                new_token_id = torch.argmax(logits, dim=-1).item()
            else:
                p = softmax(logits / temperature, dim=-1)
                if top_p < 1:
                    sorted_p, idx = torch.sort(p, descending=True)
                    cum = torch.cumsum(sorted_p, dim=-1)
                    mask = (cum - sorted_p) < top_p
                    q = torch.zeros_like(p)
                    q[idx] = sorted_p * mask
                    p = q / q.sum()
                new_token_id = torch.multinomial(p, num_samples=1).item()

            if new_token_id == endoftext_id:
                break
            else:
                tokens.append(new_token_id)
    return tokens[len(prompt):]