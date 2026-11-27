if __name__ == "__main__":
    import numpy as np
    src = "my_result/owt_train_np.npy"
    data = np.load(src, mmap_mode="r")
    freq = np.bincount(data[:200000000], weights=None, minlength=32000)
    p = freq / freq.sum()
    mask = freq > 0
    choose = p[mask]
    H = -(np.log(choose) * choose).sum()
    print(f"freq.sum(): {freq.sum()}, len(freq): {len(freq)}, np.count_nonzero(freq): {np.count_nonzero(freq)}, H: {H}")