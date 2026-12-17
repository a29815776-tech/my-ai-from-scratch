"""訓練。資料是 UTF-8 純文字檔，一行一篇（對話寫成「問：…答：…」）。

python train.py --data data.txt --size tiny --steps 600
中斷後用同一個指令會從上次的存檔接著練。
"""
import argparse
import math
import os
import time
from collections import Counter

import numpy as np
import torch

from model import MyLM, SIZES

PAD_UNK, EOS = 0, 1


def build_vocab(path, max_vocab):
    count = Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            count.update(line.rstrip("\n"))
    must = list("問答：␤")  # 對話格式用字，一定要在字表裡
    rest = [c for c, _ in count.most_common(max_vocab) if c not in must]
    return ["<unk>", "\n"] + must + rest[:max_vocab - 2 - len(must)]


def encode_file(path, stoi):
    parts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            ids = [stoi.get(c, PAD_UNK) for c in line.rstrip("\n")]
            parts.append(np.array(ids + [EOS], dtype=np.uint16))
    return np.concatenate(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--size", default="tiny", choices=SIZES)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--out", default="ckpt.pt")
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--init", help="拿另一個存檔的權重和字表當起點（預訓練 → 對話訓練）")
    p.add_argument("--max-hours", type=float, default=0, help="超過就存檔收工，0 = 不限")
    a = p.parse_args()

    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.out, map_location="cpu", weights_only=True) if os.path.exists(a.out) else None
    base = ck or (torch.load(a.init, map_location="cpu", weights_only=True) if a.init else None)
    vocab = base["vocab"] if base else build_vocab(a.data, 8000)
    cfg = base["cfg"] if base else SIZES[a.size]
    data = encode_file(a.data, {c: i for i, c in enumerate(vocab)})
    block = cfg["block"]
    assert len(data) > block * 20, "資料太少"
    split = int(len(data) * 0.95)
    train, val = data[:split], data[split:]

    model = MyLM(len(vocab), **cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    start = 0
    if a.init and not ck:
        model.load_state_dict(base["model"])
    if ck:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start = ck["step"]
    n = sum(x.numel() for x in model.parameters())
    print(f"裝置={device} 參數={n / 1e6:.2f}M 字表={len(vocab)} 資料={len(data)} 字 起始步={start}")

    def batch(src):
        ix = np.random.randint(0, len(src) - block - 1, a.batch)
        x = np.stack([src[i:i + block] for i in ix]).astype(np.int64)
        y = np.stack([src[i + 1:i + 1 + block] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

    def save(step):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "vocab": vocab, "cfg": cfg, "step": step}, a.out + ".tmp")
        os.replace(a.out + ".tmp", a.out)

    warm = max(1, min(1000, a.steps // 10))
    t0 = time.time()
    for step in range(start, a.steps):
        frac = (step - warm) / max(1, a.steps - warm)
        lr = a.lr * (step + 1) / warm if step < warm else a.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            x, y = batch(train)
            with torch.autocast(device_type=device, enabled=amp):
                loss = model(x, y) / a.accum
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        done = step + 1
        if done % 100 == 0 or done == a.steps:
            model.eval()
            with torch.no_grad():
                v = np.mean([model(*batch(val)).item() for _ in range(10)])
            model.train()
            print(f"步 {done}/{a.steps} 訓練損失 {loss.item() * a.accum:.3f} 驗證損失 {v:.3f} "
                  f"已過 {time.time() - t0:.0f} 秒", flush=True)
        late = a.max_hours and time.time() - t0 > a.max_hours * 3600
        if done % a.save_every == 0 or done == a.steps or late:
            save(done)
        if late:
            print(f"到達時間上限，停在第 {done} 步")
            break


if __name__ == "__main__":
    main()
