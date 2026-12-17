"""速度與顯卡記憶體試跑：python bench.py [尺寸名稱]。用假資料量測，不需要資料集。"""
import sys
import time

import torch

from model import MyLM, SIZES

size = sys.argv[1] if len(sys.argv) > 1 else "base"
cfg = SIZES[size]
dev = "cuda"
print("GPU:", torch.cuda.get_device_name(0), "數量", torch.cuda.device_count())
m = MyLM(8000, **cfg).to(dev)
print(size, "參數 %.1fM" % (sum(p.numel() for p in m.parameters()) / 1e6))
opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
scaler = torch.amp.GradScaler()
for batch, accum in [(64, 1), (32, 2), (16, 4)]:
    try:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        for step in range(13):
            if step == 3:
                torch.cuda.synchronize(); t0 = time.time()
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                x = torch.randint(0, 8000, (batch, cfg["block"]), device=dev)
                with torch.autocast("cuda"):
                    loss = m(x, x)
                scaler.scale(loss / accum).backward()
            scaler.step(opt); scaler.update()
        torch.cuda.synchronize()
        sec = (time.time() - t0) / 10
        print(f"批次 {batch}x累積 {accum}（每步 {batch * accum * cfg['block']} 字）：每步 {sec:.2f} 秒，"
              f"記憶體 {torch.cuda.max_memory_allocated() / 2**30:.1f} GB，每小時 {3600 / sec:.0f} 步")
    except torch.cuda.OutOfMemoryError:
        print(f"批次 {batch}x累積 {accum}：顯卡記憶體不足")
        torch.cuda.empty_cache()
