"""從零寫的小型語言模型（RoPE + RMSNorm + SwiGLU），不使用任何預訓練權重。"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# 模型大小：tiny 用來在 CPU 上驗證，small 給免費 GPU 正式訓練
SIZES = {
    "tiny": dict(dim=128, layers=4, heads=4, block=128),
    "small": dict(dim=512, layers=8, heads=8, block=512),
    "base": dict(dim=768, layers=12, heads=12, block=512),  # 約 9,100 萬參數（第四版起）
}


def rope(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = RMSNorm(dim), RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        hidden = (dim * 8 // 3 + 63) // 64 * 64
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x, cos, sin):
        b, t, c = x.shape
        q, k, v = (self.qkv(self.n1(x))
                   .view(b, t, 3, self.heads, c // self.heads)
                   .permute(2, 0, 3, 1, 4))
        y = F.scaled_dot_product_attention(rope(q, cos, sin), rope(k, cos, sin), v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, c))
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class MyLM(nn.Module):
    def __init__(self, vocab, dim, layers, heads, block):
        super().__init__()
        self.block = block
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.emb.weight
        self.apply(self._init)
        half = dim // heads // 2
        freq = 1.0 / (10000 ** (torch.arange(half).float() / half))
        ang = torch.outer(torch.arange(block).float(), freq)
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        t = idx.shape[1]
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x, self.cos[:t], self.sin[:t])
        logits = self.head(self.norm(x))
        if targets is None:
            return logits
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten())

    @torch.no_grad()
    def generate(self, ids, max_new, eos, temperature=0.7, top_k=40, rep=1.0):
        """rep > 1：最近說過的字降低機率，減少一直繞圈"""
        out = list(ids)
        for _ in range(max_new):
            x = torch.tensor([out[-self.block:]], device=self.cos.device)
            logits = self(x)[0, -1]
            if rep != 1.0 and len(out) > len(ids):
                seen = torch.tensor(sorted(set(out[len(ids):][-64:])), device=logits.device)
                v = logits[seen]
                logits[seen] = torch.where(v > 0, v / rep, v * rep)
            if temperature <= 0:
                nxt = int(logits.argmax())
            else:
                v, i = torch.topk(logits / temperature, min(top_k, logits.numel()))
                nxt = int(i[torch.multinomial(F.softmax(v, -1), 1)])
            if nxt == eos:
                break
            out.append(nxt)
        return out[len(ids):]
