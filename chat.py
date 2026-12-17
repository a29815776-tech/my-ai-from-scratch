"""跟自己訓練的模型對話。python chat.py（或 python chat.py "一加一等於多少"）"""
import os
import sys

import torch

from model import MyLM

REP = 1.15  # 重複懲罰：1 = 不處理，越大越不重複


def load():
    """回傳 ask(問題) -> 回答。有 model.pt（正式模型）就用它，否則用 ckpt.pt。"""
    path = "model.pt" if os.path.exists("model.pt") else "ckpt.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    vocab = ck["vocab"]
    stoi = {c: i for i, c in enumerate(vocab)}
    model = MyLM(len(vocab), **ck["cfg"]).eval()
    model.load_state_dict(ck["model"])
    # 玩具模型用 0；正式模型用 0.7 比較不會一直重複
    temp = 0.7 if len(vocab) > 100 else 0

    def enc(s):
        return [stoi.get(c, 0) for c in s.replace("\n", "␤")]

    def ask(q, history=()):
        """history：前面幾輪 (問, 答)；太長時只留最近的"""
        ids = enc(f"問：{q}答：")
        for hq, ha in reversed(history):
            turn = enc(f"問：{hq}答：{ha}") + [1]
            if len(ids) + len(turn) > model.block - 300:
                break
            ids = turn + ids
        out = model.generate([1, 1] + ids, 300, eos=1, temperature=temp, rep=REP)
        return "".join(vocab[i] for i in out).replace("␤", "\n")

    return ask


if __name__ == "__main__":
    ask = load()
    if len(sys.argv) > 1:
        for q in sys.argv[1:]:
            print(f"問：{q}\n答：{ask(q)}")
    else:
        print("輸入問題，直接按 Enter 離開")
        while q := input("你：").strip():
            print("AI：" + ask(q))
