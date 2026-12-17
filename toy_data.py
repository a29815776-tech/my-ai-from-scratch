"""產生玩具資料，只用來確認訓練流程能跑，不是正式資料。"""
import random

random.seed(0)
with open("toy.txt", "w", encoding="utf-8") as f:
    for _ in range(20000):
        a, b = random.randint(0, 9), random.randint(0, 9)
        f.write(f"問：{a}加{b}等於多少答：{a}加{b}等於{a + b}。\n")
