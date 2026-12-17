"""固定考題，比較不同版本的模型：python eval.py（結果也寫進 eval_result.txt）"""
import torch

from chat import load

QUESTIONS = [
    # 打招呼
    "你好", "你是誰？", "謝謝你的幫忙",
    # 常識
    "台灣最高的山是哪一座？", "日本的首都是哪裡？", "水在幾度會沸騰？", "一年有幾個月？",
    # 解釋
    "什麼是人工智慧？", "為什麼天空是藍色的？",
    # 寫作與建議
    "請介紹一下台北", "怎麼煮白飯？", "寫一句生日祝福", "睡不著怎麼辦？",
    # 算數與推理（小模型通常很差）
    "3加5等於多少？", "小明有5顆蘋果，吃掉2顆，還剩幾顆？",
]

torch.manual_seed(0)  # 固定亂數，兩次結果才能比
ask = load()
with open("eval_result.txt", "w", encoding="utf-8") as f:
    for q in QUESTIONS:
        line = f"問：{q}\n答：{ask(q)}\n"
        print(line)
        f.write(line + "\n")
