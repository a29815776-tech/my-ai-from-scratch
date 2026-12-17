"""把本機的 .py 打包成 Kaggle 筆記本：python build_notebook.py（第一版），或加參數 v2、v3"""
import json
import sys
from pathlib import Path

here = Path(__file__).parent


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


cells = [code(f"%%writefile {n}\n" + (here / n).read_text(encoding="utf-8"))
         for n in ("model.py", "train.py", "chat.py", "prepare_data.py")]
big = next((v for v in sys.argv if v.startswith("v4")), None)
ver = None if big else next((v for v in ("v2", "v3") if v in sys.argv), None)
if big:
    # 第四版：91M 大模型從頭練。每段最多 H 小時；下一段把上一段的輸出加進 Input 就會從存檔接著練
    hours = float(next((a[1:] for a in sys.argv if a.startswith("h") and a[1:].replace(".", "").isdigit()), "9"))
    cells += [
        code("import glob, shutil, torch\n"
             "assert torch.cuda.is_available(), '沒有顯卡'\n"
             "found = glob.glob('/kaggle/input/**/pretrain.pt', recursive=True)\n"
             "if found:\n"
             "    shutil.copy(found[0], 'pretrain.pt'); print('接著上一段的存檔', found[0])\n"
             "else:\n"
             "    print('第一段：從頭開始')\n"
             "!pip install -q opencc"),
        code("!python prepare_data.py --big"),
        code(f"# 大模型預訓練：總共 58000 步，這一段最多 {hours} 小時\n"
             f"!python train.py --data pretrain.txt --size base --steps 58000 --batch 32 --accum 2 --lr 4e-4 "
             f"--save-every 500 --max-hours {hours} --out pretrain.pt"),
        code("!rm -f pretrain.txt"),
    ]
    name = f"my_ai_{big}_kaggle.ipynb"
elif ver:
    # 第二版之後：接著上一版的進度，讀新的維基條目，再學多輪對話
    # (維基步數, 維基時數上限, 對話步數, 對話時數上限)
    steps, hours, chat_steps, chat_hours = {"v2": (15000, 5, 8000, 2.5), "v3": (22000, 6, 12000, 3.5)}[ver]
    cells += [
        code("import glob, shutil, torch\n"
             "assert torch.cuda.is_available(), '沒有顯卡：右側 Accelerator 請選 GPU'\n"
             "found = glob.glob('/kaggle/input/**/pretrain.pt', recursive=True)\n"
             "assert found, '找不到上一版的 pretrain.pt：請把上一版筆記本的輸出加進 Input'\n"
             "shutil.copy(found[0], 'base.pt'); print('起點', found[0])\n"
             "!pip install -q opencc"),
        code(f"!python prepare_data.py --{ver}"),
        code(f"# 第一階段：再讀新的維基（最多 {hours} 小時）\n"
             f"!python train.py --data pretrain.txt --init base.pt --steps {steps} --batch 64 --lr 3e-4 "
             f"--save-every 500 --max-hours {hours} --out pretrain.pt"),
        code(f"# 第二階段：學多輪對話（最多 {chat_hours} 小時）\n"
             f"!python train.py --data chat.txt --init pretrain.pt --steps {chat_steps} --batch 64 --lr 1e-4 "
             f"--save-every 500 --max-hours {chat_hours} --out ckpt.pt"),
        code("import torch\nck = torch.load('ckpt.pt', map_location='cpu', weights_only=True)\n"
             "torch.save({k: ck[k] for k in ('model', 'vocab', 'cfg')}, 'model.pt')\n"
             "!rm pretrain.txt chat.txt base.pt"),
        code("!python chat.py 你好 台灣最高的山是哪一座 什麼是人工智慧 請介紹一下台北 怎麼煮白飯"),
    ]
    name = f"my_ai_{ver}_kaggle.ipynb"
else:
    name = "my_ai_kaggle.ipynb"
    cells += [
        code("import torch\nassert torch.cuda.is_available(), '沒有顯卡：右側 Accelerator 請選 GPU T4 x2'\n"
             "!pip install -q opencc"),
        code("!python prepare_data.py"),
        code("# 第一階段：學中文（最多 8 小時）\n"
             "!python train.py --data pretrain.txt --size small --steps 20000 --batch 64 --lr 6e-4 "
             "--save-every 500 --max-hours 8 --out pretrain.pt"),
        code("# 第二階段：學對話\n"
             "!python train.py --data chat.txt --init pretrain.pt --steps 6000 --batch 64 --lr 1e-4 "
             "--save-every 500 --max-hours 2 --out ckpt.pt"),
        code("import torch\nck = torch.load('ckpt.pt', map_location='cpu', weights_only=True)\n"
             "torch.save({k: ck[k] for k in ('model', 'vocab', 'cfg')}, 'model.pt')\n"
             "!rm pretrain.txt chat.txt"),
        code("!python chat.py 你好 台灣最高的山是哪一座 什麼是人工智慧 請介紹一下台北 怎麼煮白飯"),
    ]
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}}
out = here / name
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out.name, len(cells), "格")
