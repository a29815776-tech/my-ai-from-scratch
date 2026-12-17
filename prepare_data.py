"""在 Kaggle 上抓公開資料並整理成 train.py 吃的格式（一行一篇）。

pretrain.txt：中文維基百科（CC BY-SA），轉成台灣繁體
chat.txt：yentinglin/TaiwanChat（CC BY-NC，不可商用）
"""
from datasets import load_dataset
from opencc import OpenCC

WIKI_CHARS = 300_000_000
CHAT_ROWS = 300_000


def one_line(s):
    return s.strip().replace("\r", "").replace("\n", "␤")


def write_wiki(rows, path, limit, skip=0):
    """skip：跳過前面這麼多字（第二版讀第一版沒讀過的條目）"""
    cc, total, skipped = OpenCC("s2twp"), 0, 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            if len(row["text"]) < 200:
                continue
            if skipped < skip:
                skipped += len(row["title"]) + len(row["text"]) + 1
                continue
            line = one_line(cc.convert(f"{row['title']}\n{row['text']}"))
            f.write(line + "\n")
            total += len(line)
            if total >= limit:
                break
    print(f"{path}: {total} 字")


def write_chat(rows, path, limit):
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            m = row["messages"]
            if len(m) < 2 or m[0]["role"] != "user" or m[1]["role"] != "assistant":
                continue
            q, a = one_line(m[0]["content"]), one_line(m[1]["content"])
            if not q or not a or len(q) > 150 or len(a) > 300:
                continue
            f.write(f"問：{q}答：{a}\n")
            n += 1
            if n >= limit:
                break
    print(f"{path}: {n} 組對話")


def write_multi(rows, path, limit, max_chars=480):
    """多輪對話：一輪一行，對話之間空一行（模型看到兩個換行就知道換人了）"""
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            turns, used = [], 0
            m = row["messages"]
            for i in range(0, len(m) - 1, 2):
                if m[i]["role"] != "user" or m[i + 1]["role"] != "assistant":
                    break
                q, a = one_line(m[i]["content"]), one_line(m[i + 1]["content"])
                line = f"問：{q}答：{a}"
                if not q or not a or len(q) > 150 or len(a) > 400 or used + len(line) > max_chars:
                    break
                turns.append(line)
                used += len(line) + 1
            if not turns:
                continue
            f.write("\n".join(turns) + "\n\n")
            n += 1
            if n >= limit:
                break
    print(f"{path}: {n} 段對話")


ARGS = __import__("sys").argv
BIG_WIKI_CHARS = 900_000_000  # 大模型（第四版）：9 億字維基
ROUND = 3 if "--v3" in ARGS else 2 if "--v2" in ARGS else 1

if __name__ == "__main__" and "--big" in ARGS:
    write_wiki(load_dataset("wikimedia/wikipedia", "20231101.zh", split="train"), "pretrain.txt", BIG_WIKI_CHARS)
    if "--chat" in ARGS:
        write_multi(load_dataset("yentinglin/TaiwanChat", split="train").shuffle(seed=4), "chat.txt", 400_000)
elif __name__ == "__main__" and ROUND > 1:
    # 每一版跳過前面幾版讀過的條目
    write_wiki(load_dataset("wikimedia/wikipedia", "20231101.zh", split="train"), "pretrain.txt", WIKI_CHARS,
               skip=WIKI_CHARS * (ROUND - 1))
    chat = load_dataset("yentinglin/TaiwanChat", split="train").shuffle(seed=ROUND - 1)
    write_multi(chat, "chat.txt", 400_000)
elif __name__ == "__main__":
    write_wiki(load_dataset("wikimedia/wikipedia", "20231101.zh", split="train"), "pretrain.txt", WIKI_CHARS)
    chat = load_dataset("yentinglin/TaiwanChat", split="train").shuffle(seed=0)
    write_chat(chat, "chat.txt", CHAT_ROWS)
