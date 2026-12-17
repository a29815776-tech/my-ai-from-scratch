# my-ai: a small Chinese language model trained from scratch

A compact, readable decoder-only Transformer language model written and trained from scratch in PyTorch (no pretrained weights), built by a student as a learning project and for use in a self-hosted assistant.

- **Architecture** (`model.py`, ~100 lines): decoder-only Transformer with RoPE, RMSNorm and SwiGLU. Sizes: `tiny` (CPU sanity check), `small` (~30M), `base` (~91M).
- **Training** (`train.py`): character-level vocabulary, resumable checkpoints, runs on free Kaggle T4 GPUs.
- **Data** (`prepare_data.py`): Chinese Wikipedia (CC BY-SA, converted to Traditional Chinese) for pretraining, TaiwanChat (CC BY-NC) for chat tuning. Data is downloaded at training time and not included here.
- **Notebooks** (`build_notebook.py`): generates chained Kaggle notebooks so a long run can be split across the weekly GPU quota.
- **Eval** (`eval.py`, `eval_result_v*.txt`): a 15-prompt qualitative check. Honest result: style gets smoother between versions, but facts and arithmetic are still often wrong.

```
python toy_data.py                       # tiny demo corpus
python train.py --data toy.txt --size tiny --steps 600
python chat.py
```

Status: v1-v3 (small) trained; v4 (base, 91M) in training. Contributions and issues welcome.
