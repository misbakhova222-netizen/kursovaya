"""Архитектура N-BEATS с внешними признаками (общая для обучения, экспорта в ONNX и сервиса)."""
import torch, torch.nn as nn

L = 56
CATS = ["Store", "DayOfWeek", "StoreType", "Assortment", "StateHoliday", "Month"]
CARD = dict(DayOfWeek=7, StoreType=4, Assortment=3, StateHoliday=4, Month=12)
EXTRA = ["promo_m7", "promo_m14", "promo_next", "promo_prev", "store_uplift"]


class Block(nn.Module):
    def __init__(s, din, h, drop):
        super().__init__()
        s.fc = nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, h), nn.ReLU())
        s.back, s.fore = nn.Linear(h, 3 * L), nn.Linear(h, 1)
    def forward(s, x): h = s.fc(x); return s.back(h), s.fore(h)


class NBeatsX(nn.Module):
    """Стек блоков N-BEATS: каждый блок по окну истории + контексту строит backcast (вычитается из остатка) и forecast (суммируется)."""
    def __init__(s, n_stores, n_ex, emb, blocks=3, h=256, drop=0.1):
        super().__init__()
        s.emb = nn.ModuleList([nn.Embedding(n_stores if c == "Store" else CARD[c], emb[c]) for c in CATS])
        de = sum(emb[c] for c in CATS)
        s.blocks = nn.ModuleList([Block(3 * L + de + n_ex, h, drop) for _ in range(blocks)])
    def forward(s, c, seq, ex):
        ctx = torch.cat([m(c[:, i]) for i, m in enumerate(s.emb)] + [ex], 1); res, out = seq, 0
        for b in s.blocks:
            bk, fo = b(torch.cat([res, ctx], 1)); res = res - bk; out = out + fo
        return out.squeeze(-1)
