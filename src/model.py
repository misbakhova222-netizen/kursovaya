import torch, torch.nn as nn

CAT_ORDER = ["Store", "DayOfWeek", "StoreType", "Assortment", "StateHoliday", "Month"]
CAT_CARD = {"DayOfWeek": 7, "StoreType": 4, "Assortment": 3, "StateHoliday": 4, "Month": 12}


class MLP(nn.Module):
    """MLP с эмбеддингами категориальных признаков. Вход: cat [B,6] int64, num [B,n] float32. Выход: log1p(Sales) [B]."""

    def __init__(self, n_stores, n_num, emb, hidden, dropout=0.2, batchnorm=True, y_mean=0.0):
        super().__init__()
        card = dict(CAT_CARD, Store=n_stores)
        self.embs = nn.ModuleList([nn.Embedding(card[c], emb[c]) for c in CAT_ORDER])
        d = sum(emb[c] for c in CAT_ORDER) + n_num
        layers = []
        for h in hidden:
            layers += [nn.Linear(d, h)] + ([nn.BatchNorm1d(h)] if batchnorm else []) + [nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(d, 1)
        nn.init.constant_(self.out.bias, y_mean)  # стартуем со среднего log-продаж -> быстрее сходится

    def forward(self, cat, num):
        x = torch.cat([e(cat[:, i]) for i, e in enumerate(self.embs)] + [num], 1)
        return self.out(self.body(x)).squeeze(-1)
