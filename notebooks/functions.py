import random
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

SERVICE_CODES = [
    "POST",
    "DOT",
    "M",
    "BANK CHARGES",
    "D",
    "S",
    "AMAZONFEE",
    "CRUK",
    "B",
    "C2",
    "PADS",
]


def set_seed(seed: int = 42) -> None:
    """Фиксация генераторов случайных чисел для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Подготовка данных и построение панели дневного спроса
# ---------------------------------------------------------------------------

def clean_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Базовая очистка транзакций Online Retail:
    - удаление отмен (InvoiceNo начинается с 'C');
    - фильтрация Quantity > 0 и UnitPrice > 0;
    - удаление служебных кодов (доставка, комиссии и т.п.).
    """
    df = df_raw.copy()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    mask = (
        (~df["InvoiceNo"].str.startswith("C"))
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
        & (~df["StockCode"].isin(SERVICE_CODES))
    )

    df_clean = df.loc[mask].copy()
    df_clean["Date"] = df_clean["InvoiceDate"].dt.normalize()
    df_clean["Description"] = df_clean["Description"].fillna("No description")
    return df_clean


def build_daily_panel(df_clean: pd.DataFrame) -> pd.DataFrame:
    """
    Формирование панели дневных рядов спроса:
    индекс — календарная дата (freq='D'), столбцы — StockCode,
    значения — суммарный Quantity, пропущенные дни заполнены нулями.
    """
    daily = (
        df_clean.groupby(["Date", "StockCode"], as_index=False)["Quantity"]
        .sum()
        .pivot(index="Date", columns="StockCode", values="Quantity")
    )
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    panel = daily.reindex(full_idx).fillna(0.0).astype(float)
    panel.index.name = "Date"
    return panel


# ---------------------------------------------------------------------------
# 2. Временное разбиение, отбор товаров и классификация рядов (по train)
# ---------------------------------------------------------------------------

def temporal_split_panel(
    panel: pd.DataFrame,
    val_days: int = 28,
    test_days: int = 35,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Строгое временное разбиение панели на train, validation и test."""
    panel = panel.sort_index()
    n = len(panel)
    train_end = n - val_days - test_days
    val_end = n - test_days

    train_df = panel.iloc[:train_end].copy()
    val_df = panel.iloc[train_end:val_end].copy()
    test_df = panel.iloc[val_end:].copy()
    return train_df, val_df, test_df


def filter_and_group_items(
    train_df: pd.DataFrame,
    min_nonzero_days: int = 15,
    min_total_qty: int = 30,
) -> tuple[list[str], pd.DataFrame]:
    """
    Отбор товаров и разбиение на группы регулярности спроса строго по train:
    - Regular: доля нулевых дней < 50%;
    - Intermittent: доля нулевых дней 50%–80%;
    - Sparse: доля нулевых дней >= 80%.
    """
    nonzero_days = (train_df > 0).sum(axis=0)
    total_qty = train_df.sum(axis=0)
    zero_share = (train_df == 0).mean(axis=0)
    mean_qty = train_df.mean(axis=0)
    std_qty = train_df.std(axis=0)

    stats = pd.DataFrame({
        "Nonzero_days": nonzero_days,
        "Zero_share": zero_share,
        "Total_qty": total_qty,
        "Mean_qty": mean_qty,
        "Std_qty": std_qty,
        "CV": np.where(mean_qty > 0, std_qty / mean_qty, np.nan),
    })

    keep_mask = (stats["Nonzero_days"] >= min_nonzero_days) & (stats["Total_qty"] >= min_total_qty)
    stats = stats.loc[keep_mask].copy()

    def _assign_group(z: float) -> str:
        if z < 0.50:
            return "Regular"
        if z < 0.80:
            return "Intermittent"
        return "Sparse"

    stats["Group"] = stats["Zero_share"].map(_assign_group)
    stats.index.name = "StockCode"
    return list(stats.index), stats


def summarize_groups(item_stats: pd.DataFrame) -> pd.DataFrame:
    """Сводная таблица характеристик товаров по группам регулярности спроса."""
    order = ["Regular", "Intermittent", "Sparse"]
    return (
        item_stats.groupby("Group")
        .agg(
            Товаров=("Total_qty", "count"),
            Доля_нулей_сред=("Zero_share", lambda s: round(s.mean() * 100, 1)),
            Средний_спрос=("Mean_qty", lambda s: round(s.mean(), 2)),
            Медианный_спрос=("Mean_qty", lambda s: round(s.median(), 2)),
            Средний_CV=("CV", lambda s: round(s.mean(), 2)),
        )
        .reindex([g for g in order if g in item_stats["Group"].unique()])
    )


# ---------------------------------------------------------------------------
# 3. Вероятностный Seasonal-Naive Baseline (недельная сезонность)
# ---------------------------------------------------------------------------

def get_rolling_origins(
    full_index: pd.DatetimeIndex,
    eval_start_date: pd.Timestamp,
    eval_end_date: pd.Timestamp,
    horizon: int = 14,
    step: int = 7,
) -> list[int]:
    """Индексы точек отсечения (origin) для rolling-origin оценки без утечек."""
    start_pos = int(full_index.get_loc(eval_start_date))
    end_pos = int(full_index.get_loc(eval_end_date))
    return list(range(start_pos, end_pos - horizon + 2, step))


def forecast_seasonal_naive_rolling(
    panel: pd.DataFrame,
    origins: list[int],
    horizon: int = 14,
    season_period: int = 7,
    lookback_weeks: int = 12,
) -> pd.DataFrame:
    """
    Вероятностный seasonal-naive baseline с недельной сезонностью:
    для каждого дня недели берутся эмпирические квантили P10, P50, P90
    за последние lookback_weeks недель строго до origin.
    """
    values = panel.to_numpy(dtype=float)
    dates = panel.index
    items = list(panel.columns)
    lookback_days = lookback_weeks * season_period
    records = []

    for origin in origins:
        origin_date = dates[origin]
        hist_start = max(0, origin - lookback_days)
        hist_vals = values[hist_start:origin, :]

        for h in range(horizon):
            target_pos = origin + h
            target_date = dates[target_pos]
            rem = (origin + h - hist_start) % season_period
            dow_slice = hist_vals[rem::season_period, :]
            if len(dow_slice) == 0:
                dow_slice = hist_vals[-1:, :]

            qs = np.quantile(dow_slice, (0.1, 0.5, 0.9), axis=0)
            y_true = values[target_pos, :]

            for i, code in enumerate(items):
                records.append({
                    "origin_date": origin_date,
                    "date": target_date,
                    "StockCode": code,
                    "y_true": float(y_true[i]),
                    "P10": float(max(0.0, qs[0, i])),
                    "P50": float(max(0.0, qs[1, i])),
                    "P90": float(max(0.0, qs[2, i])),
                })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 4. Глобальная нейросетевая модель (Global Quantile GRU)
# ---------------------------------------------------------------------------

def build_calendar_features(dates: pd.DatetimeIndex) -> np.ndarray:
    """Календарные признаки: sin/cos дня недели, дня месяца и флаг выходного."""
    dow = dates.dayofweek.to_numpy(dtype=float)
    dom = dates.day.to_numpy(dtype=float)
    is_weekend = (dow >= 5).astype(float)

    feats = np.stack([
        np.sin(2.0 * np.pi * dow / 7.0),
        np.cos(2.0 * np.pi * dow / 7.0),
        np.sin(2.0 * np.pi * dom / 31.0),
        np.cos(2.0 * np.pi * dom / 31.0),
        is_weekend,
    ], axis=1)
    return feats.astype(np.float32)


class DemandWindowDataset(Dataset):
    """Скользящие окна (context -> horizon) по всем товарам для глобальной модели."""

    def __init__(
        self,
        values: np.ndarray,
        cal_feats: np.ndarray,
        context_length: int = 56,
        horizon: int = 14,
        stride: int = 3,
    ):
        self.values = values.astype(np.float32)
        self.cal_feats = cal_feats.astype(np.float32)
        self.context_length = context_length
        self.horizon = horizon

        t_len, n_items = values.shape
        self.samples = [
            (t, item_id)
            for t in range(context_length, t_len - horizon + 1, stride)
            for item_id in range(n_items)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        t, item_id = self.samples[idx]
        ctx = self.values[t - self.context_length : t, item_id]
        fut = self.values[t : t + self.horizon, item_id]

        scale = float(max(np.mean(ctx), 1.0))
        ctx_scaled = np.log1p(ctx / scale).astype(np.float32)
        fut_scaled = np.log1p(fut / scale).astype(np.float32)
        nonzero_flag = (ctx > 0).astype(np.float32)

        x_seq = np.concatenate(
            [ctx_scaled[:, None], nonzero_flag[:, None], self.cal_feats[t - self.context_length : t]],
            axis=1,
        )
        log_scale = np.float32(np.log1p(scale))
        return (
            torch.from_numpy(x_seq),
            torch.tensor(item_id, dtype=torch.long),
            torch.tensor(log_scale, dtype=torch.float32),
            torch.from_numpy(fut_scaled),
        )


class GlobalQuantileGRU(nn.Module):
    """
    Глобальная нейросеть для вероятностного прогноза спроса:
    - общий GRU-энкодер для всех товаров;
    - обучаемые эмбеддинги StockCode + логарифм масштаба окна;
    - прямая многогоризонтная голова для P10, P50, P90 (с гарантией P10 <= P50 <= P90).
    """

    def __init__(
        self,
        num_items: int,
        input_dim: int = 7,
        emb_dim: int = 16,
        hidden_size: int = 64,
        num_layers: int = 2,
        horizon: int = 14,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.horizon = horizon
        self.item_emb = nn.Embedding(num_items, emb_dim)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size + emb_dim + 1, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon * 3),
        )

    def forward(self, x_seq: torch.Tensor, item_id: torch.Tensor, log_scale: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(x_seq)
        h_last = h_n[-1]
        emb = self.item_emb(item_id)
        feat = torch.cat([h_last, emb, log_scale.unsqueeze(-1)], dim=-1)
        raw = self.head(feat).view(-1, self.horizon, 3)

        q50 = raw[:, :, 1]
        q10 = q50 - F.softplus(raw[:, :, 0])
        q90 = q50 + F.softplus(raw[:, :, 2])
        return torch.stack([q10, q50, q90], dim=-1)


def pinball_loss_torch(
    preds: torch.Tensor,
    target: torch.Tensor,
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
) -> torch.Tensor:
    """Средний Pinball Loss по заданным квантилям."""
    losses = []
    for i, q in enumerate(quantiles):
        err = target - preds[:, :, i]
        losses.append(torch.maximum(q * err, (q - 1.0) * err).mean())
    return sum(losses) / len(losses)


@torch.no_grad()
def predict_global_nn_rolling(
    model: nn.Module,
    panel: pd.DataFrame,
    origins: list[int],
    context_length: int = 56,
    horizon: int = 14,
    device: torch.device = torch.device("cpu"),
) -> pd.DataFrame:
    """Rolling-origin прогноз глобальной нейросети на заданных точках origin."""
    model.eval()
    values = panel.to_numpy(dtype=np.float32)
    cal_feats = build_calendar_features(panel.index)
    dates = panel.index
    items = list(panel.columns)
    n_items = len(items)
    records = []

    for origin in origins:
        origin_date = dates[origin]
        ctx_all = values[origin - context_length : origin, :]
        scales = np.maximum(ctx_all.mean(axis=0), 1.0).astype(np.float32)

        ctx_scaled = np.log1p(ctx_all / scales[None, :])
        nonzero_flag = (ctx_all > 0).astype(np.float32)
        cal_win = cal_feats[origin - context_length : origin]

        x_list = [
            np.concatenate([ctx_scaled[:, i : i + 1], nonzero_flag[:, i : i + 1], cal_win], axis=1)
            for i in range(n_items)
        ]
        x_batch = torch.from_numpy(np.stack(x_list, axis=0)).to(device)
        item_ids = torch.arange(n_items, dtype=torch.long, device=device)
        log_scales = torch.from_numpy(np.log1p(scales)).to(device)

        preds_scaled = model(x_batch, item_ids, log_scales).cpu().numpy()
        preds = np.maximum(0.0, scales[:, None, None] * np.expm1(np.clip(preds_scaled, -5.0, 10.0)))

        y_true_block = values[origin : origin + horizon, :]
        for h in range(horizon):
            target_date = dates[origin + h]
            for i, code in enumerate(items):
                records.append({
                    "origin_date": origin_date,
                    "date": target_date,
                    "StockCode": code,
                    "y_true": float(y_true_block[h, i]),
                    "P10": float(preds[i, h, 0]),
                    "P50": float(preds[i, h, 1]),
                    "P90": float(preds[i, h, 2]),
                })

    return pd.DataFrame(records)


def train_and_tune_global_nn(
    panel_filtered: pd.DataFrame,
    train_end_pos: int,
    val_origins: list[int],
    context_length: int = 56,
    horizon: int = 14,
    batch_size: int = 256,
    max_epochs: int = 25,
    patience: int = 5,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> tuple[GlobalQuantileGRU, dict, pd.DataFrame]:
    """
    Обучение и подбор гиперпараметров (hidden_size, lr) по validation
    с early stopping по среднему Pinball Loss на validation.
    """
    tuning_grid = [
        {"hidden_size": 64, "lr": 1e-3},
        {"hidden_size": 128, "lr": 1e-3},
        {"hidden_size": 128, "lr": 5e-4},
    ]

    train_vals = panel_filtered.iloc[:train_end_pos].to_numpy(dtype=np.float32)
    train_cal = build_calendar_features(panel_filtered.index[:train_end_pos])

    dataset = DemandWindowDataset(
        values=train_vals,
        cal_feats=train_cal,
        context_length=context_length,
        horizon=horizon,
        stride=3,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    best_model = None
    best_params = None
    best_val_pinball = float("inf")
    tuning_rows = []

    for params in tuning_grid:
        set_seed(seed)
        model = GlobalQuantileGRU(
            num_items=panel_filtered.shape[1],
            hidden_size=params["hidden_size"],
            horizon=horizon,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=1e-4)

        best_epoch_loss = float("inf")
        best_state = None
        no_improve = 0
        last_epoch = 0

        for epoch in range(1, max_epochs + 1):
            last_epoch = epoch
            model.train()
            for x_b, id_b, sc_b, y_b in loader:
                x_b, id_b, sc_b, y_b = x_b.to(device), id_b.to(device), sc_b.to(device), y_b.to(device)
                optimizer.zero_grad()
                out = model(x_b, id_b, sc_b)
                loss = pinball_loss_torch(out, y_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            val_preds = predict_global_nn_rolling(
                model=model,
                panel=panel_filtered,
                origins=val_origins,
                context_length=context_length,
                horizon=horizon,
                device=device,
            )
            val_m = calculate_probabilistic_metrics(val_preds)
            val_mean_pinball = float(np.mean([val_m["Pinball P10"], val_m["Pinball P50"], val_m["Pinball P90"]]))

            if val_mean_pinball < best_epoch_loss - 1e-4:
                best_epoch_loss = val_mean_pinball
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        model.load_state_dict(best_state)
        tuning_rows.append({
            "hidden_size": params["hidden_size"],
            "lr": params["lr"],
            "Val Mean Pinball": round(best_epoch_loss, 4),
            "Epochs": last_epoch,
        })

        if best_epoch_loss < best_val_pinball:
            best_val_pinball = best_epoch_loss
            best_model = model
            best_params = params

    tuning_df = pd.DataFrame(tuning_rows).sort_values("Val Mean Pinball").reset_index(drop=True)
    return best_model, best_params, tuning_df


# ---------------------------------------------------------------------------
# 5. Метрики вероятностного прогноза
# ---------------------------------------------------------------------------

def pinball_loss_np(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Pinball loss для заданного квантиля q."""
    err = y_true - y_pred
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def calculate_probabilistic_metrics(pred_df: pd.DataFrame) -> dict:
    """Расчёт MAE (P50), Pinball Loss (P10/P50/P90), Coverage и ширины интервала P10–P90."""
    y = pred_df["y_true"].to_numpy(dtype=float)
    p10 = pred_df["P10"].to_numpy(dtype=float)
    p50 = pred_df["P50"].to_numpy(dtype=float)
    p90 = pred_df["P90"].to_numpy(dtype=float)

    return {
        "MAE (P50)": round(float(np.mean(np.abs(y - p50))), 3),
        "Pinball P10": round(pinball_loss_np(y, p10, 0.1), 3),
        "Pinball P50": round(pinball_loss_np(y, p50, 0.5), 3),
        "Pinball P90": round(pinball_loss_np(y, p90, 0.9), 3),
        "Coverage P10–P90 (%)": round(float(np.mean((y >= p10) & (y <= p90)) * 100.0), 2),
        "Ширина P10–P90": round(float(np.mean(p90 - p10)), 3),
    }


def evaluate_models_by_group(
    preds_dict: dict[str, pd.DataFrame],
    item_stats: pd.DataFrame,
) -> pd.DataFrame:
    """Единая таблица сравнения моделей (общие метрики + разбивка по группам товаров)."""
    group_map = item_stats["Group"].to_dict()
    rows = []

    for model_name, df in preds_dict.items():
        rows.append({"Группа": "All", "Модель": model_name, **calculate_probabilistic_metrics(df)})

        df_g = df.copy()
        df_g["Group"] = df_g["StockCode"].map(group_map)
        for grp in ["Regular", "Intermittent", "Sparse"]:
            sub = df_g.loc[df_g["Group"] == grp]
            if len(sub) > 0:
                rows.append({"Группа": grp, "Модель": model_name, **calculate_probabilistic_metrics(sub)})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. Визуализация
# ---------------------------------------------------------------------------

def plot_sample_series(
    train_df: pd.DataFrame,
    item_stats: pd.DataFrame,
    groups: tuple[str, ...] = ("Regular", "Intermittent", "Sparse"),
) -> None:
    """Примеры дневных рядов спроса из разных групп регулярности (на train)."""
    fig, axes = plt.subplots(len(groups), 1, figsize=(14, 3.4 * len(groups)), sharex=True)
    if len(groups) == 1:
        axes = [axes]

    for ax, grp in zip(axes, groups):
        candidates = item_stats.loc[item_stats["Group"] == grp].sort_values("Total_qty", ascending=False)
        code = candidates.index[min(2, len(candidates) - 1)]
        s = train_df[code]
        z_share = item_stats.loc[code, "Zero_share"] * 100

        ax.plot(s.index, s.values, color="steelblue", linewidth=1.4)
        ax.set_title(f"Группа: {grp} | StockCode: {code} | Доля нулей: {z_share:.1f}% | Средний спрос: {s.mean():.2f}")
        ax.set_ylabel("Quantity")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Дата")
    plt.tight_layout()
    plt.show()


def plot_probabilistic_forecasts(
    panel: pd.DataFrame,
    nn_preds: pd.DataFrame,
    base_preds: pd.DataFrame,
    item_stats: pd.DataFrame,
    origin_date: pd.Timestamp,
    tail_history: int = 42,
) -> None:
    """
    Графики вероятностных прогнозов (история, факт, P50 и интервал P10–P90)
    для представителей каждой группы регулярности на выбранной точке origin.
    """
    groups = ["Regular", "Intermittent", "Sparse"]
    fig, axes = plt.subplots(len(groups), 1, figsize=(14, 4.0 * len(groups)), sharex=False)

    for ax, grp in zip(axes, groups):
        candidates = item_stats.loc[item_stats["Group"] == grp].sort_values("Total_qty", ascending=False)
        code = candidates.index[min(1, len(candidates) - 1)]

        nn_sub = nn_preds[(nn_preds["StockCode"] == code) & (nn_preds["origin_date"] == origin_date)].sort_values("date")
        bs_sub = base_preds[(base_preds["StockCode"] == code) & (base_preds["origin_date"] == origin_date)].sort_values("date")

        origin_pos = int(panel.index.get_loc(origin_date))
        hist = panel[code].iloc[max(0, origin_pos - tail_history) : origin_pos]

        ax.plot(hist.index, hist.values, color="silver", linewidth=1.8, label="История (факт)")
        ax.plot(nn_sub["date"], nn_sub["y_true"], color="black", linewidth=2.2, marker="o", markersize=4, label="Test (факт)")

        ax.plot(nn_sub["date"], nn_sub["P50"], color="steelblue", linestyle="--", linewidth=2.0, label="Global GRU P50")
        ax.fill_between(nn_sub["date"], nn_sub["P10"], nn_sub["P90"], color="steelblue", alpha=0.22, label="Global GRU P10–P90")

        ax.plot(bs_sub["date"], bs_sub["P50"], color="darkorange", linestyle=":", linewidth=1.8, label="Seasonal-Naive P50")
        ax.fill_between(bs_sub["date"], bs_sub["P10"], bs_sub["P90"], color="darkorange", alpha=0.14, label="Seasonal-Naive P10–P90")

        ax.axvline(origin_date, color="black", linestyle=":", alpha=0.5)
        ax.set_title(f"Группа: {grp} | StockCode: {code} | Origin: {origin_date.date()}")
        ax.set_ylabel("Quantity")
        ax.legend(loc="upper left", ncol=3, fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Дата")
    plt.tight_layout()
    plt.show()