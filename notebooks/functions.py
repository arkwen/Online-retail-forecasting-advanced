import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SERVICE_CODES = ["POST", "DOT", "M", "BANK CHARGES", "D", "S", "AMAZONFEE", "CRUK", "B", "C2", "PADS"]


# 1. Подготовка данных

def clean_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Очистка транзакций от отмен и некорректных строк."""
    df = df_raw.copy()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    df = df[
        (~df["InvoiceNo"].str.startswith("C"))
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
        & (~df["StockCode"].isin(SERVICE_CODES))
    ].copy()
    df["Date"] = df["InvoiceDate"].dt.normalize()
    df["Description"] = df["Description"].fillna("No description")
    return df


def build_daily_panel(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Агрегация Quantity по дням и товарам; дни без продаж заполняются нулями."""
    daily = df_clean.pivot_table(
        index="Date", columns="StockCode", values="Quantity", aggfunc="sum"
    )
    dates = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    panel = daily.reindex(dates).fillna(0.0).astype(float)
    panel.index.name = "Date"
    panel.columns.name = "StockCode"
    return panel


# 2. Временное разбиение и группы товаров

def temporal_split_panel(
    panel: pd.DataFrame, val_days: int = 28, test_days: int = 35
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Разделение панели по времени на обучающую, валидационную и тестовую выборки."""
    panel = panel.sort_index()
    train_end = len(panel) - val_days - test_days
    val_end = len(panel) - test_days
    if train_end <= 0:
        raise ValueError("Недостаточно наблюдений для временного разбиения.")
    return (
        panel.iloc[:train_end].copy(),
        panel.iloc[train_end:val_end].copy(),
        panel.iloc[val_end:].copy(),
    )


def filter_and_group_items(
    train_df: pd.DataFrame, min_nonzero_days: int = 15, min_total_qty: int = 30
) -> tuple[list[str], pd.DataFrame]:
    """Отбор товаров и определение групп регулярности по обучающей выборке."""
    stats = pd.DataFrame(index=train_df.columns)
    stats["Nonzero_days"] = (train_df > 0).sum()
    stats["Total_qty"] = train_df.sum()
    stats["Zero_share"] = (train_df == 0).mean()
    stats["Mean_qty"] = train_df.mean()
    stats["CV"] = train_df.std() / train_df.mean().replace(0, np.nan)

    stats = stats[
        (stats["Nonzero_days"] >= min_nonzero_days)
        & (stats["Total_qty"] >= min_total_qty)
    ].copy()
    stats["Group"] = pd.cut(
        stats["Zero_share"],
        bins=[-np.inf, 0.5, 0.8, np.inf],
        labels=["Regular", "Intermittent", "Sparse"],
        right=False,
    ).astype(str)
    stats.index.name = "StockCode"
    return stats.index.tolist(), stats


def summarize_groups(item_stats: pd.DataFrame) -> pd.DataFrame:
    """Краткая сводка характеристик товаров по группам."""
    result = item_stats.groupby("Group", observed=True).agg(
        Товаров=("Total_qty", "count"),
        Доля_нулей=("Zero_share", "mean"),
        Средний_спрос=("Mean_qty", "mean"),
        Средний_CV=("CV", "mean"),
    )
    result.index.name = "Группа спроса"
    return result


def plot_panel_distributions(train_df: pd.DataFrame, item_stats: pd.DataFrame) -> None:
    """Распределение спроса и активности товаров."""
    values = train_df.to_numpy().ravel()
    values = values[values > 0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(np.log1p(values), bins=40)
    axes[0].set_title("Положительный Quantity (log1p)")
    axes[1].hist(item_stats["Nonzero_days"], bins=25)
    axes[1].set_title("Число дней с продажами")
    axes[2].hist(item_stats["Zero_share"] * 100, bins=20)
    axes[2].set_title("Доля нулевых дней, %")
    for ax in axes:
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


def plot_sample_series(train_df: pd.DataFrame, item_stats: pd.DataFrame) -> None:
    """Примеры рядов из трёх групп регулярности."""
    groups = [g for g in ("Regular", "Intermittent", "Sparse") if (item_stats["Group"] == g).any()]
    fig, axes = plt.subplots(len(groups), 1, figsize=(13, 3 * len(groups)), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, group in zip(axes, groups):
        code = item_stats[item_stats["Group"] == group].sort_values("Total_qty", ascending=False).index[0]
        ax.plot(train_df.index, train_df[code], color="steelblue")
        ax.set_title(f"{group} | StockCode: {code} | Доля нулей: {item_stats.loc[code, 'Zero_share']:.1%}")
        ax.set_ylabel("Quantity")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Дата")
    plt.tight_layout()
    plt.show()


# 3. Rolling-origin и Seasonal-Naive

def get_rolling_origins(
    index: pd.DatetimeIndex,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    horizon: int = 14,
    step: int = 7,
) -> list[int]:
    """Позиции начала прогноза с полным горизонтом внутри выбранного периода."""
    start = index.get_loc(start_date)
    end = index.get_loc(end_date)
    origins = list(range(start, end - horizon + 2, step))
    if not origins:
        raise ValueError("В выбранном периоде нет точек с полным горизонтом прогноза.")
    return origins


def forecast_seasonal_naive_rolling(
    panel: pd.DataFrame,
    origins: list[int],
    horizon: int = 14,
    lookback_weeks: int = 12,
) -> pd.DataFrame:
    """P10/P50/P90 по последним значениям того же дня недели."""
    values = panel.to_numpy(dtype=float)
    records = []
    lookback = lookback_weeks * 7

    for origin in origins:
        history_start = max(0, origin - lookback)
        history = values[history_start:origin]
        for h in range(horizon):
            target_pos = origin + h
            offset = (target_pos - history_start) % 7
            same_weekday = history[offset::7]
            q10, q50, q90 = np.quantile(same_weekday, [0.1, 0.5, 0.9], axis=0)

            for i, code in enumerate(panel.columns):
                records.append({
                    "origin_date": panel.index[origin - 1],
                    "date": panel.index[target_pos],
                    "StockCode": code,
                    "y_true": values[target_pos, i],
                    "P10": q10[i],
                    "P50": q50[i],
                    "P90": q90[i],
                })

    return pd.DataFrame(records)


# 4. DeepAR из GluonTS

def build_gluonts_dataset(panel: pd.DataFrame, end_pos: int):
    """Преобразование панели в формат GluonTS."""
    from gluonts.dataset.common import ListDataset

    start = pd.Period(panel.index[0], freq="D")
    data = [
        {
            "start": start,
            "target": panel[code].iloc[:end_pos].to_numpy(dtype=np.float32),
            "feat_static_cat": np.array([i], dtype=np.int64),
        }
        for i, code in enumerate(panel.columns)
    ]
    return ListDataset(data, freq="D")


def build_deepar_estimator(num_items: int, context_length: int, params: dict):
    """DeepAR с Negative Binomial и статическим признаком товара."""
    from gluonts.torch.model.deepar import DeepAREstimator

    return DeepAREstimator(
        freq=params["freq"],
        prediction_length=params["prediction_length"],
        context_length=context_length,
        num_layers=params["num_layers"],
        hidden_size=params["hidden_size"],
        dropout_rate=params["dropout_rate"],
        lr=params["lr"],
        num_feat_static_cat=1,
        cardinality=[num_items],
        embedding_dimension=params["embedding_dimension"],
        distr_output=params["distr_output"],
        scaling=True,
        num_parallel_samples=params["num_parallel_samples"],
        batch_size=params["batch_size"],
        num_batches_per_epoch=params["num_batches_per_epoch"],
        trainer_kwargs=params["trainer_kwargs"],
    )


def predict_deepar_rolling(
    predictor, panel: pd.DataFrame, origins: list[int], horizon: int = 14, num_samples: int = 100
) -> pd.DataFrame:
    """Прогноз на каждой точке отсечения; квантили считаются по траекториям DeepAR."""
    records = []

    for origin in origins:
        history = build_gluonts_dataset(panel, origin)
        forecasts = list(predictor.predict(history, num_samples=num_samples))
        actual = panel.iloc[origin:origin + horizon].to_numpy(dtype=float)

        for i, (code, forecast) in enumerate(zip(panel.columns, forecasts)):
            q10, q50, q90 = np.quantile(forecast.samples, [0.1, 0.5, 0.9], axis=0)
            for h in range(horizon):
                records.append({
                    "origin_date": panel.index[origin - 1],
                    "date": panel.index[origin + h],
                    "StockCode": code,
                    "y_true": actual[h, i],
                    "P10": q10[h],
                    "P50": q50[h],
                    "P90": q90[h],
                })

    return pd.DataFrame(records)


def train_and_tune_deepar(
    panel: pd.DataFrame,
    train_end: int,
    refit_end: int,
    val_origins: list[int],
    params: dict,
) -> tuple[object, int, pd.DataFrame, pd.DataFrame]:
    """Выбор длины контекста по валидационной выборке и обучение на обучающей и валидационной выборках."""
    train_dataset = build_gluonts_dataset(panel, train_end)
    results = []
    best_score = np.inf
    best_context = None
    best_val_preds = None

    for context_length in params["context_length_candidates"]:
        estimator = build_deepar_estimator(panel.shape[1], context_length, params)
        predictor = estimator.train(train_dataset)
        val_preds = predict_deepar_rolling(
            predictor, panel, val_origins, params["prediction_length"], params["num_samples"]
        )
        metrics = calculate_probabilistic_metrics(val_preds)
        score = np.mean([metrics["Pinball P10"], metrics["Pinball P50"], metrics["Pinball P90"]])
        results.append({"Длина контекста": context_length, "Средний Pinball Loss": score})

        if score < best_score:
            best_score = score
            best_context = context_length
            best_val_preds = val_preds

    refit_dataset = build_gluonts_dataset(panel, refit_end)
    final_estimator = build_deepar_estimator(panel.shape[1], best_context, params)
    final_predictor = final_estimator.train(refit_dataset)

    return final_predictor, best_context, pd.DataFrame(results), best_val_preds


# 5. Метрики качества

def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    error = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.mean(np.maximum(q * error, (q - 1) * error)))


def calculate_probabilistic_metrics(pred_df: pd.DataFrame) -> dict:
    """MAE, Pinball Loss, Coverage и ширина интервала."""
    y = pred_df["y_true"].to_numpy(dtype=float)
    p10 = pred_df["P10"].to_numpy(dtype=float)
    p50 = pred_df["P50"].to_numpy(dtype=float)
    p90 = pred_df["P90"].to_numpy(dtype=float)
    return {
        "MAE (P50)": np.mean(np.abs(y - p50)),
        "Pinball P10": pinball_loss(y, p10, 0.1),
        "Pinball P50": pinball_loss(y, p50, 0.5),
        "Pinball P90": pinball_loss(y, p90, 0.9),
        "Покрытие P10-P90 (%)": np.mean((y >= p10) & (y <= p90)) * 100,
        "Ширина P10-P90": np.mean(p90 - p10),
    }


def evaluate_models_by_group(preds_dict: dict, item_stats: pd.DataFrame) -> pd.DataFrame:
    """Общая таблица метрик и сравнение по группам товаров."""
    rows = []
    for model_name, preds in preds_dict.items():
        rows.append({"Группа": "Все товары", "Модель": model_name, **calculate_probabilistic_metrics(preds)})
        preds = preds.copy()
        preds["Group"] = preds["StockCode"].map(item_stats["Group"])
        for group in ("Regular", "Intermittent", "Sparse"):
            part = preds[preds["Group"] == group]
            if not part.empty:
                rows.append({"Группа": group, "Модель": model_name, **calculate_probabilistic_metrics(part)})
    return pd.DataFrame(rows)


# 6. Графики прогнозов

def plot_probabilistic_forecasts(
    panel: pd.DataFrame,
    deepar_preds: pd.DataFrame,
    base_preds: pd.DataFrame,
    item_stats: pd.DataFrame,
    origin_date: pd.Timestamp,
    history_days: int = 42,
) -> None:
    """Примеры прогнозов для товаров с разной регулярностью спроса."""
    groups = [g for g in ("Regular", "Intermittent", "Sparse") if (item_stats["Group"] == g).any()]
    fig, axes = plt.subplots(len(groups), 1, figsize=(13, 3.5 * len(groups)))
    axes = np.atleast_1d(axes)

    for ax, group in zip(axes, groups):
        code = item_stats[item_stats["Group"] == group].sort_values("Total_qty", ascending=False).index[0]
        nn = deepar_preds[(deepar_preds["StockCode"] == code) & (deepar_preds["origin_date"] == origin_date)]
        base = base_preds[(base_preds["StockCode"] == code) & (base_preds["origin_date"] == origin_date)]
        history = panel.loc[:origin_date, code].tail(history_days)

        ax.plot(history.index, history, color="gray", label="История")
        ax.plot(nn["date"], nn["y_true"], color="black", marker="o", label="Факт")
        ax.plot(nn["date"], nn["P50"], "--", color="steelblue", label="DeepAR P50")
        ax.fill_between(nn["date"], nn["P10"], nn["P90"], color="steelblue", alpha=0.2, label="DeepAR P10-P90")
        ax.plot(base["date"], base["P50"], ":", color="darkorange", label="Baseline P50")
        ax.fill_between(base["date"], base["P10"], base["P90"], color="darkorange", alpha=0.15, label="Baseline P10-P90")
        ax.axvline(origin_date, color="black", linestyle=":", alpha=0.5)
        ax.set_title(f"{group} | StockCode: {code}")
        ax.set_ylabel("Quantity")
        ax.legend(ncol=3, fontsize=8)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Дата")
    plt.tight_layout()
    plt.show()
