"""Параметры эксперимента и гиперпараметры DeepAR."""

HORIZON = 14
VALIDATION_DAYS = 28
TEST_DAYS = 35
ROLLING_STEP = 7

BASELINE_LOOKBACK_WEEKS = 12

MIN_NONZERO_DAYS = 15
MIN_TOTAL_QUANTITY = 30

RANDOM_SEED = 42
DISTRIBUTION = "NegativeBinomial"

MODEL_CONFIG = {
    "freq": "D",
    "prediction_length": HORIZON,
    "context_length_candidates": [28, 56],
    "num_layers": 2,
    "hidden_size": 40,
    "dropout_rate": 0.1,
    "lr": 1e-3,
    "embedding_dimension": [8],
    "num_parallel_samples": 100,
    "batch_size": 128,
    "num_batches_per_epoch": 30,
    "num_samples": 100,
    "trainer_kwargs": {
        "max_epochs": 20,
        "accelerator": "auto",
        "logger": False,
        "enable_progress_bar": False,
        "enable_model_summary": False,
    },
}
