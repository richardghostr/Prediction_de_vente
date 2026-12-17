"""Bound native numeric-library threads before importing pandas or model backends."""
from dataclasses import dataclass
import os


_THREAD_ENV_VARS = (
    "BLIS_NUM_THREADS",
    "LIGHTGBM_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TBB_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@dataclass(frozen=True)
class TrainingSettings:
    persistent_queue: bool
    max_workers: int
    max_queue_length: int
    numeric_threads: int
    queue_history_limit: int
    job_history_limit: int
    job_timeout_seconds: int
    max_log_bytes: int


def _bounded_int(name: str, default: str, minimum: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} must be between {minimum} and {maximum}")
    return value


def configure_numeric_threads() -> int:
    count = _bounded_int("HORIZON_NUMERIC_THREADS", "1", 1, 64)
    value = str(count)
    for name in _THREAD_ENV_VARS:
        os.environ[name] = value
    return count


def training_settings() -> TrainingSettings:
    persistent_value = os.environ.get("HORIZON_PERSISTENT_QUEUE", "0")
    if persistent_value not in ("0", "1"):
        raise RuntimeError("HORIZON_PERSISTENT_QUEUE must be 0 or 1")
    return TrainingSettings(
        persistent_queue=persistent_value == "1",
        max_workers=_bounded_int("HORIZON_MAX_WORKERS", "2", 1, 64),
        max_queue_length=_bounded_int("HORIZON_MAX_QUEUE_LENGTH", "100", 1, 10000),
        numeric_threads=_bounded_int("HORIZON_NUMERIC_THREADS", "1", 1, 64),
        queue_history_limit=_bounded_int("HORIZON_QUEUE_HISTORY_LIMIT", "5000", 100, 100000),
        job_history_limit=_bounded_int("HORIZON_JOB_HISTORY_LIMIT", "100", 1, 10000),
        job_timeout_seconds=_bounded_int("HORIZON_JOB_TIMEOUT_SECONDS", "0", 0, 31536000),
        max_log_bytes=_bounded_int("HORIZON_MAX_LOG_BYTES", "2097152", 65536, 104857600),
    )


configure_numeric_threads()
