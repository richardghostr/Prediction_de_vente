"""Bound native numeric-library threads before importing pandas or model backends."""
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


def configure_numeric_threads() -> int:
    raw = os.environ.get("HORIZON_NUMERIC_THREADS", "1")
    try:
        count = int(raw)
    except ValueError as exc:
        raise RuntimeError("HORIZON_NUMERIC_THREADS must be an integer between 1 and 64") from exc
    if not 1 <= count <= 64:
        raise RuntimeError("HORIZON_NUMERIC_THREADS must be between 1 and 64")
    value = str(count)
    for name in _THREAD_ENV_VARS:
        os.environ[name] = value
    return count


configure_numeric_threads()
