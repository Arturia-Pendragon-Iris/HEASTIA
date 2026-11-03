import json
import os

import blosc
import numpy as np
import pandas as pd


def load_npz(path):
    z = np.load(path, allow_pickle=True)
    if "shape" in z.files:
        dtype = np.dtype(z["dtype"].item()) if "dtype" in z.files else np.int16
        arr = np.frombuffer(blosc.decompress(z["data"]), dtype=dtype).reshape(z["shape"])
    else:
        arr = z["data"]
    meta = {}
    if "metadata" in z.files:
        m = z["metadata"].item()
        meta = json.loads(m) if isinstance(m, (str, bytes, bytearray)) else (m or {})
    return arr, meta


def load_optional(path):
    if isinstance(path, str) and os.path.exists(path):
        return load_npz(path)[0]
    return None


def read_table(path):
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.round(4).tolist()
    if isinstance(o, np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def finite(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and np.isfinite(v)
