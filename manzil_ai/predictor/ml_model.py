"""Загрузка обученной модели один раз при первом запросе."""
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "ml" / "model.joblib"


@lru_cache(maxsize=1)
def load():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def predict(data: dict):
    bundle = load()
    row = dict(data)
    row["place"] = f"{data['city']} | {data['district']}"   # как в ml/train.py
    row["first_floor"] = int(data["floor"] == 1)
    for k in ("lat", "lng"):            # точки нет -> NaN, модель это умеет
        row[k] = float("nan") if data.get(k) is None else float(data[k])
    value = float(bundle["model"].predict(pd.DataFrame([row]))[0])
    # новая модель предсказывает цену 1 м², старая — цену квартиры
    price = value * data["area"] if bundle.get("target") == "price_per_m2" else value

    # точность модели именно в этом городе (если посчитана), иначе общая
    city_m = bundle["metrics"].get("by_city", {}).get(data["city"], {})
    mape = city_m.get("MAPE_percent", bundle["metrics"]["MAPE_percent"]) / 100
    return {
        "price": round(price, -2),
        "low": round(price * (1 - mape), -2),
        "high": round(price * (1 + mape), -2),
        "per_m2": round(price / data["area"]),
        "mape": round(mape * 100, 1),
        # справка: объявления и медианная цена 1 м² в выбранном районе
        "district_stats": bundle.get("stats", {}).get(data["city"], {}).get(data["district"]),
    }
