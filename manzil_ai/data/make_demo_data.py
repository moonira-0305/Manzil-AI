"""
ТЕСТОВЫЕ (выдуманные) данные — только чтобы проверить, что сайт и обучение
работают, пока вы не собрали настоящие объявления с somon.tj.
Цены здесь НЕ реальные. Для конкурса используйте только реальные данные.

    python data/make_demo_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
N = 2000
# только Худжанд: коэффициент цены по районам
districts = {"центр (универмаг)": 1.2, "8 мкр": 1.0, "12 мкр": 1.0, "13 мкр": 1.05, "18 мкр": 0.95,
             "19 мкр": 0.95, "33 мкр": 0.9, "34 мкр": 0.9, "гулбахор (панчшанбе)": 1.0, "пахтакор": 0.85}
btype = {"новостройка": 1.15, "вторичный рынок": 1.0}
repair = {"без ремонта": 0.85, "средний": 1.0, "евроремонт": 1.2}

rows = []
for _ in range(N):
    d = rng.choice(list(districts))
    rooms = int(rng.integers(1, 6))
    area = round(float(rng.normal(25 + rooms * 18, 8)), 1)
    total = int(rng.choice([4, 5, 9, 12, 16]))
    floor = int(rng.integers(1, total + 1))
    b, r = rng.choice(list(btype)), rng.choice(list(repair))
    base = 6500 * districts[d] * btype[b] * repair[r]       # сомони за м² (условно)
    floor_k = 0.93 if floor in (1, total) else 1.0
    price = area * base * floor_k * rng.normal(1, 0.08)
    rows.append(dict(url="", city="худжанд", district=d, rooms=rooms,
                     area=area, floor=floor, total_floors=total,
                     building_type=b, repair=r, price=round(price, -2)))

from pathlib import Path
out = Path(__file__).resolve().parent / "demo.csv"
pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
print("Создан data/demo.csv (тестовые данные)")
