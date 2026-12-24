"""Координаты домов: открывает страницу каждого объявления и берёт точку с карты.

На странице объявления somon.tj есть точка на карте (широта/долгота) — по ней модель
различает части больших районов (например, разные места внутри Сино).
Открывать приходится каждое объявление, поэтому сбор долгий (~4–5 с на объявление,
~18–20 часов на всю Республику). Его можно прерывать: при новом запуске уже
обработанные объявления пропускаются.

    python scraper/scrape_details.py                 # все объявления из последнего сбора
    python scraper/scrape_details.py --limit 20      # проверка на 20 объявлениях

Результат: data/details/coords.csv  (url, lat, lng, approximate)
Папка details/ отдельная, чтобы ml/train.py не принял этот файл за объявления.
"""
import argparse
import csv
import random
import time
from pathlib import Path

import pandas as pd
import requests

from scrape_somon import DATA_DIR, TooManyRequests, get_html, json_after, page_data

OUT = DATA_DIR / "details" / "coords.csv"
FIELDS = ["url", "lat", "lng", "approximate"]
DELAY_SEC = 3.0   # медленнее: при 1.5 с сайт через ~час начинает отвечать 429
# города по числу объявлений: сначала крупные, чтобы частичный сбор уже был полезен
CITY_ORDER = ["Душанбе", "Худжанд"]


def coords(url):
    """{'lat': 38.58, 'lng': 68.76, 'approximate': 0} или пусто, если точки нет."""
    text = page_data(get_html(url))
    c = json_after(text, "coordinates")
    if not isinstance(c, dict) or c.get("lat") is None:
        return {"lat": "", "lng": "", "approximate": ""}
    return {"lat": round(float(c["lat"]), 6), "lng": round(float(c["lng"]), 6),
            "approximate": int(bool(c.get("is_approximate")))}


def latest_listing_file():
    files = sorted(DATA_DIR.glob("apartments_rt_*.csv"))
    if not files:
        raise SystemExit("Нет data/apartments_rt_*.csv — сначала запустите scrape_somon.py")
    return files[-1]


def main():
    ap = argparse.ArgumentParser(description="Координаты домов с somon.tj")
    ap.add_argument("--limit", type=int, default=0, help="не больше стольких объявлений")
    args = ap.parse_args()

    src = latest_listing_file()
    ads = pd.read_csv(src, encoding="utf-8-sig", usecols=["url", "city"])
    ads["order"] = ads.city.map({c: i for i, c in enumerate(CITY_ORDER)}).fillna(len(CITY_ORDER))
    urls = ads.sort_values("order", kind="stable").url.tolist()

    OUT.parent.mkdir(exist_ok=True)
    done = set()
    exists = OUT.exists() and OUT.stat().st_size > 0
    if exists:
        done = set(pd.read_csv(OUT, encoding="utf-8-sig", usecols=["url"]).url)
    todo = [u for u in urls if u not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"Объявлений в {src.name}: {len(urls)}, уже готово: {len(done)}, осталось: {len(todo)}")

    started, found = time.time(), 0
    with OUT.open("a" if exists else "w", newline="",
                  encoding="utf-8" if exists else "utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        for i, url in enumerate(todo, 1):
            try:
                row = coords(url)
            except TooManyRequests as e:
                print(f"{e}. Всё сохранено — запустите снова через 30–60 минут.")
                break
            except requests.HTTPError as e:
                # объявление сняли с продажи (404) — запоминаем, чтобы не открывать снова
                row = {"lat": "", "lng": "", "approximate": ""}
                if e.response is None or e.response.status_code != 404:
                    print("  пропуск", url, e)
                    time.sleep(DELAY_SEC)
                    continue
            except requests.RequestException as e:
                print("  пропуск", url, e)
                time.sleep(10)
                continue
            writer.writerow({"url": url, **row})
            f.flush()
            found += row["lat"] != ""
            if i % 100 == 0 or i == len(todo):
                left = (time.time() - started) / i * (len(todo) - i) / 3600
                print(f"{i}/{len(todo)}  с координатами: {found}  осталось ~{left:.1f} ч", flush=True)
            time.sleep(DELAY_SEC + random.uniform(0, 1))
    print(f"Готово -> {OUT}")


if __name__ == "__main__":
    main()
