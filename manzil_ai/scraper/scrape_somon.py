"""Сбор объявлений о продаже квартир со всего Таджикистана с somon.tj.

Как это работает
----------------
1. Открываем раздел https://somon.tj/nedvizhimost/prodazha-kvartir/ и берём из него
   список городов (Душанбе, Худжанд, Бохтар, Вахдат, ...) — новый город на сайте
   появится в сборе автоматически.
2. Для каждого города перебираем фильтры сайта «Тип застройки» × «Ремонт»
   (2 × 3 = 6 вариантов), например
   /nedvizhimost/prodazha-kvartir/remont---10/type---2/dushanbe/?page=3
   Так тип дома и ремонт известны из самого фильтра, и открывать каждое
   объявление не нужно: на одной странице списка сразу 60 объявлений.
3. Из каждой карточки берём заголовок «2-комн. квартира, 5 этаж, 68 м², Сино, 102 мкр»
   (комнаты, этаж, площадь, район), город и цену.

Собираются только характеристики квартир и цены — без имён и телефонов.

Запуск
------
    python scraper/scrape_somon.py                      # вся Республика
    python scraper/scrape_somon.py --cities hudzhand    # один город (slug из адреса)
    python scraper/scrape_somon.py --max-pages 2        # быстрая проверка
"""
import argparse
import csv
import json
import random
import re
import time
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent  # папка проекта manzil_ai/
DATA_DIR = ROOT / "data"

BASE_URL = "https://somon.tj"
RUBRIC = "/nedvizhimost/prodazha-kvartir/"

# Значения фильтров somon.tj (видны в адресе страницы, если выбрать фильтр вручную)
BUILDING_TYPES = {"1": "Вторичный рынок", "2": "Новостройка"}
REPAIRS = {"10": "Новый ремонт", "20": "С ремонтом", "30": "Без ремонта (коробка)"}

HEADERS = {"User-Agent": "Mozilla/5.0 (ManzilAI student research project)"}
DELAY_SEC = 2.5      # пауза между страницами (сек); при ошибке 429 увеличьте до 5–8
MAX_RETRIES = 4      # сколько раз повторять запрос, если сайт просит подождать (429)
USD_RATE = 9.27      # курс НБТ на 21.12.2026 — обновляйте перед каждым сбором (nbt.tj)
PAGE_SIZE = 60       # объявлений на одной странице списка

FIELDS = ["url", "city", "district", "rooms", "area", "floor",
          "total_floors", "building_type", "repair", "price"]

SESSION = requests.Session()   # одно соединение на весь сбор — меньше нагрузки на сайт
SESSION.headers.update(HEADERS)

# «3-комн. квартира, 7 этаж, 107 м², Шохмансур, Алфемо»
TITLE_RE = re.compile(
    r"(?P<rooms>\d+)\+?-комн\.?\s*квартира,\s*(?P<floor>\d+)\s*этаж,\s*"
    r"(?P<area>\d+(?:[.,]\d+)?)\s*м²(?:,\s*(?P<district>.*))?$",
    re.I,
)


class TooManyRequests(Exception):
    pass


def get_html(url):
    """Загружает страницу. Если сайт отвечает 429 («слишком много запросов»)
    или 503, ждёт (30 с, 60 с, 120 с, ...) и пробует снова."""
    for attempt in range(MAX_RETRIES + 1):
        r = SESSION.get(url, timeout=30)
        if r.status_code not in (429, 503):
            break
        if attempt == MAX_RETRIES:
            raise TooManyRequests(f"сайт {MAX_RETRIES + 1} раз ответил {r.status_code}")
        retry_after = r.headers.get("Retry-After", "")
        wait = int(retry_after) if retry_after.isdigit() else 30 * 2 ** attempt
        print(f"  сайт просит подождать ({r.status_code}) — пауза {wait} с ...")
        time.sleep(wait)
    r.raise_for_status()
    return r.text


def page_data(html):
    """somon.tj сделан на Next.js: все данные страницы лежат в HTML внутри
    скриптов self.__next_f.push([1, "..."]). Склеиваем их в один текст."""
    chunks = re.findall(r'self\.__next_f\.push\(\[1,(".*?")\]\)</script>', html, re.S)
    return "".join(json.loads(c) for c in chunks)


def json_after(text, key):
    """Достаёт JSON-значение после "key": (список или объект)."""
    i = text.find(f'"{key}":')
    if i < 0:
        return None
    value, _ = json.JSONDecoder().raw_decode(text, i + len(key) + 3)
    return value


def get_cities():
    """[{'name': 'Душанбе', 'slug': 'dushanbe', 'count': 9082}, ...]"""
    text = page_data(get_html(BASE_URL + RUBRIC))
    cities = []
    for c in json_after(text, "rubric_cities") or []:
        slug = c["url"].rstrip("/").split("/")[-1]
        cities.append({"name": c["name"], "slug": slug, "count": c.get("count", 0)})
    if not cities:
        raise SystemExit("Не нашёл список городов на somon.tj — возможно, изменилась вёрстка.")
    return cities


def to_number(text):
    if text in (None, ""):
        return None
    try:
        return float(str(text).replace(" ", "").replace(",", "."))
    except ValueError:
        return None


def parse_advert(ad, city, building_type, repair):
    """Одна карточка из списка -> строка CSV (или None, если данных не хватает)."""
    m = TITLE_RE.search(ad.get("title", "").strip())
    price = to_number(ad.get("price_without_currency"))
    if not m or not price:
        return None
    if ad.get("currency") == "USD":
        price = round(price * USD_RATE)
    return {
        "url": BASE_URL + ad["url"].split("?")[0],
        # город берём из названия раздела, а не из карточки: «Бохтар (Курган-Тюбе)»
        # в карточке может быть записан по-разному
        "city": city,
        "district": (m.group("district") or "").strip(),
        "rooms": int(m.group("rooms")),
        "area": to_number(m.group("area")),
        "floor": int(m.group("floor")),
        "total_floors": "",
        "building_type": building_type,
        "repair": repair,
        "price": price,
    }


def location_ok(ad, city):
    """VIP-объявления из других городов иногда показываются в чужом разделе."""
    loc = (ad.get("location") or "").lower()
    if not loc:
        return True
    names = re.split(r"[()]", city.lower())          # «Бохтар (Курган-Тюбе)» -> оба названия
    return any(n.strip() and (n.strip() in loc or loc in n.strip()) for n in names)


def scrape_city(city, writer, f, seen, max_pages):
    saved = 0
    for t_id, t_name in BUILDING_TYPES.items():
        for r_id, r_name in REPAIRS.items():
            list_url = f"{BASE_URL}{RUBRIC}remont---{r_id}/type---{t_id}/{city['slug']}/"
            pages = max_pages
            page = 1
            while page <= pages:
                url = list_url + (f"?page={page}" if page > 1 else "")
                text = page_data(get_html(url))
                ads = json_after(text, "adverts") or []
                if page == 1:
                    m = re.search(r'"count":(\d+),"count_str"', text)
                    total = int(m.group(1)) if m else 0
                    pages = min(max_pages, max(1, -(-total // PAGE_SIZE)))
                    print(f"  {t_name} / {r_name}: {total} объявлений, {pages} стр.")
                new = 0
                for ad in ads:
                    row = parse_advert(ad, city["name"], t_name, r_name)
                    if row is None or row["url"] in seen or not location_ok(ad, city["name"]):
                        continue
                    seen.add(row["url"])
                    writer.writerow(row)
                    new += 1
                f.flush()
                saved += new
                time.sleep(DELAY_SEC + random.uniform(0, 1.5))
                if not ads:
                    break
                page += 1
    return saved


# Дополнительные признаки, которые есть только в фильтрах сайта (не в заголовке).
# Проходим по всей Республике с одним фильтром и запоминаем ссылки объявлений:
# попало в фильтр «На стадии строительства» -> under_construction = 1.
FLAGS = {
    "under_construction": "sostoyanie---20",   # Состояние: на стадии строительства
    "no_heating": "otoplenie---20",            # Отопление: нет
    "combined_bathroom": "sanuzel---20",       # Санузел: совмещённый
}


def scrape_flags(out, max_pages):
    """-> data/flags_<дата>.csv: строки (url, flag). ml/train.py превращает их
    в столбцы 0/1. Объявление, которого нет в файле, получает 0."""
    rows = 0
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["url", "flag"])
        for flag, slug in FLAGS.items():
            base = f"{BASE_URL}{RUBRIC}{slug}/"
            pages, page, found = max_pages, 1, set()
            while page <= pages:
                text = page_data(get_html(base + (f"?page={page}" if page > 1 else "")))
                ads = json_after(text, "adverts") or []
                if page == 1:
                    m = re.search(r'"count":(\d+),"count_str"', text)
                    total = int(m.group(1)) if m else 0
                    pages = min(max_pages, max(1, -(-total // PAGE_SIZE)))
                    print(f"  {flag}: {total} объявлений, {pages} стр.")
                for ad in ads:
                    url = BASE_URL + ad["url"].split("?")[0]
                    if url not in found:
                        found.add(url)
                        writer.writerow([url, flag])
                f.flush()
                time.sleep(DELAY_SEC + random.uniform(0, 1.5))
                if not ads:
                    break
                page += 1
            rows += len(found)
    print(f"Признаки сохранены: {rows} отметок -> {out}")


def main():
    ap = argparse.ArgumentParser(description="Сбор объявлений о продаже квартир с somon.tj")
    ap.add_argument("--cities", default="",
                    help="slug городов через запятую (dushanbe,hudzhand,...). "
                         "По умолчанию — все города Таджикистана")
    ap.add_argument("--max-pages", type=int, default=200,
                    help="не больше стольких страниц на один фильтр (для проверки: 1–2)")
    ap.add_argument("--out", default=f"apartments_rt_{date.today():%Y-%m-%d}.csv",
                    help="имя файла (сохранится в папку data/) или полный путь")
    ap.add_argument("--only-flags", action="store_true",
                    help="собрать только доп. признаки (строится / отопление / санузел)")
    ap.add_argument("--no-flags", action="store_true", help="не собирать доп. признаки")
    args = ap.parse_args()
    flags_out = DATA_DIR / f"flags_{date.today():%Y-%m-%d}.csv"
    if args.only_flags:
        scrape_flags(flags_out, args.max_pages)
        return

    out = Path(args.out)
    if not out.is_absolute():
        out = DATA_DIR / out.name
    out.parent.mkdir(exist_ok=True)

    cities = get_cities()
    if args.cities:
        wanted = {s.strip() for s in args.cities.split(",")}
        cities = [c for c in cities if c["slug"] in wanted]
    print("Города:", ", ".join(f"{c['name']} ({c['count']})" for c in cities))

    seen = set()
    exists = out.exists() and out.stat().st_size > 0
    if exists:
        with out.open(encoding="utf-8-sig", newline="") as old:
            seen = {r["url"] for r in csv.DictReader(old) if r.get("url")}
        print(f"Файл {out.name} уже есть ({len(seen)} объявлений) — дописываю в него новые")

    total = 0
    with out.open("a" if exists else "w", newline="",
                  encoding="utf-8" if exists else "utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        for city in cities:
            print(f"\n=== {city['name']} ===")
            try:
                n = scrape_city(city, writer, f, seen, args.max_pages)
            except (requests.RequestException, TooManyRequests) as e:
                print(f"  ошибка: {e}. Всё собранное сохранено — запустите снова через "
                      "30–60 минут, уже собранные объявления пропустятся.")
                break
            total += n
            print(f"  сохранено новых: {n}")
    print(f"\nГотово: сохранено {total} новых объявлений -> {out}")
    if not args.no_flags:
        print("\n=== Дополнительные признаки ===")
        try:
            scrape_flags(flags_out, args.max_pages)
        except (requests.RequestException, TooManyRequests) as e:
            print(f"  ошибка: {e}. Запустите позже: python scraper/scrape_somon.py --only-flags")


if __name__ == "__main__":
    main()
