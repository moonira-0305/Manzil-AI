"""Обучение модели цен на квартиры для всего Таджикистана.

    python ml/train.py                 # все CSV из папки data/ (включая подпапки)
    python ml/train.py --data apartments_rt_2026-12-21.csv

Результат: ml/model.joblib (модель + списки городов и районов для сайта)
и ml/metrics.json (точность модели — для конкурсной заявки).
"""
import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

NUM = ["rooms", "area", "floor"]
# доп. признаки из фильтров somon.tj (scraper собирает их в data/flags_<дата>.csv);
# 1 = да, 0 = нет, пусто = неизвестно (старые сборы) — бустинг умеет с этим работать
FLAGS = ["under_construction", "no_heating", "combined_bathroom"]
EXTRA = ["first_floor"]  # 1-й этаж обычно дешевле
GEO = ["lat", "lng"]     # точка дома на карте (scraper/scrape_details.py); может быть пустой
FEATURES_NUM = NUM + FLAGS + EXTRA + GEO
TJ_BOX = (36.6, 41.1, 67.3, 75.2)   # границы Таджикистана: широта от–до, долгота от–до
CAT = ["city", "building_type", "repair"]
PLACE = "place"          # «город | район» — один признак, чтобы «12 мкр» Худжанда
                         # и «12 мкр» Бохтара были разными местами
TARGET = "price"
MIN_DISTRICT = 5         # районы, где меньше объявлений, объединяем в «другой район»
MIN_CITY = 15            # города, где меньше объявлений, не берём (модель их не выучит)
OTHER = "другой район"
HERE = Path(__file__).resolve().parent   # папка ml/
ROOT = HERE.parent                       # папка проекта manzil_ai/
COORDS_FILE = ROOT / "data" / "details" / "coords.csv"

# ---------------------------------------------------------------- города
# Разные записи одного города -> одно название (как в разделе somon.tj)
CITY_ALIASES = [
    (("душанбе",), "Душанбе"),
    (("худжанд", "хучанд", "ходжент"), "Худжанд"),
    (("бохтар", "курган"), "Бохтар"),
    (("бустон", "чкаловск"), "Бустон"),
    (("гулистон", "кайраккум"), "Гулистон"),
    (("леваканд", "сарбанд"), "Леваканд"),
    (("руми", "балхи"), "Дж. Балхи"),
    (("гафуров",), "Б. Гафуров"),
    (("куляб", "кулоб"), "Куляб"),
    (("пенджикент", "панчакент"), "Пенджикент"),
    (("истаравшан", "ура-тюбе"), "Истаравшан"),
]


LATIN_LOOKALIKES = str.maketrans("aceopxyk", "асеорхук")


def tj_to_ru(text):
    """Нижний регистр, таджикские буквы -> русские: 'Ҳукумат' и 'хукумат' совпадут.
    Латинские буквы, похожие на русские ('Cино' с латинской C), тоже заменяем."""
    t = str(text).lower().replace("ё", "е")
    t = t.translate(str.maketrans("ҷҳғқӣӯ", "чхгкиу"))
    if re.search(r"[а-я]", t):
        t = t.translate(LATIN_LOOKALIKES)
    return t


def normalize_city(text):
    t = tj_to_ru(text).strip()
    for keys, name in CITY_ALIASES:
        if any(k in t for k in keys):
            return name
    # «Вахдат», «Турсунзаде», ...: первое слово с большой буквы
    t = re.split(r"[(,]", t)[0].strip()
    return t.capitalize() if t and t != "nan" else "неизвестно"


# ---------------------------------------------------------------- районы
# Ключевые слова -> одно название района. Проверяются по порядку.
NAMED_DISTRICTS = {
    "Душанбе": [   # четыре административных района столицы + частые ориентиры
        (("сино",), "Сино"),
        (("фирдавс", "фирдаус"), "Фирдавси"),
        (("шохмансур", "шахмансур", "шох мансур", "шомансур"), "Шохмансур"),
        (("исмоили сомони", "и сомони", "исмоил сомони", "сомони"), "Исмоили Сомони"),
        (("водонасос", "ваданасос", "воданасос", "вадонасос"), "водонасос"),
        (("мехргон",), "мехргон"),
        (("садбарг",), "садбарг"),
        (("печат",), "дом печати"),
        (("рудаки", "рудакий"), "проспект Рудаки"),
        (("испечак",), "испечак"),
        (("скорая", "скори", "скорый", "скорой"), "скорая помощь"),
        (("аэропорт", "аеропорт"), "аэропорт"),
        (("зеленый базар", "зеленый"), "зеленый базар"),
        (("опер",), "театр оперы и балета"),
    ],
    "Худжанд": [
        (("универмаг", "унвермаг", "загс", "хукумат", "центр", "калъаи хучанд", "хучанд сити"),
         "центр (универмаг)"),
        (("обл больница", "областная больница", "облбольница"), "обл. больница"),
        (("горбольница",), "горбольница"),
        (("гулбахор", "гульбахор", "панчшанбе", "паншанбе"), "гулбахор (панчшанбе)"),
        (("пахтакор",), "пахтакор"),
        (("гулистон",), "гулистон"),
        (("шелкомбинат", "шелкокомбинат", "абрешим"), "шелкомбинат"),
        (("сырдар", "сирдар"), "сырдарьинская"),
        (("бофанда",), "бофанда"),
    ],
}
# Для всех городов: улицы и места, которые пишут по-разному
COMMON_DISTRICTS = [
    (("исмоили сомони", "и сомони", "исмоил сомони"), "Исмоили Сомони"),
    (("тэц", "тец"), "тэц"),
    (("лесной", "лесная"), "лесной"),
]
# Как город называют по-таджикски: в названии района это слово лишнее
CITY_WORDS = {
    "Худжанд": ("хучанд",), "Куляб": ("кулоб",), "Пенджикент": ("панчакент",),
    "Турсунзаде": ("турсунзод",), "Яван": ("евон",), "Гиссар": ("хисор",),
    "Б. Гафуров": ("гафуров",), "Истаравшан": ("ура тюбе",), "Бохтар": ("курган",),
}
# города, где районы чаще записывают названиями, чем номерами микрорайонов
NAMES_FIRST = {"Душанбе"}

MKR_RE = re.compile(r"(\d{1,3})\s*(?:й\s*)?(?:мкр|мик|микр|мкрн|микрорайон)"
                    r"|(?:махаллаи|махалли|махалла)\s*(\d{1,3})\b")
LEAD_NUM_RE = re.compile(r"^(\d{1,3})\b(?!\s*(?:лет|кв|дом|д\b|этаж|ул))")
# лишние слова: «город», «г.», «шахри», «район», ...
STOP_WORDS = re.compile(r"\b(?:город|гор|г|ш|шахри|шахр|район|р н|н|нохия|кучаи|ул|улица|дом|д"
                        r"|махал\w*|массив|поселок|пос|кишлак|деха|раеон|раен|куч|назди|рубаруи|рупаруи|ру"
                        r"|паруи|дар|бо|напротив|рядом|возле|около|с|кафе|магазин|ресторан|маркет|супермаркет)\b")


def normalize_district(city, text):
    """Приводит записи районов к одному виду:
    Худжанд: '18мкр', '18 микрорайон', '18-мкр.'      -> '18 мкр'
    Душанбе: 'И.Сомони - Пивзавод', 'Исмоили Сомони'   -> 'Исмоили Сомони'
    Другие:  'Борбад', 'Маҳалаи Борбад' -> 'борбад' / 'махалаи борбад' ...
    """
    raw = tj_to_ru(text)
    t = re.sub(r"[.,\-_/()\"'«»!?;:✅️]", " ", raw)
    t = re.sub(r"\s+", " ", t).strip()
    if not t or t == "nan":
        return "неизвестно"

    def by_name():
        for keys, name in NAMED_DISTRICTS.get(city, []) + COMMON_DISTRICTS:
            if any(re.search(rf"\b{k}", t) for k in keys):
                return name
        return None

    def by_number():
        m = MKR_RE.search(t) or LEAD_NUM_RE.match(t)
        num = m and next((g for g in m.groups() if g), None)
        if num and 1 <= int(num) <= 150:
            return f"{int(num)} мкр"
        return None

    order = (by_name, by_number) if city in NAMES_FIRST else (by_number, by_name)
    for rule in order:
        found = rule()
        if found:
            return found

    # иначе — первая часть до запятой/тире: 'Борбад, дом 5' -> 'борбад'
    first = re.split(r"[,;]| - ", raw)[0]
    first = re.sub(r"[^\w\s]", " ", first)
    first = STOP_WORDS.sub(" ", first)
    for w in (tj_to_ru(city).split()[-1],) + CITY_WORDS.get(city, ()):
        first = re.sub(rf"\b{re.escape(w)}\w*", " ", first)
    # номер дома в конце убираем: 'айни 46' -> 'айни', 'логинов 33' -> 'логинов'
    # (однозначные оставляем: 'мактаби 4' — это школа № 4)
    first = re.sub(r"(\s+\d{2,}\w*)+\s*$", "", first.strip())
    first = " ".join(first.split()[:3])       # длинный адрес -> первые 3 слова
    if len(first) < 3 or first.isdigit():
        return "неизвестно"
    return first[:40]


def merge_similar(df):
    """Одно место, записанное по-разному, -> одно название (внутри города):
    'гипразем' -> 'гипрозем', 'чоррохаи файзобод' -> 'чорахаи файзобод',
    'поворот ленинграда' -> 'поворот ленинград'. Редкое написание
    присоединяется к самому частому похожему."""
    mapping = {}
    for city, part in df.groupby("city"):
        names = part.district.value_counts().index.tolist()   # частые первыми
        kept = []
        for name in names:
            target = None
            if not name.endswith("мкр") and name not in ("неизвестно", OTHER):
                for big in kept:
                    if big.endswith("мкр"):
                        continue
                    similar = SequenceMatcher(None, name, big).ratio() >= 0.8
                    inside = len(big) >= 5 and re.search(rf"\b{re.escape(big.lower())}", name)
                    if similar or inside:
                        target = big
                        break
            if target:
                mapping[(city, name)] = target
            else:
                kept.append(name)
    return [mapping.get((c, d), d) for c, d in zip(df.city, df.district)]


# ---------------------------------------------------------------- очистка
def clean(df):
    df = df.copy()
    for c in NUM + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["building_type", "repair"]:
        # astype(object): если колонка целиком пустая, pandas считает её числовой
        df[c] = df[c].astype(object).fillna("неизвестно").astype(str).str.strip().str.lower()
    df["city"] = df["city"].map(normalize_city)
    df["district"] = [normalize_district(c, d) for c, d in zip(df.city, df.district)]
    df = df.dropna(subset=["area", "rooms", TARGET])
    df = df.drop_duplicates(subset=NUM + CAT + ["district", TARGET])
    df = df[(df.area.between(15, 400)) & (df.rooms.between(1, 10))]
    df["floor"] = df["floor"].fillna(df["floor"].median())

    # мало объявлений в городе — модель его не выучит
    city_counts = df.city.value_counts()
    df = df[df.city.isin(city_counts[city_counts >= MIN_CITY].index)]

    # убираем явные ошибки: цена за м² вне 1–99-го процентиля своего города
    ppm = df[TARGET] / df.area
    lo = ppm.groupby(df.city).transform(lambda s: s.quantile(0.01))
    hi = ppm.groupby(df.city).transform(lambda s: s.quantile(0.99))
    df = df[ppm.between(lo, hi) & ppm.between(1500, 60000)]

    df["district"] = merge_similar(df)
    # редкие районы города: по 1–4 объявлениям модель цену района не выучит
    counts = df.groupby(["city", "district"]).district.transform("size")
    df.loc[(counts < MIN_DISTRICT) | (df.district == "неизвестно"), "district"] = OTHER
    df[PLACE] = df.city + " | " + df.district
    return df


def build_model():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        # район -> средняя цена района (считается честно, по частям данных)
        ("place", TargetEncoder(target_type="continuous", cv=5), [PLACE]),
        ("place_oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                   sparse_output=False), [PLACE]),
        ("num", "passthrough", FEATURES_NUM),
    ])
    return Pipeline([
        ("pre", pre),
        ("gbr", TransformedTargetRegressor(
            regressor=HistGradientBoostingRegressor(
                max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                min_samples_leaf=10, l2_regularization=1.0, random_state=42),
            func=np.log1p, inverse_func=np.expm1)),
    ])


def attach_flags(raw, files):
    """Добавляет столбцы FLAGS из самого свежего data/flags_<дата>.csv.
    Отметки верны только для объявлений, собранных в тот же день (в CSV с той же
    датой в названии); у остальных признак неизвестен (NaN)."""
    flag_files = sorted((ROOT / "data").glob("flags_*.csv"))
    for f in FLAGS:
        raw[f] = np.nan
    if not flag_files:
        print("Файла flags_*.csv нет — доп. признаки неизвестны")
        return raw
    ff = flag_files[-1]
    day = ff.stem.removeprefix("flags_")
    fl = pd.read_csv(ff, encoding="utf-8-sig")
    covered = set()
    for p in files:
        if day in p.name:
            covered |= set(pd.read_csv(p, encoding="utf-8-sig", usecols=["url"]).url)
    mask = raw.url.isin(covered)
    for f in FLAGS:
        raw.loc[mask, f] = raw.loc[mask, "url"].isin(set(fl.url[fl.flag == f])).astype(float)
    print(f"Доп. признаки из {ff.name}: известны для {int(mask.sum())} объявлений")
    return raw


def attach_coords(df):
    """Добавляет широту/долготу дома. Если продавец не поставил точку, somon.tj
    показывает центр города — такие «точки по умолчанию» убираем (NaN):
    это точки, где стоят объявления из 3+ разных районов, точки вне Таджикистана
    и точки дальше 40 км от центра своего города."""
    df = df.copy()
    df["lat"] = df["lng"] = np.nan
    if not COORDS_FILE.exists():
        print("Координат нет (scraper/scrape_details.py ещё не запускался)")
        return df
    c = pd.read_csv(COORDS_FILE, encoding="utf-8-sig").drop_duplicates("url", keep="last")
    c = c.set_index("url")
    df["lat"] = df.url.map(c.lat)
    df["lng"] = df.url.map(c.lng)
    known = df.lat.notna()
    point = df.lat.round(4).astype(str) + "," + df.lng.round(4).astype(str)
    districts_at_point = df[known].groupby(point[known]).district.transform("nunique")
    bad = pd.Series(False, index=df.index)
    bad[known] = districts_at_point >= 3
    lo_lat, hi_lat, lo_lng, hi_lng = TJ_BOX
    bad |= ~df.lat.between(lo_lat, hi_lat) | ~df.lng.between(lo_lng, hi_lng)
    good = known & ~bad
    center_lat = df.lat.where(good).groupby(df.city).transform("median")
    center_lng = df.lng.where(good).groupby(df.city).transform("median")
    km = np.hypot((df.lat - center_lat) * 111, (df.lng - center_lng) * 87)
    good &= ~(km > 40)
    df.loc[~good, GEO] = np.nan
    print(f"Координаты: открыто {int(known.sum())}, настоящих {int(good.sum())} "
          f"({good.mean():.0%} всех объявлений)")
    return df


def district_sort_key(d):
    # микрорайоны по номеру (8, 12, 13 ...), затем названия, «другой район» в конце
    return (d == OTHER, not d[0].isdigit(), int(d.split()[0]) if d[0].isdigit() else 0, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="**/*.csv",
                    help="файл в папке data/ или шаблон: '**/*.csv' = все сборы, "
                         "включая подпапки (например old_backup/)")
    args = ap.parse_args()

    # Читаем все подходящие CSV из папки data/ (кроме тестового demo.csv)
    # и объединяем их: каждый новый сбор добавляет данные, а не заменяет их.
    if "*" in args.data:
        files = [p for p in (ROOT / "data").glob(args.data)
                 if p.name != "demo.csv" and not p.name.startswith("flags_")
                 and "details" not in p.parts]
    else:
        files = [ROOT / "data" / args.data]
    # от старых файлов к новым: при повторе объявления останется самая свежая версия
    files = sorted((p for p in files if p.exists()), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit("В папке data/ нет CSV с объявлениями — сначала запустите "
                         "scraper/scrape_somon.py")
    frames = []
    for p in files:
        part = pd.read_csv(p, encoding="utf-8-sig")
        print(f"Читаю {p.relative_to(ROOT / 'data')}: {len(part)} строк")
        frames.append(part)
    raw = pd.concat(frames, ignore_index=True)
    with_url = raw[raw.url.notna()].drop_duplicates(subset="url", keep="last")
    raw = pd.concat([with_url, raw[raw.url.isna()]], ignore_index=True)
    print(f"Уникальных объявлений во всех файлах: {len(raw)}")
    raw = attach_flags(raw, files)
    df = clean(raw)
    df["first_floor"] = (df.floor == 1).astype(int)
    df = attach_coords(df)
    print(f"После очистки: {len(df)} объявлений, {df.city.nunique()} городов, "
          f"{df[PLACE].nunique()} районов")
    print("По городам:", df.city.value_counts().to_dict())
    if len(df) < 50:
        raise SystemExit(f"Слишком мало объявлений для обучения ({len(df)}). "
                         "Соберите больше: python scraper/scrape_somon.py")
    X, y = df[FEATURES_NUM + CAT + [PLACE]], df[TARGET]
    # Модель предсказывает цену 1 м² (так точнее), цена квартиры = цена 1 м² × площадь
    y_ppm = y / df.area

    # Проверка 5 раз на разных частях данных (кросс-валидация):
    # каждый раз модель учится на 80% и проверяется на 20%, которые не видела.
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    pred = cross_val_predict(build_model(), X, y_ppm, cv=kf) * df.area
    ape = np.abs(pred - y) / y * 100

    metrics = {
        "rows": int(len(df)),
        "cities": int(df.city.nunique()),
        "districts": int(df[PLACE].nunique()),
        "MAE_somoni": round(float(mean_absolute_error(y, pred))),
        "MAPE_percent": round(float(mean_absolute_percentage_error(y, pred)) * 100, 1),
        "median_error_percent": round(float(np.median(ape)), 1),
        "R2": round(float(r2_score(y, pred)), 3),
    }
    by_city = ape.groupby(df.city).agg(["count", "mean", "median"]).round(1)
    by_city = by_city.sort_values("count", ascending=False)
    print("\nОшибка по городам (%):")
    print(by_city.to_string())
    metrics["by_city"] = {c: {"rows": int(r["count"]), "MAPE_percent": float(r["mean"])}
                          for c, r in by_city.iterrows()}

    # Итоговая модель для сайта учится на ВСЕХ данных
    model = build_model().fit(X, y_ppm)

    # Списки для сайта: города (самые крупные первыми) и районы каждого города
    cities = df.city.value_counts().index.tolist()
    districts = {c: sorted(df.loc[df.city == c, "district"].unique(), key=district_sort_key)
                 for c in cities}
    # справка по району: сколько объявлений и медианная цена 1 м²
    ppm = df[TARGET] / df.area
    # центр каждого города для карты на сайте (по настоящим координатам)
    centers = df.dropna(subset=GEO).groupby("city")[GEO].median().round(5)
    city_centers = {c: [float(r.lat), float(r.lng)] for c, r in centers.iterrows()}
    stats = {}
    for (c, d), s in ppm.groupby([df.city, df.district]):
        stats.setdefault(c, {})[d] = {"count": int(s.size), "ppm": int(round(s.median(), -1))}
    choices = {
        "city": cities,
        "district": districts,
        "building_type": sorted(df.building_type.unique()),
        "repair": sorted(df.repair.unique()),
    }
    joblib.dump({"model": model, "target": "price_per_m2", "metrics": metrics,
                 "city_centers": city_centers,
                 "choices": choices, "stats": stats},
                HERE / "model.joblib")
    (HERE / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "by_city"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
