"""Автотесты Манзил AI.

    python manage.py test
"""
import sys
from pathlib import Path
from unittest import skipUnless

from django.test import TestCase

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "scraper"))

import scrape_somon  # noqa: E402
import train  # noqa: E402

from . import ml_model  # noqa: E402
from .forms import ApartmentForm  # noqa: E402
from .models import Prediction  # noqa: E402

HAS_MODEL = ml_model.MODEL_PATH.exists()


def _clean(form):
    assert form.is_valid(), form.errors
    return form.cleaned_data



class NormalizeTests(TestCase):
    """Разные записи одного города/района должны давать одно название."""

    def test_cities(self):
        self.assertEqual(train.normalize_city("Бохтар (Курган-Тюбе)"), "Бохтар")
        self.assertEqual(train.normalize_city("Курган-Тюбе"), "Бохтар")
        self.assertEqual(train.normalize_city("Хуҷанд"), "Худжанд")
        self.assertEqual(train.normalize_city("Вахдат"), "Вахдат")

    def test_khujand_microdistricts(self):
        for text in ("18мкр", "18 микрорайон", "18-мкр.", "18 мкр✅ориентир"):
            self.assertEqual(train.normalize_district("Худжанд", text), "18 мкр")
        self.assertEqual(train.normalize_district("Худжанд", "Универмаг"), "центр (универмаг)")

    def test_dushanbe_districts(self):
        n = lambda t: train.normalize_district("Душанбе", t)  # noqa: E731
        self.assertEqual(n("И.Сомони - Пивзавод"), "Исмоили Сомони")
        self.assertEqual(n("Cино, 102 мкр"), "Сино")            # латинская C
        self.assertEqual(n("фирдавсӣ"), "Фирдавси")
        self.assertEqual(n("Ш.душанбе, маҳаллаи 61"), "61 мкр")

    def test_other_cities(self):
        self.assertEqual(train.normalize_district("Куляб", "Маҳалаи Борбад"), "борбад")
        self.assertEqual(train.normalize_district("Куляб", "город Куляб"), "неизвестно")
        self.assertEqual(train.normalize_district("Бохтар", "Логинов 33"), "логинов")
        self.assertEqual(train.normalize_district("Худжанд", "мактаби 4"), "мактаби 4")


class ScraperTests(TestCase):
    def test_parse_advert(self):
        ad = {"title": "3-комн. квартира, 7 этаж, 107 м², Шохмансур, Алфемо",
              "price_without_currency": "560000", "currency": "TJS",
              "url": "/adv/16922983_3-komn-kvartira/", "location": "Душанбе"}
        row = scrape_somon.parse_advert(ad, "Душанбе", "Новостройка", "Новый ремонт")
        self.assertEqual((row["rooms"], row["floor"], row["area"]), (3, 7, 107.0))
        self.assertEqual(row["district"], "Шохмансур, Алфемо")
        self.assertEqual(row["price"], 560000)

    def test_usd_price(self):
        ad = {"title": "1-комн. квартира, 2 этаж, 40 м²", "price_without_currency": "30000",
              "currency": "USD", "url": "/adv/1_x/"}
        row = scrape_somon.parse_advert(ad, "Худжанд", "Вторичный рынок", "С ремонтом")
        self.assertEqual(row["price"], round(30000 * scrape_somon.USD_RATE))
        self.assertEqual(row["district"], "")

    def test_location_check(self):
        self.assertTrue(scrape_somon.location_ok({"location": "Курган-Тюбе"},
                                                 "Бохтар (Курган-Тюбе)"))
        self.assertFalse(scrape_somon.location_ok({"location": "Душанбе"}, "Худжанд"))


@skipUnless(HAS_MODEL, "модель не обучена: python ml/train.py")
class SiteTests(TestCase):
    def setUp(self):
        ch = ml_model.load()["choices"]
        self.city = ch["city"][0]
        self.other_city = ch["city"][1]
        self.data = {"city": self.city, "district": ch["district"][self.city][0],
                     "rooms": 2, "area": 60, "floor": 3, "total_floors": 9,
                     "building_type": ch["building_type"][0], "repair": ch["repair"][0],
                     "under_construction": 0, "no_heating": 0, "combined_bathroom": 0}
        # район, которого нет в первом городе
        self.foreign_district = next(d for d in ch["district"][self.other_city]
                                     if d not in ch["district"][self.city])

    def test_district_must_belong_to_city(self):
        self.assertTrue(ApartmentForm(self.data).is_valid())
        bad = dict(self.data, district=self.foreign_district)
        self.assertIn("district", ApartmentForm(bad).errors)

    def test_floor_not_above_building(self):
        self.assertIn("floor", ApartmentForm(dict(self.data, floor=12)).errors)

    def test_page_and_prediction(self):
        self.assertContains(self.client.get("/"), "districts-data")
        r = self.client.post("/", self.data)
        self.assertContains(r, "Нархи тахминӣ")
        self.assertEqual(Prediction.objects.count(), 1)
        price = Prediction.objects.get().predicted_price
        self.assertTrue(30_000 < price < 10_000_000, price)

    def test_map_point_optional(self):
        """Точка на карте необязательна; с точкой прогноз тоже считается и сохраняется."""
        r = self.client.post("/", dict(self.data, lat="38.5598", lng="68.7870"))
        self.assertContains(r, "Нархи тахминӣ")
        self.assertAlmostEqual(Prediction.objects.get().lat, 38.5598)
        # точка вне Таджикистана — ошибка формы
        self.assertIn("lat", ApartmentForm(dict(self.data, lat=55.0, lng=37.0)).errors)

    def test_under_construction_is_cheaper(self):
        """Квартира в строящемся доме должна стоить дешевле такой же в готовом."""
        ready = ml_model.predict(_clean(ApartmentForm(self.data)))
        building = ml_model.predict(
            _clean(ApartmentForm(dict(self.data, under_construction=1))))
        self.assertLess(building["price"], ready["price"])
