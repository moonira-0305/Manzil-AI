from django import forms

from . import ml_model


def _choices(values):
    return [(v, v[:1].upper() + v[1:]) for v in values]


class ApartmentForm(forms.Form):
    city = forms.ChoiceField(label="Шаҳр / Город")
    district = forms.ChoiceField(label="Ноҳия / Район")
    rooms = forms.IntegerField(label="Ҳуҷраҳо / Комнат", min_value=1, max_value=10, initial=2)
    area = forms.FloatField(label="Масоҳат, м² / Площадь", min_value=15, max_value=400, initial=60)
    floor = forms.IntegerField(label="Ошёна / Этаж", min_value=1, max_value=40, initial=3)
    total_floors = forms.IntegerField(label="Ошёнаҳои бино / Этажей в доме",
                                      min_value=1, max_value=40, initial=9)
    building_type = forms.ChoiceField(label="Навъи бино / Тип дома")
    repair = forms.ChoiceField(label="Таъмир / Ремонт")
    under_construction = forms.TypedChoiceField(
        label="Ҳолати бино / Состояние дома", coerce=int,
        choices=[(0, "Тайёр / Построено"), (1, "Сохтмон / Строится")])
    no_heating = forms.TypedChoiceField(
        label="Гармидиҳӣ / Отопление", coerce=int,
        choices=[(0, "Ҳаст / Есть"), (1, "Нест / Нет")])
    combined_bathroom = forms.TypedChoiceField(
        label="Ҳаммом ва ҳоҷатхона / Санузел", coerce=int,
        choices=[(0, "Ҷудо / Раздельный"), (1, "Якҷоя / Совмещённый")])
    # точка дома на карте — необязательно (заполняет карта на странице)
    lat = forms.FloatField(required=False, min_value=36.6, max_value=41.1, widget=forms.HiddenInput)
    lng = forms.FloatField(required=False, min_value=67.3, max_value=75.2, widget=forms.HiddenInput)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        bundle = ml_model.load()
        ch = bundle["choices"] if bundle else {"city": [], "district": {},
                                               "building_type": [], "repair": []}
        self.districts_by_city = ch["district"]
        self.fields["city"].choices = _choices(ch["city"])
        self.fields["building_type"].choices = _choices(ch["building_type"])
        self.fields["repair"].choices = _choices(ch["repair"])

        # Районы — только выбранного города (при первой загрузке — первого в списке).
        # В браузере список меняет JavaScript, а здесь — для проверки формы на сервере.
        city = self.data.get("city") if self.is_bound else None
        if city not in self.districts_by_city:
            city = ch["city"][0] if ch["city"] else None
        self.fields["district"].choices = _choices(self.districts_by_city.get(city, []))

    def clean(self):
        data = super().clean()
        if data.get("floor") and data.get("total_floors") and data["floor"] > data["total_floors"]:
            self.add_error("floor", "Ошёна аз шумораи ошёнаҳои бино зиёд буда наметавонад.")
        return data
