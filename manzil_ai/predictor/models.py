from django.db import models


class Prediction(models.Model):
    """Каждый прогноз, сделанный на сайте (без личных данных пользователя)."""
    created = models.DateTimeField(auto_now_add=True)
    city = models.CharField(max_length=100)
    district = models.CharField(max_length=100)
    rooms = models.PositiveSmallIntegerField()
    area = models.FloatField()
    floor = models.PositiveSmallIntegerField()
    total_floors = models.PositiveSmallIntegerField()
    building_type = models.CharField(max_length=100)
    repair = models.CharField(max_length=100)
    under_construction = models.BooleanField("строится", default=False)
    no_heating = models.BooleanField("нет отопления", default=False)
    combined_bathroom = models.BooleanField("совмещённый санузел", default=False)
    lat = models.FloatField("широта", null=True, blank=True)
    lng = models.FloatField("долгота", null=True, blank=True)
    predicted_price = models.FloatField()

    class Meta:
        ordering = ["-created"]

    def __str__(self):
        return f"{self.city}, {self.rooms} ҳуҷра, {self.area} м² → {self.predicted_price:,.0f} сом."
