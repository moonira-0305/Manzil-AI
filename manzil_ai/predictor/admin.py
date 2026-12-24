from django.contrib import admin

from .models import Prediction


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ("created", "city", "district", "rooms", "area", "predicted_price")
    list_filter = ("city", "rooms", "building_type", "repair")
