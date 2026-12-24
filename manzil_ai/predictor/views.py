from django.shortcuts import render

from . import ml_model
from .forms import ApartmentForm
from .models import Prediction


def home(request):
    bundle = ml_model.load()
    if bundle is None:
        return render(request, "predictor/no_model.html")

    result = None
    form = ApartmentForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        result = ml_model.predict(form.cleaned_data)
        # сохраняем запрос — пригодится для статистики в документах конкурса
        Prediction.objects.create(**form.cleaned_data, predicted_price=result["price"])

    return render(request, "predictor/home.html", {
        "form": form,
        "result": result,
        "metrics": bundle["metrics"],
        "districts_by_city": form.districts_by_city,
        "city_centers": bundle.get("city_centers", {}),
        "total_requests": Prediction.objects.count(),
    })
