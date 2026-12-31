from django.urls import path

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("api/status/", views.status, name="status"),
    path("api/frame/", views.frame, name="frame"),
    path("api/action/<str:name>/", views.action, name="action"),
]
