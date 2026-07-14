"""URL configuration for the Day 16 Email Spam Classifier project."""
from django.contrib import admin
from django.urls import path

from classifier import views

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('classify/', views.classify, name='classify'),
    path('admin/', admin.site.urls),
]
