# predictor/urls.py

from django.urls import path
from . import views

urlpatterns = [
    path('', views.base_landing, name='base_landing'),
    path('home/', views.home, name='home'),
    path('explore/', views.explore_data, name='explore_data'),
    path('real_time/', views.real_time_analysis, name='real_time_analysis'),
    path('train_model/', views.train_model_view, name='train_model'),
    path('predict/', views.passenger_prediction, name='prediction'),
    path('logout/', views.logout_view, name='logout'),
]
