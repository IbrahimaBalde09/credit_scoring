from django.contrib.auth import views as auth_views
from django.urls import path

from . import api, views

urlpatterns = [
    path("", views.home, name="home"),
    path("login/", views.RateLimitedLoginView.as_view(), name="login"),
    path("logout/", auth_views.LogoutView.as_view(), name="logout"),
    path("tableau-de-bord/", views.dashboard, name="dashboard"),
    path("dossiers/", views.application_list, name="application_list"),
    path("dossiers/nouveau/", views.application_new, name="application_new"),
    path("dossiers/export.csv", views.export_csv, name="export_csv"),
    path("dossiers/<str:reference>/", views.application_detail, name="application_detail"),
    path("dossiers/<str:reference>/decision/", views.application_decide, name="application_decide"),
    path("dossiers/<str:reference>/validation/", views.application_validate, name="application_validate"),
    path("dossiers/<str:reference>/fiche.pdf", views.application_report, name="application_report"),
    path("validation/", views.validation_queue, name="validation_queue"),
    path("monitoring/", views.monitoring_view, name="monitoring"),
    path("audit/", views.audit_log, name="audit_log"),
    path("healthz/", views.healthz, name="healthz"),
    # API interne
    path("api/v1/applications/", api.applications, name="api_applications"),
    path("api/v1/applications/<str:reference>/", api.application_detail, name="api_application_detail"),
    path("api/score/", api.legacy_score, name="api_score"),
]
