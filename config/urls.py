from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("scoring.urls")),
]

handler403 = "scoring.views.permission_denied"
handler404 = "scoring.views.page_not_found"
