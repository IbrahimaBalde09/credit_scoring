from django.contrib import admin

from .models import AuditEvent, CreditApplication, Customer

admin.site.site_header = "Crédit Scoring — Administration"
admin.site.site_title = "Crédit Scoring"


class ReadOnlyAdmin(admin.ModelAdmin):
    """Les objets métier ne sont créés/modifiés que par l'application
    (workflow + journal d'audit), jamais à la main dans l'admin."""

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(Customer)
class CustomerAdmin(ReadOnlyAdmin):
    list_display = ("reference", "last_name", "first_name", "created_at")
    search_fields = ("reference", "last_name", "first_name")


@admin.register(CreditApplication)
class CreditApplicationAdmin(ReadOnlyAdmin):
    list_display = ("reference", "customer", "amount", "probability", "rating", "recommendation",
                    "status", "decided_by", "validated_by", "created_at")
    list_filter = ("status", "recommendation", "source", "is_override", "purpose", "created_at")
    search_fields = ("reference", "customer__reference", "customer__last_name")
    date_hierarchy = "created_at"


@admin.register(AuditEvent)
class AuditEventAdmin(ReadOnlyAdmin):
    list_display = ("id", "timestamp", "actor_label", "action", "object_ref", "ip")
    list_filter = ("action",)
    search_fields = ("actor_label", "object_ref")
