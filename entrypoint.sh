#!/bin/sh
set -e

echo "==> Application des migrations..."
python manage.py migrate --noinput

echo "==> Collecte des fichiers statiques..."
python manage.py collectstatic --noinput

if [ -n "$DJANGO_SUPERUSER_USERNAME" ] && [ -n "$DJANGO_SUPERUSER_PASSWORD" ]; then
    echo "==> Vérification du compte superutilisateur initial..."
    # createsuperuser lit DJANGO_SUPERUSER_* dans l'environnement : aucun
    # secret n'est interpolé dans du code exécuté.
    python manage.py createsuperuser --noinput 2>/dev/null         && echo "Superutilisateur créé."         || echo "Superutilisateur déjà existant."
fi

if [ "$DEMO_MODE" = "True" ] && [ -n "$DEMO_PASSWORD" ]; then
    echo "==> Mode démonstration : comptes et dossiers fictifs..."
    # Le mot de passe est lu dans DEMO_PASSWORD (jamais passé en argument).
    python manage.py seed_demo --force --if-empty
fi

echo "==> Vérification du journal d'audit..."
python manage.py verify_audit_chain || echo "ALERTE : intégrité du journal d'audit compromise."

echo "==> Démarrage de gunicorn..."
exec gunicorn config.wsgi:application \
    --bind 0.0.0.0:${PORT:-8000} \
    --workers ${WEB_CONCURRENCY:-3} \
    --timeout 60 \
    --access-logfile - \
    --error-logfile -
