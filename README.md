# Crédit Scoring — plateforme d'octroi de crédit à la consommation

Application back-office d'instruction des demandes de crédit, conçue selon
les standards d'un établissement bancaire : score de défaut explicable,
politique d'octroi déterministe, workflow de décision avec contrôle des
4 yeux, habilitations par rôle, journal d'audit infalsifiable, monitoring du
modèle et API pour le SI.

> Le score est un **outil d'aide à la décision** : aucune décision n'est
> entièrement automatisée (RGPD, art. 22). Le moteur recommande, un
> collaborateur habilité statue.

## Fonctionnalités

| Domaine | Ce que fait l'application |
|---|---|
| **Scoring** | Probabilité de défaut (PD) XGBoost à contraintes de monotonie, note interne 1–10, explicabilité SHAP par dossier |
| **Politique de crédit** | Règles déterministes : taux d'effort > 35 % (HCSF) / > 50 %, reste à vivre, âge en fin de prêt, incident antérieur, domaine de validité du modèle, délégation |
| **Calculs financiers** | Mensualité, échéancier, coût total, taux d'effort, reste à vivre, perte attendue bâloise `EL = PD × LGD × EAD` |
| **Workflow** | Saisie → scoring → décision analyste → validation 4 yeux (dérogations, montants hors délégation) ; motivation obligatoire des refus et dérogations |
| **Habilitations** | Analyste crédit · Risk manager · Auditeur (séparation des fonctions) |
| **Audit** | Journal en ajout seul, chaîné SHA-256 : connexions, consultations, décisions, exports. Vérification `verify_audit_chain` |
| **Pilotage** | Tableau de bord : production, taux d'accord, coût du risque, PD pondérée, répartition par note et par objet |
| **Monitoring modèle** | AUC / Gini / KS / Brier, stabilité des populations (PSI) par variable et sur le score, taux de dérogation |
| **Documents** | Fiche de décision PDF par dossier (avec piste d'audit), export CSV |
| **API SI** | `POST /api/v1/applications/`, `GET /api/v1/applications/<réf>/`, clé API, limitation de débit ; ancien contrat `/api/score/` maintenu (déprécié) |

## Architecture

```
credit_scoring/
├── config/                  Paramétrage Django (sécurité, politique de crédit)
├── scoring/
│   ├── models.py            Client, Dossier de crédit, Événement d'audit
│   ├── services.py          Moteur de scoring (PD, note, SHAP, évaluation complète)
│   ├── rules.py             Règles de politique de crédit
│   ├── finance.py           Calculs financiers (Decimal, arrondi bancaire)
│   ├── workflow.py          Transitions de statut, 4 yeux, journalisation
│   ├── audit.py             Journal chaîné + vérification d'intégrité
│   ├── roles.py             Rôles et permissions (RBAC)
│   ├── monitoring.py        PSI et statistiques de décision
│   ├── views.py / api.py    Interface web / API SI
│   ├── reports.py           Fiche de décision PDF
│   ├── middleware.py        En-têtes de sécurité (CSP stricte…)
│   └── management/commands  seed_demo, verify_audit_chain, setup_roles
├── src/train_pipeline.py    Entraînement reproductible → tous les artefacts
└── artifacts/               model.joblib, model_metadata.json, policy.json,
                             reference_profile.json
```

Détails de conception : [TECHNICAL.md](TECHNICAL.md). Mise en production :
[DEPLOYMENT.md](DEPLOYMENT.md).

## Modèle

| Indicateur (échantillon de test) | Valeur |
|---|---|
| AUC | 0,935 (validation croisée 0,930 ± 0,003) |
| Gini | 0,870 |
| KS | 0,736 |
| Brier score | 0,056 |

Seuils dérivés de l'appétit au risque (taux de défaut ≤ 4 % en zone
« Favorable », ≥ 75 % en zone « Défavorable ») : accord si PD < 10,5 %,
refus si PD ≥ 22,5 %. Résultat : 61,7 % de dossiers favorables avec un
taux de défaut de 3,85 % (contre 21,9 % sur la population totale).

Ré-entraîner (produit les quatre artefacts de façon cohérente) :

```bash
python src/train_pipeline.py --data data/credit_risk_dataset.csv
```

Au démarrage, l'application **refuse de charger** un modèle dont
l'empreinte SHA-256 ne correspond pas à `model_metadata.json`.

## Démarrage rapide

```bash
cp .env.example .env          # renseigner SECRET_KEY, SCORING_API_KEY ; DEBUG=True en local
python -m venv .venv && .venv/Scripts/activate      # Linux/Mac : source .venv/bin/activate
pip install -r requirements-dev.txt
python manage.py migrate      # crée aussi les rôles
python manage.py seed_demo    # comptes de démo + 120 dossiers (hors production)
python manage.py runserver
```

`seed_demo` crée les comptes `analyste`, `analyste2`, `risk`, `risk2`,
`auditeur` et affiche le mot de passe généré (ou utilisez `--password`).
Pour un compte administrateur : `python manage.py createsuperuser`.

Avec Docker (Postgres inclus) : `docker compose up --build`.

## Qualité

```bash
pytest --cov=scoring              # 51 tests, couverture 86 %
ruff check scoring src config
bandit -r scoring config -ll
python manage.py verify_audit_chain
```

La CI GitHub Actions (`.github/workflows/ci.yml`) exécute lint, analyse de
sécurité, contrôle des migrations et tests à chaque push.

## Sécurité

- Authentification obligatoire, permissions par rôle, contrôle des 4 yeux
  appliqué côté serveur (et pas seulement dans l'interface).
- Limitation de débit sur la connexion (10/min/IP) et l'API (par clé).
- Clé API comparée à temps constant ; API désactivée si aucune clé (fail-closed).
- Content-Security-Policy stricte (aucun script, style ou police tiers),
  `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`,
  `Cache-Control: no-store` sur les pages authentifiées.
- En production : HTTPS forcé, HSTS, cookies `Secure`/`HttpOnly`, refus de
  démarrer sans `SECRET_KEY` ni `DATABASE_URL`.
- Session expirant après 30 min d'inactivité.
- Journal d'audit chaîné : toute modification directe en base est détectée.
