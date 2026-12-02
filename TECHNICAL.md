# Documentation technique — Crédit Scoring

Ce document explique les choix de conception. Installation : `README.md`.
Mise en production : `DEPLOYMENT.md`.

## 1. Vue d'ensemble

```
          OFFLINE (ponctuel)                         ONLINE (chaque demande)
┌──────────────────────────────┐        ┌──────────────────────────────────────────┐
│ src/train_pipeline.py         │        │ Agence (web) ─┐                           │
│  CSV → nettoyage → XGBoost    │ arte-  │ SI (API) ─────┴─▶ workflow.submit         │
│  monotone → métriques →       │ facts  │                    │                      │
│  seuils (appétit au risque) → │───────▶│        services.evaluate (PD, note, SHAP) │
│  profil de référence (PSI)    │        │        rules.evaluate_rules  (politique)  │
└──────────────────────────────┘        │        finance (mensualité, effort, EL)   │
                                         │                    ▼                      │
                                         │   CreditApplication  +  AuditEvent chaîné │
                                         │                    ▼                      │
                                         │   décision analyste ─▶ validation 4 yeux  │
                                         └──────────────────────────────────────────┘
```

## 2. Données et modèle

Jeu `data/credit_risk_dataset.csv` (32 581 lignes, cible `loan_status`,
taux de défaut 21,8 %). Le pipeline retire les aberrations manifestes
(âge > 100 ans, ancienneté > 60 ans) et les doublons ; les valeurs
manquantes restent `NaN`, gérées nativement par XGBoost.

Variables : âge, revenu, ancienneté emploi, montant, taux, ratio
prêt/revenu, ancienneté de l'historique de crédit, logement, objet,
cotation, défaut antérieur.

**Contraintes de monotonie** : le risque ne peut que croître avec le taux
d'intérêt et le ratio prêt/revenu, et décroître avec le revenu. Un modèle
non monotone pourrait produire des décisions économiquement absurdes
(« augmenter le taux améliore le score »), indéfendables face au régulateur.
Un test automatisé vérifie cette propriété.

**Seuils de décision** : dérivés d'un appétit au risque explicite
(`MAX_ACCEPTED_DEFAULT_RATE`, `MIN_REJECTED_DEFAULT_RATE`) et non fixés
arbitrairement.

**Artefacts** produits ensemble, donc toujours cohérents :

| Fichier | Contenu |
|---|---|
| `model.joblib` | Pipeline sklearn (OneHotEncoder + XGBoost) |
| `model_metadata.json` | Version, date, métriques, seuils, versions des librairies, SHA-256 du modèle |
| `policy.json` | Seuils `t_accept` / `t_reject` |
| `reference_profile.json` | Distributions de la population d'entraînement (déciles, modalités, score) pour le PSI |

## 3. Évaluation d'un dossier (`services.evaluate`)

1. Variables du modèle construites depuis la saisie ; `loan_percent_income`
   est **recalculé** (montant / revenu), jamais saisi.
2. PD → recommandation du modèle (seuils) et **note interne 1–10**
   (bornes de PD : 0,5 %, 1 %, 2 %, 3,5 %, 5 %, 8 %, 12 %, 20 %, 35 %).
3. Indicateurs financiers (`finance.py`, `Decimal`, arrondi `ROUND_HALF_UP`) :
   mensualité, coût des intérêts, taux d'effort, reste à vivre,
   perte attendue `PD × LGD × EAD` (LGD 45 %, valeur F-IRB créance non garantie).
4. Règles de politique (`rules.py`) :

| Code | Règle | Effet |
|---|---|---|
| R01 | Taux d'effort > 35 % / > 50 % | Examen / Refus |
| R02 | Reste à vivre < 800 €/mois | Examen |
| R03 | Âge en fin de prêt > 75 ans | Examen |
| R04 | Incident de paiement antérieur | Examen |
| R05 | Hors domaine de validité du modèle (montant > 35 k€ ou ratio > 0,83) | Examen |
| R06 | Montant > délégation analyste (25 k€) | Information (4 yeux) |

5. **Recommandation finale = la plus sévère** entre modèle et règles : une
   règle ne peut jamais assouplir le score.
6. Explicabilité SHAP (TreeExplainer) : principaux facteurs aggravants et
   atténuants, réutilisables pour communiquer les motifs au client.

Tous les seuils sont paramétrables par variables d'environnement
(`POLICY_*`, voir `.env.example`).

## 4. Workflow et contrôle interne (`workflow.py`)

| Statut | Signification |
|---|---|
| `PENDING_DECISION` | Scoré, en attente de décision analyste |
| `PENDING_VALIDATION` | Proposition soumise au contrôle des 4 yeux |
| `APPROVED` / `REJECTED` | Décision finale |

- Une **dérogation** = accorder un dossier « Défavorable » ou refuser un
  dossier « Favorable ». Elle part en validation, comme tout accord
  au-delà de la délégation analyste.
- Le validateur doit avoir la permission `validate_application` **et** être
  différent de l'auteur de la proposition (vérifié côté serveur).
- Refus et dérogations exigent une motivation (≥ 15 caractères).
- Les transitions se font sous `select_for_update` dans une transaction :
  pas de double décision concurrente.

## 5. Habilitations (`roles.py`)

| Rôle | Créer | Décider | Valider | Tableau de bord | Monitoring | Audit |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Analyste crédit | ✔ | ✔ | | ✔ | | |
| Risk manager | | | ✔ | ✔ | ✔ | |
| Auditeur | | | | ✔ | ✔ | ✔ |

Les groupes sont créés automatiquement après chaque `migrate`.

## 6. Journal d'audit (`AuditEvent`)

Chaque événement stocke `hash = SHA-256(contenu + hash précédent)`. Le
modèle interdit modification et suppression via l'ORM ; une altération
directe en base casse la chaîne et est détectée par
`python manage.py verify_audit_chain` (exécuté au démarrage du conteneur,
à planifier aussi quotidiennement) et affichée sur la page Journal d'audit.

Événements tracés : connexions (réussies, échouées — jamais le mot de
passe), déconnexions, création/scoring, consultation d'un dossier,
décision, validation, exports, appels API refusés.

## 7. Monitoring (`monitoring.py`)

- **PSI** par variable et sur le score, fenêtre glissante (30/90/365 j) :
  < 0,10 stable · 0,10–0,25 à surveiller · > 0,25 dérive.
- Répartition observée des recommandations vs attendue en validation.
- Taux de relèvement par les règles et taux de dérogation des analystes
  (alerte au-delà de 10 %).

## 8. API SI

```http
POST /api/v1/applications/
X-API-Key: <clé>
Content-Type: application/json

{"customer_reference": "CLT-000123", "age": 35, "annual_income": 48000,
 "monthly_charges": 200, "home_ownership": "MORTGAGE", "employment_length": 8,
 "credit_history_length": 9, "prior_default": false, "amount": 8000,
 "duration_months": 36, "interest_rate": 7.5, "purpose": "HOMEIMPROVEMENT",
 "loan_grade": "A"}
```

Réponse `201` avec `Location`, l'évaluation complète (PD, note,
recommandation, règles, SHAP, indicateurs financiers) et le statut.
Erreurs normalisées `{"error": {"code", "message", "fields"}}`.
`GET /api/v1/applications/<référence>/` renvoie l'état courant (utile pour
suivre la décision). L'ancien `POST /api/score/` reste disponible avec
les en-têtes `Deprecation` et `Link` vers la v1.

## 9. Interface

Templates Django + une feuille de style et un script maison
(`static/scoring/app.css`, `app.js`) : aucune dépendance CDN, ce qui permet
une CSP `script-src 'self'; style-src 'self'` sans exception. Les
graphiques sont dessinés en SVG à partir de données JSON (`json_script`).
Simulation de mensualité et de taux d'effort en direct dans le formulaire.

## 10. Reprise de l'historique v1

La migration `0004_banking_domain` convertit les anciens `ScoreHistory` en
dossiers (`source = LEGACY`, références `DOS-V1-…`) : durée conventionnelle
de 36 mois, charges reconstituées depuis le taux d'endettement déclaré.
Ces dossiers sont exclus du monitoring.
