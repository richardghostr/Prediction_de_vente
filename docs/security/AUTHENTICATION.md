# Authentification et exploitation des comptes

## Bootstrap et récupération

Aucun compte, mot de passe ou secret administrateur par défaut n’est créé. Sur l’hôte de confiance, lancer la commande interactive de bootstrap une seule fois :

```powershell
python -m src.security.cli bootstrap-platform-admin
```

Le programme demande email, nom et mot de passe sans l’inscrire dans les arguments shell. Le platform admin n’obtient pas automatiquement accès aux données commerciales.

Réinitialisation de mot de passe depuis la console locale de confiance :

```powershell
python -m src.security.cli reset-password
```

Cette action révoque les sessions existantes. La récupération n’envoie pas de courriel et ne peut pas être déclenchée depuis une route publique. Protéger l’accès console et vérifier la personne avant exécution.

## Invitation et onboarding

Un org-admin crée un lien avec email et rôle Viewer/Analyst/Org Admin. Le token aléatoire est conservé hashé, utilisable une fois, et expire sous 72 h. Le navigateur affiche le lien une seule fois et le destinataire crée son mot de passe à l’acceptation. Horizon ne l’envoie pas par email : transmettre uniquement au destinataire via un canal d’entreprise approprié, éviter tickets/logs/public chat, et ne pas réutiliser le lien.

Aucune inscription publique n’existe. Les comptes désactivés, memberships retirés ou changements de rôle révoquent les sessions pertinentes; les autorisations sont relues côté serveur à chaque appel.

## Cookies, CSRF et durée

| Cookie | Propriétés |
|---|---|
| `horizon_session` | Opaque; HttpOnly; Path `/`; SameSite Lax; Secure selon `HORIZON_COOKIE_SECURE`; 12 h max |
| `horizon_csrf` | Aléatoire lié à la session côté DB; non HttpOnly pour que le client le copie dans `X-CSRF-Token`; Path `/`; SameSite Lax; Secure selon config; 12 h max |

Inactivité max 30 min. Les mutations protégées exigent cookie + en-tête CSRF concordants et un token valide en DB. Origin cross-host est rejeté lorsqu’il est présent. HTTPS et `Secure=1` sont obligatoires en production. SameSite n’est pas l’unique contrôle CSRF.

## Configuration

- `HORIZON_ENV=production` : mode sécurisé. L’application refuse `HORIZON_COOKIE_SECURE=0` ou une `HORIZON_ALLOWED_HOSTS` vide.
- `HORIZON_COOKIE_SECURE=1` : requis en HTTPS; le mode local Compose d’exemple utilise `0` et ne doit pas être exposé publiquement.
- `HORIZON_ALLOWED_HOSTS=app.example.com,api.example.com` : noms explicites; `*` et liste vide sont refusés quand le middleware est activé.
- `HORIZON_SECURITY_DB` : chemin absolu optionnel; sinon base sous `WORKSPACES_DIR`. La base et ses sauvegardes contiennent des métadonnées sensibles même si les mots de passe sont hashés.
- `HORIZON_ENFORCE_TRAINING_CONTEXT=1` : obligatoire en production. Valeur `0` est autorisée seulement en test/développement.
- `HORIZON_MAX_ORGANIZATION_STORAGE_BYTES` : quota de fichiers réguliers par organisation (20 Gio par défaut dans Compose).
- `HORIZON_MAX_UPLOAD_BYTES` : plafond de dépôt HTTP (256 Mio par défaut; maximum configurable 4 Gio).
- `HORIZON_MAX_UNZIPPED_ARCHIVE_BYTES` : plafond cumulé déclaré décompressé ZIP/XLSX par dépôt (512 Mio par défaut; maximum 4 Gio); les flux ZIP sont également comptés pendant leur lecture effective.
- `HORIZON_MAX_IMPORT_TEMP_BYTES` : plafond des octets décompressés écrits dans le répertoire temporaire d'un import (768 Mio par défaut; maximum 4 Gio).
- `HORIZON_MAX_ARCHIVE_ENTRIES`, `HORIZON_MAX_UPLOAD_PARTS`, `HORIZON_MAX_FORM_FIELDS` : cardinalités bornées (10 000, 10 000, 100 par défaut).
- Limites structurelles codées dans `src/workspace/assemble.py` (non configurables par variables) : 64 feuilles XLSX, 1 000 000 lignes, 200 colonnes, 5 000 000 cellules et 16 384 caractères par cellule; les lignes/cellules sont comptées avant conversion en DataFrame.
- Les archives imbriquées sont limitées à deux niveaux; ratio de compression maximal 200 (avec seuils d’application par archive et membre). Les dimensions déclarées XLSX ne sont pas fiables : les feuilles sont remises en dimensions dynamiques et les octets ZIP sont comptés pendant leur lecture réelle.
- `HORIZON_IMPORT_MEMORY_BYTES` : plafond mémoire dur par processus d'assemblage/import (2 Gio par défaut, 512 Mio à 8 Gio). Linux l'applique avec `RLIMIT_AS`; Windows assigne le processus suspendu à un Job Object mémoire avant de le reprendre; si l'OS refuse la limite, l'import échoue fermé.
- `HORIZON_IMPORT_TIMEOUT_SECONDS` : limite murale du traitement isolé (300 s par défaut; maximum 3 600 s). Linux ajoute un plafond `RLIMIT_CPU`; Windows applique la limite murale depuis le parent, sans plafond CPU Job Object distinct.
- Un seul processus d'import lourd est autorisé à la fois par volume de workspaces; un second reçoit HTTP 409. Linux transmet le descripteur flock au worker pour conserver le verrou après perte du parent; sous Windows le Job Object kill-on-close termine le worker si le parent disparaît. Les temporaires sont isolés sous `.horizon-import-temp`, supprimés en fin d’appel et les dossiers orphelins sont purgés au prochain import.

Ces limites mémoire/temps sont distinctes des limites d’entrée et de volume disque. La suite CSV et XLSX matérialise encore des DataFrames complets; la limite OS est la barrière pour les cas de matérialisation. Le benchmark synthétique ne mesure pas la consommation cgroup ni la mémoire totale incluant le parent API.

Le code limite les échecs à 10 par bucket sur 15 minutes. Les buckets utilisent l’email normalisé et le peer TCP. Les headers `X-Forwarded-For` ne sont pas acceptés comme identité IP; configurer l’edge/proxy sans inventer une confiance côté application.

## Limites

Pas de MFA, SSO, récupération e-mail ou livraison automatique d’invitation. La réinitialisation repose sur un opérateur de confiance. Les sessions sont stockées en SQLite mono-hôte; déploiement multi-hôte non supporté.
