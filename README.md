# VMS AI Search

Ce projet ajoute de l'intelligence artificielle à Milestone XProtect. Il permet de :

- **surveiller les caméras en direct** et envoyer des alarmes dans XProtect ;
- **chercher dans des vidéos avec une description en texte**, par exemple `person in dark clothing` (les recherches se font en anglais).

## Fonctionnement

```
Alertes en direct
Caméra -> image -> YOLO + suivi -> filtre -> alarme XProtect

Recherche
Vidéo -> images -> YOLO + suivi -> découpe des objets -> CLIP -> FAISS
Texte -> CLIP -> comparaison dans FAISS -> résultats
```

- **YOLO11 (large)** détecte les objets.
- **BoT-SORT** donne un numéro de suivi à chaque objet.
- **CLIP** transforme les images et le texte en nombres comparables.
- **FAISS** stocke ces nombres et trouve les plus proches.

## Structure du projet

| Fichier | Rôle |
|---|---|
| `xprotect_client.py` | Connexion à XProtect, caméras, images, alarmes |
| `detector.py` | Détection et suivi des objets |
| `embedder.py` | Création des vecteurs CLIP |
| `appearance.py` | Couleurs et description courte |
| `vector_store.py` | Sauvegarde et recherche avec FAISS |
| `indexer.py` | Indexation d'une vidéo |
| `main.py` | API et page de recherche (FastAPI) |
| `LiveLoop.py` | Surveillance en direct et alarmes |
| `test_xprotect.py` | Test de la connexion à XProtect |

## Installation

Prérequis : Python 3.12 ou plus récent, Git et un serveur XProtect avec l'API Gateway activée.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install lap
```

Au premier lancement, les modèles YOLO et CLIP sont téléchargés automatiquement.

## Configuration

Créez un fichier `.env` à la racine du projet :

```
XPROTECT_URL=http://ADRESSE_DU_SERVEUR:8081
XPROTECT_USERNAME=votre_utilisateur
XPROTECT_PASSWORD=votre_mot_de_passe
XPROTECT_ANALYTICS_PORT=9090
```

Options de `LiveLoop.py` :

| Variable | Valeur par défaut | Rôle |
|---|---|---|
| `POLL_INTERVAL_SECONDS` | 2 | Pause entre deux images d'une caméra |
| `DETECTION_COOLDOWN` | 10 | Délai minimum entre deux alarmes par caméra |
| `MIN_CONFIDENCE` | 0.5 | Confiance minimale de détection |
| `TARGET_LABELS` | `person,car,truck,cell phone,bottle` | Objets à signaler |
| `EMBED_DETECTIONS` | false | Indexer aussi les objets signalés |

## Configuration de XProtect

Dans Management Client :

1. **Tools > Options > Analytics Events** : activez les événements et autorisez l'adresse de votre PC (port 9090).
2. **Rules and Events > Analytics Events** : créez un événement nommé exactement `AI Detection`.
3. **Alarms > Alarm Definitions** : créez une alarme déclenchée par `AI Detection` et choisissez les caméras.

Les alarmes apparaissent ensuite dans l'Alarm Manager de Smart Client.

## Utilisation

Tester la connexion :

```bash
python test_xprotect.py
```

Lancer la surveillance en direct :

```bash
python LiveLoop.py
```

Lancer l'application de recherche :

```bash
uvicorn main:app
```

Puis ouvrez `http://127.0.0.1:8000/search-visual`.

Pour indexer une vidéo, ouvrez `http://127.0.0.1:8000/docs` et utilisez `POST /index` :

```json
{
  "video_path": "ma_video.mp4",
  "camera_id": "cam1",
  "frame_interval_seconds": 5
}
```

## Limites actuelles

- Les dates des vidéos indexées sont fictives (à partir du 15 janvier 2024).
- Avec plusieurs caméras, le suivi est partagé et les numéros peuvent se mélanger.
- Après `POST /clear-index`, redémarrez le serveur avant de réindexer.
- L'API n'a pas d'authentification et la vérification SSL est désactivée : à utiliser uniquement dans un environnement de test.
