# Application Flask pour le projet `ppprrrooo`

Cette application utilise `Flask`, `HTML` et `CSS`. Elle affiche une page d'accueil design avec un vrai modele 3D, puis une page d'analyse pour `K-means`, `CAH` et `Neural Network`.

## Fichiers principaux

- `app.py` : backend Flask
- `templates/` : pages HTML
- `static/css/styles.css` : design
- `static/models/stylized_anime_female_head.glb` : modele 3D actuellement integre

## Installation

```bash
pip install -r requirements.txt
```

## Lancement

```bash
python app.py
```

Puis ouvrir :

```text
http://127.0.0.1:5000/
```

## Performance

L'application utilise maintenant un cache local dans `.cache/` pour reutiliser les calculs deja effectues.
Cela accelere fortement les chargements suivants sans changer les resultats des algorithmes.

## Remplacer le modele 3D

1. Placez un autre fichier `.glb` dans `static/models/`
2. Modifiez `MODEL_FILE` dans `app.py`

Le fichier `women.blend1` n'etait pas directement exploitable dans le navigateur. Le fichier `stylized_anime_female_head.glb`, lui, est bien integre.
