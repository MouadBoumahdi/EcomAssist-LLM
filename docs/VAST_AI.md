# Entraîner le projet sur Vast.ai (pas à pas)

Vast.ai loue des ordinateurs avec un GPU NVIDIA, payés à l'heure. On s'en sert
pour les étapes qui demandent un GPU : LoRA, QLoRA et l'évaluation.

Mots utiles :
- **Instance** : la machine louée.
- **Template** : la configuration de départ de la machine (logiciels déjà installés).
- **Terminal** : la fenêtre où on tape des commandes.
- **tmux** : un programme qui garde tes commandes allumées même si tu fermes
  le navigateur ou si ta connexion coupe.

> **À retenir** : sur Vast, **Stop** met la machine en pause et garde tes
> fichiers (le stockage reste payant). **Destroy** efface tout, définitivement.
> Télécharge toujours `results_....zip` avant de cliquer sur Destroy.

---

## 1. Louer la machine

1. Crée un compte sur <https://vast.ai> et ajoute du crédit (10 à 20 $ suffisent).
2. Onglet **Templates** : choisis **PyTorch (Vast)**. Il contient déjà Python,
   PyTorch, CUDA (le logiciel qui permet à PyTorch d'utiliser le GPU) et Jupyter.
3. Règle **Disk Space** sur **40 Go** (modèle + dataset + résultats).
4. Onglet **Search** : prends une **RTX 3090** ou **RTX 4090** (24 Go de mémoire
   GPU), environ 0,20 à 0,40 $/h. Préfère une machine avec une bonne
   *reliability* (au-dessus de 98 %) et choisis le mode **On-demand**
   (le mode *Interruptible* est moins cher mais peut s'arrêter à tout moment).
5. Clique **Rent**. Dans **Instances**, attends que le bouton devienne **Open**.

Durée et coût approximatifs du travail complet : LoRA ~1 h, QLoRA ~1 à 1,5 h,
évaluation ~30 min, soit 1 à 2 $ au total.

## 2. Ouvrir un terminal

Clique **Open** : Jupyter s'ouvre dans le navigateur. Fais
**File > New > Terminal**. Toutes les commandes suivantes se tapent là.

## 3. Récupérer le projet et installer

```bash
cd /workspace
git clone https://github.com/MouadBoumahdi/EcomAssist-LLM.git
cd EcomAssist-LLM

# Vérifier que le GPU est visible
nvidia-smi

# Installer le reste, sans toucher au PyTorch de la machine
bash scripts/vast_setup.sh
```

La dernière ligne affichée doit finir par `GPU : True`.

Sur Vast, la commande Python s'appelle `python3` (pas `python`). N'utilise pas
`pip install -r requirements-train.txt` directement : pip pourrait remplacer
PyTorch par une version trop récente pour le CUDA de la machine, et remplir le
disque. `vast_setup.sh` l'en empêche.

Si ton dépôt GitHub est **privé**, `git clone` demande un identifiant : utilise
un *personal access token* GitHub comme mot de passe (jamais écrit dans un fichier
du projet).

### Token Hugging Face (facultatif)

Le modèle Qwen2.5 et le dataset Bitext sont publics : pas besoin de token.
Si tu veux en mettre un (téléchargements un peu plus rapides) :

```bash
cp .env.example .env
nano .env        # remplis HF_TOKEN=hf_..., puis Ctrl+O, Entrée, Ctrl+X
```

Le fichier `.env` reste sur la machine : il est ignoré par Git.

## 4. Essai rapide (5 à 10 minutes)

On vérifie que tout marche avant de payer des heures de GPU :

```bash
tmux new -s train          # ouvre une session tmux nommée "train"
QUICK_TEST=1 bash scripts/vast_train.sh
```

(Si `tmux` n'existe pas : `apt-get update && apt-get install -y tmux`.)

Le script fait les 5 étapes avec très peu de données. À la fin, il affiche
`Terminé` et crée un fichier `results_....zip`. Les résultats de l'essai sont
dans `outputs/quick_test/` : ils ne sont pas bons, c'est normal.

## 5. Entraînement complet

```bash
bash scripts/vast_train.sh
```

Tu peux maintenant fermer l'onglet : grâce à tmux, l'entraînement continue.
Pour revenir voir où il en est : rouvre un terminal et tape

```bash
tmux attach -t train
```

Pour quitter tmux **sans arrêter** l'entraînement : `Ctrl+B`, puis la touche `D`.

Le script saute les étapes déjà finies. Exemple : si LoRA est terminé et que
QLoRA plante, relancer la même commande reprend directement à QLoRA.

### Si la machine ou l'entraînement s'arrête au milieu

Une sauvegarde (*checkpoint*) est faite toutes les 200 étapes dans
`outputs/.../checkpoints/`. Pour repartir de la dernière au lieu de zéro :

```bash
RESUME=1 bash scripts/vast_train.sh
```

## 6. Récupérer les résultats

Le zip contient les adaptateurs LoRA et QLoRA, les résumés d'entraînement
(`training_summary.json`) et l'évaluation (métriques, graphe, feuille
d'évaluation humaine). Les checkpoints n'y sont pas (trop lourds, inutiles).

Dans Jupyter, panneau de gauche : va dans `/workspace/EcomAssist-LLM`,
clic droit sur `results_....zip` > **Download**.

Sur ton PC, dézippe-le **à la racine du projet** : les dossiers
`outputs/lora_qwen2.5_1.5b/adapter`, `outputs/qlora_qwen2.5_1.5b/adapter` et
`outputs/evaluation` arrivent à l'endroit où l'application et les notebooks
les attendent.

## 7. Arrêter de payer

1. Vérifie que le zip est bien sur ton PC et qu'il s'ouvre.
2. Dans **Instances**, clique **Destroy** (icône poubelle).

Un **Stop** seul continue à facturer le disque. Ne garde la machine en Stop
que si tu comptes la relancer bientôt.

## Utiliser les notebooks sur Vast (optionnel)

Les notebooks 03, 04 et 05 marchent aussi dans le Jupyter de Vast. Pour un
vrai entraînement, mets `QUICK_TEST = False` dans la cellule de réglages.
Mais le script est plus sûr : un notebook peut perdre sa progression si le
navigateur se ferme, le script dans tmux non.
