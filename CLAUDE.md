# CLAUDE.md — EcomAssist LLM

## Objectif du projet
Créer un chatbot de service client e-commerce (commandes, paiements,
remboursements, livraisons, comptes). On adapte le modèle pré-entraîné
Qwen2.5-1.5B-Instruct au dataset Bitext avec LoRA puis QLoRA, on compare
les modèles (BLEU, ROUGE, BERTScore + évaluation humaine), on sert le modèle
final avec vLLM et on l'utilise dans une interface Streamlit dockerisée.
Le cahier des charges complet est dans `cahier_de_charge.pdf` (copie locale).

## Stack technique
- Python, Hugging Face `datasets` et `transformers`, PyTorch
- `peft` (LoRA), `trl` (SFTTrainer), `bitsandbytes` (4-bit / QLoRA)
- `evaluate` (BLEU, ROUGE, BERTScore)
- vLLM (serveur d'inférence), Streamlit (interface), Docker

## Structure des dossiers
```
app/                      Interface Streamlit (étape 5)
data/raw, data/processed  Données (non versionnées)
notebooks/                Notebooks guidés, un par étape
outputs/                  Adaptateurs, résultats, graphes (non versionnés)
src/customer_support_llm/
  data/                   Preprocessing (prepare_dataset.py)
  training/               Fine-tuning LoRA et QLoRA
  evaluation/             Métriques et comparaison
  inference/              Génération, client vLLM
tests/                    Tests unitaires
```

## Lancer le projet
```powershell
python -m pip install -r requirements.txt
python src\customer_support_llm\data\prepare_dataset.py   # étape 1
python -m unittest discover -s tests -v                    # tests
```
Les notebooks se lancent dans VS Code ou Jupyter. L'entraînement (étapes 3-4)
demande un GPU (Google Colab ou Kaggle si pas de GPU local).

## Règles de travail
- Mouad est débutant : expliquer simplement, en français, sans jargon non
  expliqué. Chaque mot technique est défini la première fois qu'il apparaît.
- Travailler en petites étapes. Avant de coder : dire en 2-3 lignes quoi et
  pourquoi. Après : expliquer les lignes importantes et donner le test exact.
- Attendre le « OK, next » de Mouad avant de passer à l'étape suivante.
- Si le cahier des charges n'est pas clair, poser la question au lieu de deviner.
- Ne jamais mettre de clé API ou de token dans le code : utiliser un fichier
  `.env` (ignoré par Git) et fournir un `.env.example` sans vraie valeur.
- Ne jamais committer de données, de poids de modèles ni de fichiers `.env`.
- Commits et PR sans mention de Claude (pas de ligne Co-Authored-By).
