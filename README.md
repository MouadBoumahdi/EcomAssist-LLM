# Chatbot intelligent de service client

Projet pédagogique de fine-tuning d'un modèle de langage pour répondre aux demandes de service client e-commerce, à partir du dataset Bitext et de Qwen2.5-1.5B-Instruct.

## Structure du projet

```text
.
├── app/                         # Interface Streamlit (étape 5)
├── data/
│   ├── raw/                     # Dataset téléchargé, non versionné
│   └── processed/               # Dataset nettoyé, non versionné
├── notebooks/                   # Exploration et expérimentations guidées
├── outputs/                     # Résultats et adaptateurs entraînés, non versionnés
├── src/customer_support_llm/
│   ├── data/                    # Chargement et preprocessing
│   ├── evaluation/              # Métriques et comparaison des modèles
│   ├── inference/               # Génération et intégration vLLM
│   └── training/                # Fine-tuning LoRA et QLoRA
└── tests/                       # Tests ciblés du code
```

## Parcours du projet

1. Explorer et préparer le dataset.
2. Charger le modèle de base et étudier son tokenizer et son chat template.
3. Entraîner et évaluer un adaptateur LoRA.
4. Entraîner et comparer une version QLoRA en 4 bits.
5. Servir le modèle avec vLLM et créer l'interface Streamlit/Docker.

Nous avancerons étape par étape avec des notebooks guidés. Les dépendances des
notebooks sont listées dans `requirements.txt`.

## Étape 1 — Explorer et préparer les données

Installe les dépendances depuis la racine du projet, puis lance :

```powershell
python -m pip install -r requirements.txt
python src\customer_support_llm\data\prepare_dataset.py
```

Si `python` n'est pas reconnu dans le terminal Windows, sélectionne
l'interpréteur Python dans VS Code, puis ouvre un nouveau terminal.

Le script télécharge le dataset via Hugging Face Datasets et le tokenizer Qwen.
Il produit un rapport `data/processed/dataset_report.json`, des fichiers JSONL
et un dataset Hugging Face dans `data/processed/bitext_chat`, avec les messages
et le texte formaté par le chat template Qwen. Le split est reproductible
(seed `42`), approximativement 80/10/10 et stratifié par intention. Les
questions normalisées répétées restent dans le même split pour limiter les
fuites de données. Le nettoyage normalise Unicode et espaces, sans corriger
les fautes ni modifier la casse.

Sur le jeu téléchargé (26 872 exemples), aucun champ requis n'est vide et aucune
ligne entière n'est dupliquée. Il y a 11 catégories et 27 intentions. Certaines
questions normalisées ont plusieurs réponses : elles sont conservées et
regroupées dans un seul split plutôt que supprimées. Avec la seed par défaut,
les fichiers contiennent 21 518 exemples d'entraînement, 2 693 de validation
et 2 661 de test.

Le notebook [01_data_preparation_basics.ipynb](./notebooks/01_data_preparation_basics.ipynb)
explique les notions de base (lignes, colonnes, valeurs manquantes, doublons,
splits) et explore, nettoie et découpe les données avec les mêmes fonctions que
le script, en vérifiant qu'aucune question répétée ne traverse deux splits. La
tokenisation Qwen et le chat template sont présentés dans le notebook de
l'étape 2 ; les fichiers prêts pour le modèle sont produits par le script.

Pour lancer les tests ciblés :

```powershell
python -m unittest discover -s tests -v
```

## Étape 2 — Transformers et modèle de base

Le notebook [02_transformers_theory_and_base_model.ipynb](./notebooks/02_transformers_theory_and_base_model.ipynb)
explique les concepts Transformer avec de petits exemples, puis propose de
charger et tester Qwen2.5-1.5B-Instruct. Le téléchargement des poids, plusieurs
gigaoctets, est isolé dans les dernières cellules.

## Étape 3 — Fine-tuning LoRA

Le notebook [03_lora_fine_tuning.ipynb](./notebooks/03_lora_fine_tuning.ipynb)
explique LoRA avec de petits exemples, prépare les données au format
prompt/réponse, entraîne un adaptateur LoRA sur Qwen2.5-1.5B-Instruct, trace
les courbes de loss et compare les réponses avant et après l'entraînement.
Une option `QUICK_TEST` permet un essai de quelques minutes avant
l'entraînement complet.

Cette étape demande `peft`, `trl>=0.20` et `accelerate`, ainsi qu'un GPU
NVIDIA (ou Google Colab / Kaggle). Le même entraînement se lance aussi depuis
le terminal, après l'étape 1 :

```powershell
python -m pip install "peft>=0.13" "trl>=0.20" "accelerate>=1.0" matplotlib
python src\customer_support_llm\training\train_lora.py
```

Pour un essai rapide :

```powershell
python src\customer_support_llm\training\train_lora.py --max-train-samples 400 --max-steps 25 --eval-steps 10 --output-dir outputs\lora_quick_test
```

Réglages par défaut : rang LoRA 16, alpha 32, dropout 0,05 sur les couches
d'attention et du MLP, 1 epoch, taux d'apprentissage 2e-4, batch effectif 16
(4 × 4), 512 tokens maximum. Le modèle apprend uniquement la réponse de
l'assistant, avec un message *system* fixe réutilisé à l'inférence.
L'adaptateur est enregistré dans `outputs/lora_qwen2.5_1.5b/adapter`, avec un
résumé `training_summary.json` (non versionnés).

## Étape 4 — Fine-tuning QLoRA

Le notebook [04_qlora_fine_tuning.ipynb](./notebooks/04_qlora_fine_tuning.ipynb)
explique la quantification 4 bits avec de petits exemples, charge
Qwen2.5-1.5B-Instruct en 4 bits (format NF4 avec double quantification),
entraîne un adaptateur LoRA par-dessus avec **les mêmes réglages qu'à l'étape
3**, puis compare LoRA et QLoRA : loss, durée et mémoire GPU maximale.

Cette étape demande `bitsandbytes` et un GPU NVIDIA (ou Google Colab / Kaggle).
Depuis le terminal :

```powershell
python src\customer_support_llm\training\train_qlora.py
```

Pour un essai rapide :

```powershell
python src\customer_support_llm\training\train_qlora.py --max-train-samples 400 --max-steps 25 --eval-steps 10 --output-dir outputs\qlora_quick_test
```

La seule différence avec LoRA est l'optimiseur `paged_adamw_8bit`, qui garde
son état en 8 bits. L'adaptateur est enregistré dans
`outputs/qlora_qwen2.5_1.5b/adapter`. Le résumé `training_summary.json`
(LoRA et QLoRA) contient maintenant aussi `training_minutes` et
`peak_gpu_memory_gb`.

## Étape 4 (suite) — Évaluation et comparaison

Le notebook [05_evaluation_and_comparison.ipynb](./notebooks/05_evaluation_and_comparison.ipynb)
explique BLEU, ROUGE et BERTScore avec de petits exemples, fait répondre les
trois modèles (base, LoRA, QLoRA) aux **mêmes 200 questions de test**
(seed `42`, génération gloutonne), calcule les métriques, les compare par
catégorie, puis prépare une **évaluation humaine à l'aveugle** : une feuille
CSV où les réponses sont mélangées et notées de 1 à 5 (pertinence,
exactitude, ton).

Le même travail (sans la notation humaine) se lance depuis le terminal, avec
un GPU :

```powershell
python src\customer_support_llm\evaluation\evaluate_models.py --num-samples 200
```

Options : `--models base lora` pour certains modèles seulement,
`--no-bertscore` pour aller plus vite, `--overwrite` pour régénérer les
réponses. Les réponses déjà enregistrées sont réutilisées. Les résultats vont
dans `outputs/evaluation/` : `predictions_<modèle>.jsonl`, `metrics.csv`,
`metrics.json`, `metrics.png`, `human_eval_sheet.csv` et `human_eval_key.csv`.
BERTScore utilise `distilbert-base-uncased` par défaut (plus rapide) ;
`--bertscore-model roberta-large` donne la valeur habituelle des articles.

## Dataset

Bitext Customer Support LLM Chatbot Training Dataset :
<https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset>

Les fichiers de données et les poids de modèles ne doivent pas être commités : ils sont ignorés par Git.
