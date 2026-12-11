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

Nous avancerons étape par étape. Les notebooks et dépendances seront ajoutés au moment où ils seront utiles.

## Dataset

Bitext Customer Support LLM Chatbot Training Dataset :
<https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset>

Les fichiers de données et les poids de modèles ne doivent pas être commités : ils sont ignorés par Git.
