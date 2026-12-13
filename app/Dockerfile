# Image de l'interface Streamlit. Elle ne contient pas le modèle :
# elle envoie les questions au conteneur vLLM par HTTP.
FROM python:3.12-slim

# Pas de fichiers .pyc, et les logs Python s'affichent tout de suite.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/code/src \
    BACKEND=vllm

WORKDIR /code

# Copier d'abord les dépendances : Docker garde cette couche en cache
# tant que app/requirements.txt ne change pas.
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt

COPY src/ src/
COPY app/ app/

# Ne pas tourner en root dans le conteneur.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
