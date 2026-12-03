# Conteneur de l'agent HyTE (M1 a M5, M7 a M9).
#
# Le controleur Ryu a son propre conteneur (docker/Dockerfile.controller) :
# Ryu 4.34 exige Python 3.9 et une boucle eventlet, incompatibles avec les
# versions recentes de PyTorch. C'est la raison de la separation en deux
# processus (conception, section II.1).

FROM python:3.11-slim

LABEL org.opencontainers.image.title="HyTE agent" \
      org.opencontainers.image.description="Agent hybride d'ingenierie de trafic SDN"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=2

WORKDIR /app

# dependances d'abord : la couche est mise en cache tant qu'elles ne bougent pas
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.15.0 \
        --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY hyte/ ./hyte/
COPY configs/ ./configs/
COPY scripts/ ./scripts/

# utilisateur non privilegie (moindre privilege : seul Mininet tourne en root)
RUN useradd --create-home --uid 1000 hyte \
 && mkdir -p /data /app/results \
 && chown -R hyte:hyte /app /data
USER hyte

VOLUME ["/data"]
ENV HYTE_DATA_DIR=/data

ENTRYPOINT ["python", "-m", "hyte.cli"]
CMD ["demo"]
