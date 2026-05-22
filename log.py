import logging
from logging.handlers import RotatingFileHandler
import os


# Chemin absolu du dossier logs, toujours relatif à ce fichier
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

LOG_FILE = os.path.join(LOG_DIR, "app.log")

# Configuration du logger
logger = logging.getLogger("app_logger")
logger.setLevel(logging.INFO)

# Rotation automatique (5 fichiers max de 1 Mo chacun)
handler = RotatingFileHandler(
    LOG_FILE,
    maxBytes=1_000_000,
    backupCount=5,
    encoding="utf-8"
)

# Format des logs
formatter = logging.Formatter(
    "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
handler.setFormatter(formatter)

# Éviter les doublons si déjà configuré
if not logger.hasHandlers():
    logger.addHandler(handler)
    logger.propagate = False
