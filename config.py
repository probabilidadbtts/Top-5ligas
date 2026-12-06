import os
from pathlib import Path

# Base URL correcta según la documentación oficial
BASE_URL = "https://api.thestatsapi.com/api"

API_KEY = os.getenv("THESTATSAPI_KEY", "")

# Scale plan: 1000 req/min → usamos 900 como margen de seguridad
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "900"))
RATE_LIMIT_PER_SEC = RATE_LIMIT_PER_MIN / 60.0

COMPETITIONS = {
    "premier_league": "comp_3039",
    "laliga": "comp_8814",
    "bundesliga": "comp_4643",
    "serie_a": "comp_5840",
    "ligue_1": "comp_0256",
}

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))

for d in (RAW_DIR, PROCESSED_DIR, CACHE_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
