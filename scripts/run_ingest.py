import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import API_KEY
from src.api_client import StatsAPIClient
from src.ingest import Ingestor


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    if not API_KEY:
        raise SystemExit("Falta THESTATSAPI_KEY en el entorno")
    client = StatsAPIClient()
    ing = Ingestor(client)
    _, matches = ing.run_full_ingest()
    ing.enrich_matches(matches)
    logging.info("Ingesta completada. Requests realizados: %d", client.request_count)


if __name__ == "__main__":
    main()
