import json
import logging

from config import COMPETITIONS, RAW_DIR
from src.api_client import StatsAPIClient

logger = logging.getLogger(__name__)


class Ingestor:
    def __init__(self, client: StatsAPIClient):
        self.client = client

    def fetch_seasons(self, competition_id: str) -> list:
        return self.client.get(f"/football/competitions/{competition_id}/seasons").get("data", []) or []

    def fetch_finished_matches(self, competition_id: str, season_id: str) -> list:
        return self.client.get_all_pages(
            "/football/matches",
            {"competition_id": competition_id, "season_id": season_id, "status": "finished"},
        )

    def fetch_match_stats(self, match_id: str) -> dict:
        try:
            return self.client.get(f"/football/matches/{match_id}/stats").get("data", {}) or {}
        except Exception as e:
            logger.warning("stats failed %s: %s", match_id, e)
            return {}

    def fetch_match_odds(self, match_id: str) -> dict:
        try:
            return self.client.get(f"/football/matches/{match_id}/odds").get("data", {}) or {}
        except Exception as e:
            logger.warning("odds failed %s: %s", match_id, e)
            return {}

    def run_full_ingest(self):
        all_seasons = {}
        all_matches = []
        for league, comp_id in COMPETITIONS.items():
            seasons = self.fetch_seasons(comp_id)
            all_seasons[league] = {"competition_id": comp_id, "seasons": seasons}
            for season in seasons:
                sid = season.get("season_id") or season.get("id")
                if not sid:
                    continue
                logger.info("Fetching matches %s / %s", league, sid)
                matches = self.fetch_finished_matches(comp_id, sid)
                for m in matches:
                    m["_competition_id"] = comp_id
                    m["_season_id"] = sid
                    m["_league"] = league
                all_matches.extend(matches)

        (RAW_DIR / "seasons.json").write_text(json.dumps(all_seasons, indent=2), encoding="utf-8")
        (RAW_DIR / "matches.json").write_text(json.dumps(all_matches, indent=2), encoding="utf-8")
        logger.info("Ingested %d matches", len(all_matches))
        return all_seasons, all_matches

    def enrich_matches(self, matches: list) -> list:
        enriched = []
        total = len(matches)
        for i, m in enumerate(matches):
            mid = m.get("match_id") or m.get("id")
            if not mid:
                continue
            stats = self.fetch_match_stats(mid) if m.get("xg_available", True) else {}
            odds = self.fetch_match_odds(mid) if m.get("odds_available", True) else {}
            m["_stats"] = stats
            m["_odds"] = odds
            enriched.append(m)
            if (i + 1) % 100 == 0:
                logger.info("Enriched %d/%d", i + 1, total)
        (RAW_DIR / "matches_enriched.json").write_text(json.dumps(enriched), encoding="utf-8")
        return enriched
