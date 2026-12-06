import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Optional

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception
from requests.exceptions import HTTPError

from config import BASE_URL, API_KEY, CACHE_DIR, RATE_LIMIT_PER_SEC

logger = logging.getLogger(__name__)


class RateLimiter:
    """Token bucket a rate_per_sec."""

    def __init__(self, rate_per_sec: float):
        self.rate = rate_per_sec
        self.tokens = rate_per_sec
        self.last = time.monotonic()
        self.lock = threading.Lock()

    def acquire(self):
        with self.lock:
            now = time.monotonic()
            self.tokens = min(self.rate, self.tokens + (now - self.last) * self.rate)
            self.last = now
            if self.tokens < 1:
                time.sleep((1 - self.tokens) / self.rate)
                self.tokens = 0
                self.last = time.monotonic()
            else:
                self.tokens -= 1


def _should_retry(exc: Exception) -> bool:
    """Solo reintentar 5xx y 429; nunca 4xx permanentes (401/403/404)."""
    if isinstance(exc, HTTPError) and exc.response is not None:
        return exc.response.status_code >= 500 or exc.response.status_code == 429
    return isinstance(exc, requests.RequestException)


class StatsAPIClient:
    def __init__(self, base_url: str = BASE_URL, api_key: str = API_KEY, cache_dir: Path = CACHE_DIR):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.cache_dir = cache_dir
        self.session = requests.Session()
        # Autenticación correcta: Bearer token
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "statsapi-ml/1.0",
        })
        self.rate_limiter = RateLimiter(RATE_LIMIT_PER_SEC * 0.9)
        self.request_count = 0

    def _cache_path(self, path: str, params: dict) -> Path:
        key = path + "?" + json.dumps(params, sort_keys=True, default=str)
        h = hashlib.sha256(key.encode()).hexdigest()[:24]
        return self.cache_dir / f"{h}.json"

    def _read_cache(self, path: str, params: dict) -> Optional[dict]:
        p = self._cache_path(path, params)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None
        return None

    def _write_cache(self, path: str, params: dict, data: dict):
        self._cache_path(path, params).write_text(json.dumps(data), encoding="utf-8")

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=20),
        retry=retry_if_exception(_should_retry),
    )
    def _request(self, path: str, params: dict) -> dict:
        self.rate_limiter.acquire()
        r = self.session.get(f"{self.base_url}{path}", params=params, timeout=45)
        self.request_count += 1
        if r.status_code == 429:
            time.sleep(5)
            raise requests.RequestException("Rate limited")
        r.raise_for_status()
        return r.json()

    def get(self, path: str, params: Optional[dict] = None, use_cache: bool = True) -> dict:
        params = params or {}
        if use_cache:
            cached = self._read_cache(path, params)
            if cached is not None:
                return cached
        data = self._request(path, params)
        if use_cache:
            self._write_cache(path, params, data)
        return data

    def get_all_pages(self, path: str, params: Optional[dict] = None, per_page: int = 100) -> list:
        params = dict(params or {})
        params["per_page"] = per_page
        out, page = [], 1
        while True:
            params["page"] = page
            data = self.get(path, params)
            items = data.get("data", [])
            if isinstance(items, dict):
                items = items.get("items", [])
            out.extend(items or [])
            meta = data.get("meta") or {}
            total = meta.get("total_pages")
            if not total or page >= total:
                break
            page += 1
        return out
