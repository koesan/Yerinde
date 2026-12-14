"""Download a product page like a person in a browser would.

1. HTTP with a real Chrome TLS/HTTP2 fingerprint and Chrome headers (curl_cffi): most shops send the full
   product data (JSON-LD, embedded state) in the first HTML -> 1-3 s, no browser needed.
2. When the shop answers with a JavaScript check (Akamai "bm-verify", Cloudflare "Just a moment", an
   interstitial) a real headless Chromium (patchright) opens the page with a persistent profile, Turkish
   locale/time zone, a common window size and human pacing (pointer moves, gradual scrolling, pauses) and
   waits until the page settles. That is what a visitor's browser does; nothing is solved or bypassed.
3. A CAPTCHA or a hard block is reported as such (FetchBlocked): the user then sends the page from their own
   browser with the "Oda3D'ye ekle" bookmark (the page is already open there), see /api/products/from-page.

Polite by design: one page per user request, a per-site pause between requests, cached results.
"""

from __future__ import annotations

import os
import random
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

ACCEPT_LANGUAGE_TR = "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7"
ACCEPT_LANGUAGE_EN = "en-US,en;q=0.9"
ACCEPT_LANGUAGE = ACCEPT_LANGUAGE_TR


def _language_for(site: str) -> str:
    if site.endswith(".tr") or site in {"trendyol.com", "hepsiburada.com"}:
        return ACCEPT_LANGUAGE_TR
    return ACCEPT_LANGUAGE_EN
MIN_GAP_S = (2.0, 4.5)        # pause between two requests to the same site (random in this range)
CACHE_TTL_S = 30 * 60

_CHALLENGE = re.compile(
    r"bm-verify|_sec/verify\?provider=interstitial|Just a moment\.\.\.|cf-chl-|challenge-platform|"
    r"/cdn-cgi/challenge|px-captcha|_pxCaptcha|captcha-delivery|geo\.captcha|Robot Check|"
    r"api-services-support@amazon\.com|validateCaptcha|Enter the characters you see below|"
    r"Lütfen robot olmadığınızı|Pardon Our Interruption|Access Denied</title>|Request unsuccessful\. Incapsula",
    re.I,
)
_CAPTCHA = re.compile(r"captcha|Robot Check|robot olmadığınızı|Enter the characters", re.I)


class FetchBlocked(RuntimeError):
    """The shop wants a CAPTCHA / blocks automated visits: use the browser bookmark instead."""


@dataclass
class Page:
    url: str           # final URL after redirects
    html: str
    via: str           # "http" | "browser" | "client"
    status: int = 200


_last_hit: dict[str, float] = {}
_site_locks: dict[str, threading.Lock] = {}
_cache: dict[str, tuple[float, Page]] = {}
_lock = threading.Lock()
_sessions: dict[str, object] = {}


def site_of(url: str) -> str:
    host = urlparse(url).hostname or ""
    parts = host.split(".")
    # www.amazon.com.tr -> amazon.com.tr ; www.trendyol.com -> trendyol.com
    if len(parts) >= 3 and parts[-2] in ("com", "co", "net", "org"):
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _pace(site: str) -> None:
    with _lock:
        lk = _site_locks.setdefault(site, threading.Lock())
    with lk:
        gap = random.uniform(*MIN_GAP_S)
        wait = _last_hit.get(site, 0) + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_hit[site] = time.time()


def http_session(site: str):
    """One cookie jar per site, like one browser tab per shop (cookies from the first visit are kept)."""
    from curl_cffi import requests

    with _lock:
        s = _sessions.get(site)
        if s is None:
            s = requests.Session(impersonate="chrome", timeout=25)
            s.headers.update({"Accept-Language": _language_for(site)})
            _sessions[site] = s
        return s


_BLOCK_TITLE = re.compile(r"Just a moment|Robot Check|Access Denied|Attention Required|Pardon Our Interruption|"
                          r"Üzgünüz|Bir dakika|Security check|Güvenlik", re.I)


def looks_blocked(status: int, html: str) -> bool:
    """A check / block page instead of the product (real pages are large and have a normal title)."""
    if status in (403, 429) or status >= 500:
        return True
    if len(html) < 30000:  # check pages are small
        return len(html) < 1500 or bool(_CHALLENGE.search(html))
    m = re.search(r"<title[^>]*>(.*?)</title>", html[:80000], re.S | re.I)
    if m and _BLOCK_TITLE.search(m.group(1)):
        return True
    return 'action="/errors/validateCaptcha"' in html or "captcha-delivery.com" in html[:50000]


def fetch_http(url: str) -> Page:
    site = site_of(url)
    _pace(site)
    s = http_session(site)
    r = s.get(url, headers={
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
        "Referer": "https://www.google.com/",
        "Upgrade-Insecure-Requests": "1",
    }, allow_redirects=True)
    return Page(url=str(r.url), html=r.text, via="http", status=r.status_code)


def get_bytes(url: str, referer: str | None = None, timeout: float = 25) -> bytes:
    """Images and JSON from the same site session (same cookies/fingerprint as the page)."""
    s = http_session(site_of(referer or url))
    r = s.get(url, headers={"Referer": referer or url,
                            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8"}, timeout=timeout)
    r.raise_for_status()
    return r.content


def get_json(url: str, referer: str | None = None, headers: dict | None = None, timeout: float = 25):
    s = http_session(site_of(referer or url))
    r = s.get(url, headers={"Referer": referer or url, "Accept": "application/json", **(headers or {})},
              timeout=timeout)
    r.raise_for_status()
    return None if r.status_code == 204 else r.json()


# ------------------------------------------------------------------ real browser (JavaScript checks)

_browser_lock = threading.Lock()
VIEWPORTS = [(1366, 768), (1440, 900), (1536, 864), (1920, 1080), (1280, 800)]


def _profile_dir() -> Path:
    from ..server import DATA  # lazy: the server module defines the data folder

    p = Path(os.environ.get("ODA3D_BROWSER_PROFILE", DATA / "browser-profile"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _human_pause(a: float = 0.4, b: float = 1.3) -> None:
    time.sleep(random.uniform(a, b))


def fetch_browser(url: str, log=print, timeout_s: float = 45) -> Page:
    """Open the page in headless Chromium with human pacing; wait out JavaScript checks."""
    try:
        from patchright.sync_api import sync_playwright
    except ImportError as exc:  # pragma: no cover
        raise FetchBlocked("The retailer requires browser verification, but the browser component is not installed.") from exc
    site = site_of(url)
    _pace(site)
    headful = os.environ.get("ODA3D_BROWSER_HEADFUL") == "1"
    w, h = random.choice(VIEWPORTS)
    lang_header = _language_for(site)
    is_tr = lang_header.startswith("tr")
    locale = "tr-TR" if is_tr else "en-US"
    tz = "Europe/Istanbul" if is_tr else "America/New_York"
    with _browser_lock, sync_playwright() as pw:  # one browser at a time keeps memory low
        launch_kwargs = dict(
            headless=not headful, locale=locale, timezone_id=tz,
            viewport={"width": w, "height": h - 110}, screen={"width": w, "height": h},
            extra_http_headers={"Accept-Language": lang_header}, args=[f"--lang={locale}"],
        )
        ctx = None
        last_exc = None
        for channel in (None, "chrome", "msedge"):
            try:
                opts = {**launch_kwargs, **({"channel": channel} if channel else {})}
                ctx = pw.chromium.launch_persistent_context(str(_profile_dir()), **opts)
                break
            except Exception as exc:
                last_exc = exc
        if ctx is None:
            raise FetchBlocked(f"Browser fallback unavailable: {last_exc}") from last_exc
        try:
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            page.set_default_timeout(timeout_s * 1000)
            resp = page.goto(url, wait_until="domcontentloaded", referer="https://www.google.com/")
            status = resp.status if resp else 200
            t_end = time.time() + timeout_s
            x, y = random.uniform(0.3, 0.7) * w, random.uniform(0.3, 0.6) * h
            scrolled = 0
            while time.time() < t_end:
                # a person looks around: a few pointer moves, a little scrolling, short pauses
                for _ in range(random.randint(2, 4)):
                    nx, ny = random.uniform(0.15, 0.85) * w, random.uniform(0.2, 0.8) * (h - 110)
                    page.mouse.move(nx, ny, steps=random.randint(8, 22))
                    x, y = nx, ny
                    _human_pause(0.1, 0.4)
                if scrolled < 4:
                    page.mouse.wheel(0, random.randint(250, 700))
                    scrolled += 1
                _human_pause()
                try:
                    html = page.content()
                except Exception:  # navigating (a JavaScript check reloads the page)
                    _human_pause(0.8, 1.5)
                    continue
                cont = page.locator("text=/Alışverişe devam|Continue shopping/i")
                if len(html) < 20000 and cont.count():  # Amazon "continue shopping" interstitial: a click
                    log("Opening the product page from the retailer's continue-shopping screen.")
                    cont.first.click(delay=random.randint(60, 160))
                    page.wait_for_load_state("domcontentloaded")
                    continue
                if not looks_blocked(200, html) and len(html) > 20000:
                    try:
                        page.wait_for_load_state("networkidle", timeout=4000)
                    except Exception:
                        pass
                    for _ in range(random.randint(1, 3)):  # back to the top, like reading the gallery
                        page.mouse.wheel(0, -random.randint(300, 800))
                        _human_pause(0.2, 0.5)
                    html = page.content()
                    return Page(url=page.url, html=html, via="browser", status=status)
                if _CAPTCHA.search(html):
                    raise FetchBlocked("The retailer requires a CAPTCHA.")
            raise FetchBlocked("The retailer did not open the product page before the browser timed out.")
        finally:
            ctx.close()


def fetch(url: str, log=print, use_browser: bool = True) -> Page:
    """Product page HTML: cache -> HTTP -> real browser."""
    now = time.time()
    hit = _cache.get(url)
    if hit and now - hit[0] < CACHE_TTL_S:
        return hit[1]
    page = None
    try:
        page = fetch_http(url)
        log(f"Downloaded product page (HTTP {page.status}, {len(page.html) // 1024} KB).")
    except Exception as exc:
        log(f"Product page request failed: {exc}")
    if page is None or looks_blocked(page.status, page.html):
        if not use_browser:
            raise FetchBlocked("The retailer did not accept the page request.")
        log("Opening the product page in the browser.")
        page = fetch_browser(url, log=log)
        log(f"Downloaded product page in the browser ({len(page.html) // 1024} KB).")
    _cache[url] = (now, page)
    return page
