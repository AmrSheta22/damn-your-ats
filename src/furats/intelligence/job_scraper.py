"""Lightweight public job posting scraper (LinkedIn, Indeed, Wuzzuf, Greenhouse, Lever).

Uses standard HTTP GET + JSON-LD JobPosting / semantic HTML extraction via stdlib only.
Does NOT bypass logins, paywalls, or CAPTCHA/anti-bot gates; reports clear errors instead.
"""

from __future__ import annotations

import html
import json
import re
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
from pydantic import BaseModel

from furats.intelligence.company_search import extract_job_title_from_jd


class ScrapedJob(BaseModel):
    url: str
    source_site: str
    title: str
    company: str
    description: str


class JobScrapeError(RuntimeError):
    """Raised when a job URL cannot be fetched cleanly (blocked, login wall, CAPTCHA, etc.)."""


class _TextExtractor(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.page_title = ""
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        if t == "title":
            self._in_title = True
        if t in {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "tr"} and self._skip_depth == 0:
            self.chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        if t == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.page_title += data
        if self._skip_depth == 0 and data.strip():
            self.chunks.append(data)


def _strip_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    p = _TextExtractor()
    p.feed(html.unescape(raw_html))
    text = "".join(p.chunks)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    out: list[str] = []
    blanks = 0
    for ln in lines:
        if not ln:
            blanks += 1
            if blanks <= 1:
                out.append("")
        else:
            blanks = 0
            out.append(ln)
    return "\n".join(out).strip()


def _detect_source_site(url: str) -> str:
    host = (urlparse(url).netloc or "").lower()
    if "linkedin." in host:
        return "linkedin"
    if "indeed." in host:
        return "indeed"
    if "wuzzuf." in host:
        return "wuzzuf"
    if "greenhouse." in host:
        return "greenhouse"
    if "lever.co" in host:
        return "lever"
    return host or "web"


def _extract_json_ld_job(raw_html: str) -> tuple[str, str, str] | None:
    """Extract (title, company, description) from schema.org JobPosting JSON-LD if present."""
    for m in re.finditer(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', raw_html, re.S | re.I):
        blob = m.group(1).strip()
        if not blob:
            continue
        try:
            data = json.loads(blob)
        except Exception:
            continue
        candidates: list[Any] = data if isinstance(data, list) else [data]
        if isinstance(data, dict) and isinstance(data.get("@graph"), list):
            candidates.extend(data["@graph"])
        for obj in candidates:
            if not isinstance(obj, dict):
                continue
            otype = str(obj.get("@type", "")).lower()
            if "jobposting" in otype:
                title = str(obj.get("title") or "").strip()
                org = obj.get("hiringOrganization")
                company = ""
                if isinstance(org, dict):
                    company = str(org.get("name") or "").strip()
                elif isinstance(org, str):
                    company = org.strip()
                desc = _strip_html(str(obj.get("description") or ""))
                if desc and len(desc) >= 60:
                    return (title, company, desc)
    return None


def _parse_title_and_company_from_page_title(page_title: str, source_site: str) -> tuple[str, str]:
    t = html.unescape(page_title or "").strip()
    t = re.sub(r"\s*\|\s*(LinkedIn|Indeed|WUZZUF|Wuzzuf).*$", "", t, flags=re.I).strip()
    t = re.sub(r"\s*-\s*(Indeed\.com|WUZZUF).*$", "", t, flags=re.I).strip()

    # Common LinkedIn/Indeed pattern: "Company hiring Job Title in City"
    m_hiring = re.match(r"^(.+?)\s+hiring\s+(.+?)(?:\s+in\s+.+)?$", t, re.I)
    if m_hiring:
        return (m_hiring.group(2).strip(), m_hiring.group(1).strip())

    # Common Wuzzuf / generic pattern: "Job Title at Company" or "Job Title - Company"
    m_at = re.match(r"^(.+?)\s+(?:at|@)\s+(.+?)(?:\s+in\s+.+)?$", t, re.I)
    if m_at:
        return (m_at.group(1).strip(), m_at.group(2).strip())

    parts = re.split(r"\s+[-–—|]\s+", t)
    if len(parts) >= 2:
        return (parts[0].strip(), parts[1].strip())
    return (t, "")


def _looks_blocked(raw_html: str) -> str | None:
    low = (raw_html or "").lower()
    if any(tok in low for tok in ("cf-turnstile", "g-recaptcha", "hcaptcha", "verify you are human", "captcha")):
        return "This job site presented a CAPTCHA/anti-bot check. Please paste the job description text directly."
    if ("authwall" in low or "sign in to linkedin" in low) and "jobposting" not in low:
        return "This LinkedIn URL requires sign-in. Please paste the job description text directly."
    return None


def parse_job_html(url: str, raw_html: str) -> ScrapedJob:
    """Parse job posting HTML into structured title, company, and clean description."""
    blocked = _looks_blocked(raw_html)
    if blocked:
        raise JobScrapeError(blocked)

    source_site = _detect_source_site(url)
    ld = _extract_json_ld_job(raw_html)
    if ld:
        title, company, desc = ld
        return ScrapedJob(
            url=url,
            source_site=source_site,
            title=title or extract_job_title_from_jd(desc),
            company=company,
            description=desc,
        )

    extractor = _TextExtractor()
    extractor.feed(raw_html)
    page_title = extractor.page_title
    text = _strip_html(raw_html)
    if len(text) < 80:
        raise JobScrapeError(
            f"Could not extract enough job text from {source_site}. Please paste the job description directly."
        )
    title, company = _parse_title_and_company_from_page_title(page_title, source_site)
    return ScrapedJob(
        url=url,
        source_site=source_site,
        title=title or extract_job_title_from_jd(text),
        company=company,
        description=text[:10000],
    )


def _extract_linkedin_job_id(url: str) -> str | None:
    """Extract numeric job ID from /jobs/view/<id>, /jobs/view/title-<id>, or ?currentJobId=<id>."""
    parsed = urlparse(url or "")
    qs = parse_qs(parsed.query)
    if "currentJobId" in qs and qs["currentJobId"]:
        cid = re.sub(r"\D", "", qs["currentJobId"][0])
        if len(cid) >= 6:
            return cid
    m = re.search(r"/jobs/view/(?:[^/?#]*-)?(\d{6,})", parsed.path)
    if m:
        return m.group(1)
    return None


def _parse_linkedin_guest_html(url: str, raw_html: str) -> ScrapedJob | None:
    """Parse LinkedIn's public jobs-guest/jobs/api/jobPosting/<id> HTML fragment."""
    if not raw_html or len(raw_html) < 80:
        return None
    title_m = re.search(r'class=["\'][^"\']*top-card-layout__title[^"\']*["\'][^>]*>(.*?)</h[12]>', raw_html, re.S | re.I)
    if not title_m:
        title_m = re.search(r'class=["\'][^"\']*topcard__title[^"\']*["\'][^>]*>(.*?)</h[12]>', raw_html, re.S | re.I)
    org_m = re.search(r'class=["\'][^"\']*topcard__org-name-link[^"\']*["\'][^>]*>(.*?)</a>', raw_html, re.S | re.I)
    desc_m = re.search(r'class=["\'][^"\']*show-more-less-html__markup[^"\']*["\'][^>]*>(.*?)</div>', raw_html, re.S | re.I)
    if not desc_m:
        desc_m = re.search(r'class=["\'][^"\']*description__text[^"\']*["\'][^>]*>(.*?)</div>', raw_html, re.S | re.I)

    title = _strip_html(title_m.group(1)) if title_m else ""
    company = _strip_html(org_m.group(1)) if org_m else ""
    desc = _strip_html(desc_m.group(1)) if desc_m else ""
    if desc and len(desc) >= 60:
        return ScrapedJob(
            url=url,
            source_site="linkedin",
            title=title or extract_job_title_from_jd(desc),
            company=company,
            description=desc,
        )
    return None


def _ddgs_job_snippet_fallback(url: str, source_site: str, job_id: str | None = None) -> ScrapedJob | None:
    """Recover public job title, company, and snippet from DuckDuckGo when direct GET is rate-limited."""
    try:
        from ddgs import DDGS
    except Exception:
        return None

    queries: list[str] = []
    if job_id and source_site == "linkedin":
        queries.append(f'site:linkedin.com/jobs/view "{job_id}"')
        queries.append(f'"{job_id}" linkedin job')
    else:
        path_slug = urlparse(url).path.strip("/").replace("-", " ").replace("/", " ")
        if len(path_slug) >= 6:
            queries.append(f'{path_slug[:80]} {source_site}')

    for q in queries:
        try:
            with DDGS(timeout=8) as ddgs:
                rows = list(ddgs.text(q, max_results=3))
        except Exception:
            continue
        for row in rows:
            body = (row.get("body") or "").strip()
            rtitle = (row.get("title") or "").strip()
            if len(body) >= 60:
                title, company = _parse_title_and_company_from_page_title(rtitle, source_site)
                return ScrapedJob(
                    url=url,
                    source_site=f"{source_site} (search snippet)",
                    title=title or extract_job_title_from_jd(body),
                    company=company,
                    description=f"{rtitle}\n\n{body}",
                )
    return None


def scrape_job_url(url: str, timeout: float = 10.0) -> ScrapedJob:
    """Fetch and parse a public job posting URL with LinkedIn guest API and search snippet fallbacks."""
    clean_url = (url or "").strip()
    parsed = urlparse(clean_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise JobScrapeError("Please enter a valid http(s) job URL.")

    source_site = _detect_source_site(clean_url)
    job_id = _extract_linkedin_job_id(clean_url) if source_site == "linkedin" else None

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
        # 1. For LinkedIn URLs with a job ID, try the lightweight public jobs-guest endpoint first
        #    (avoids HTTP 429 & authwall on the heavy main job page)
        if source_site == "linkedin" and job_id:
            guest_url = f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{job_id}"
            try:
                g_resp = client.get(guest_url)
                if g_resp.status_code == 200:
                    parsed_guest = _parse_linkedin_guest_html(clean_url, g_resp.text)
                    if parsed_guest is not None:
                        return parsed_guest
            except Exception:
                pass

        # 2. Try direct GET of the provided public job URL
        try:
            resp = client.get(clean_url)
        except Exception as exc:
            fb = _ddgs_job_snippet_fallback(clean_url, source_site, job_id)
            if fb is not None:
                return fb
            raise JobScrapeError(f"Could not reach job URL ({exc}). Please paste the job description directly.") from exc

    if resp.status_code == 200:
        try:
            return parse_job_html(str(resp.url), resp.text)
        except JobScrapeError:
            fb = _ddgs_job_snippet_fallback(clean_url, source_site, job_id)
            if fb is not None:
                return fb
            raise

    if resp.status_code in (401, 403, 429):
        # 3. Try DuckDuckGo public snippet fallback before giving up
        fb = _ddgs_job_snippet_fallback(clean_url, source_site, job_id)
        if fb is not None:
            return fb
        raise JobScrapeError(
            f"{source_site.capitalize()} rate-limited automated access (HTTP {resp.status_code}) and no public snippet was found. "
            "Please paste the job description text directly."
        )

    raise JobScrapeError(f"Job URL returned HTTP {resp.status_code}. Please check the URL or paste the JD text.")
