"""Download a small set of street-scene images from Wikimedia Commons.

Sources and licenses are recorded in data/samples/SOURCES.md.
"""

from pathlib import Path
import json
import time
import urllib.error
import urllib.parse
import urllib.request


OUT = Path("data/samples")
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "av-triage-ai/0.1 (student portfolio project)"}
QUERIES = [
    "street traffic cars intersection",
    "pedestrians crosswalk city street",
    "cyclist bike lane street",
    "city street at night traffic",
    "street traffic rain",
    "road fog cars",
]
PER_QUERY = 2


def fetch(url: str, tries: int = 5) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == tries - 1:
                raise
            wait = int(error.headers.get("Retry-After") or 0) or 5 * (attempt + 1)
            print(f"rate limited, waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def api(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    for attempt in range(4):
        data = json.loads(fetch(url))
        if "error" not in data:
            return data
        print(f"Commons API error: {data['error'].get('info')} (retrying)")
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Wikimedia Commons API kept failing: {data['error']}")


def search(query: str, limit: int) -> list[dict]:
    data = api(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrnamespace": 6,
            "gsrlimit": limit * 3,
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|mime",
            "iiurlwidth": 1280,
        }
    )
    pages = list(data.get("query", {}).get("pages", {}).values())
    found = []
    for page in pages:
        info = (page.get("imageinfo") or [{}])[0]
        if info.get("mime") not in ("image/jpeg", "image/png"):
            continue
        metadata = info.get("extmetadata", {})
        found.append(
            {
                "title": page["title"],
                "url": info.get("thumburl") or info["url"],
                "page": info.get("descriptionurl", ""),
                "license": metadata.get("LicenseShortName", {}).get("value", "unknown"),
            }
        )
        if len(found) >= limit:
            break
    return found


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    for query in QUERIES:
        for item in search(query, PER_QUERY):
            if item["title"] in seen:
                continue
            seen.add(item["title"])
            ext = ".png" if item["url"].lower().endswith(".png") else ".jpg"
            name = f"{len(rows) + 1:02d}_{query.split()[0]}_{query.split()[-1]}{ext}"
            (OUT / name).write_bytes(fetch(item["url"]))
            time.sleep(1.5)
            rows.append((name, query, item["page"], item["license"]))
            print(f"saved {name}")

    lines = ["# Image sources", "", "| File | Search | Source | License |", "|---|---|---|---|"]
    lines += [f"| {name} | {query} | {page} | {license} |" for name, query, page, license in rows]
    (OUT / "SOURCES.md").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} images saved to {OUT}/")


if __name__ == "__main__":
    main()

