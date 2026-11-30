#!/usr/bin/env python3
"""Export one release's TS PDFs from the 3GPP Downloader API, then download them.

Step 1 - build the JSON from the running API (GUI/Docker on :8085 by default):
    python fetch_release_pdfs.py export --release 18 --out rel18.json

Step 2 - download every PDF listed in that JSON:
    python fetch_release_pdfs.py download rel18.json --dest data/rel18_pdfs

Uses only the standard library.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

USER_AGENT = "3gpp-downloader/1.0"


def api_post(base_url: str, path: str, payload: dict | None = None) -> dict:
    body = json.dumps(payload or {}).encode()
    req = urllib.request.Request(
        f"{base_url}{path}", data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def wait_for_file_type(base_url: str, wanted: str, timeout: float = 120) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        result = api_post(base_url, "/api/files", {"page": 1, "page_size": 1})
        if result.get("file_type") == wanted:
            return
        time.sleep(1)
    sys.exit(f"API never switched to file_type={wanted!r}. Has a scrape been run?")


def export(args: argparse.Namespace) -> None:
    base = args.api.rstrip("/")

    if args.all_versions:
        # Show every version from links.json
        api_post(base, "/api/filter", {"clear": True})
        wait_for_file_type(base, "all")
    else:
        # Keep only the newest version of each spec within each release (latest.json)
        api_post(base, "/api/filter")
        wait_for_file_type(base, "filtered")

    items, page = [], 1
    while True:
        result = api_post(base, "/api/files", {
            "page": page, "page_size": 500, "release": args.release,
            "order_by": "ts_number",
        })
        items.extend(result["items"])
        if page * 500 >= result["total"]:
            break
        page += 1

    seen, records, skipped = set(), [], 0
    for item in items:
        url = item.get("url", "")
        if not url.lower().endswith(".pdf"):
            skipped += 1
            continue
        if url in seen:
            continue
        seen.add(url)
        records.append({k: item.get(k) for k in ("url", "ts_number", "series", "release", "version")})

    Path(args.out).write_text(json.dumps(records, indent=2))
    specs = len({r["ts_number"] for r in records})
    print(f"Wrote {len(records)} PDFs ({specs} specs, release {args.release}) to {args.out}"
          f"{f'; skipped {skipped} non-PDF entries' if skipped else ''}")


def download_one(record: dict, dest: Path) -> str:
    url = record["url"]
    target = dest / f"series-{record['series']}" / Path(url).name
    if target.exists() and target.stat().st_size > 0:
        return "skipped"

    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".pdf.part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as fh:
                head = resp.read(5)
                if head != b"%PDF-":
                    raise ValueError(f"not a PDF (starts with {head!r}, "
                                     f"Content-Type {resp.headers.get('Content-Type')})")
                fh.write(head)
                while chunk := resp.read(1 << 16):
                    fh.write(chunk)
            part.replace(target)
            return "downloaded"
        except ValueError:
            part.unlink(missing_ok=True)
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            part.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    return "failed"


def download(args: argparse.Namespace) -> None:
    records = json.loads(Path(args.json_file).read_text())
    dest = Path(args.dest)
    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    failures = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, r, dest): r for r in records}
        for i, future in enumerate(as_completed(futures), 1):
            record = futures[future]
            try:
                status = future.result()
            except Exception as exc:
                status = "failed"
                failures.append({"url": record["url"], "error": str(exc)})
            counts[status] += 1
            print(f"[{i}/{len(records)}] {status:10} {record['ts_number']} v{record['version']}")

    print(f"Done: {counts}")
    if failures:
        fail_path = dest / "failed.json"
        fail_path.write_text(json.dumps(failures, indent=2))
        print(f"Failures written to {fail_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_export = sub.add_parser("export", help="Build a JSON of PDFs for one release via the API")
    p_export.add_argument("--api", default="http://localhost:8085", help="API base URL")
    p_export.add_argument("--release", type=int, default=18)
    p_export.add_argument("--all-versions", action="store_true",
                          help="Include every version, not just the newest per spec")
    p_export.add_argument("--out", default="rel18.json")
    p_export.set_defaults(func=export)

    p_dl = sub.add_parser("download", help="Download the PDFs listed in a JSON file")
    p_dl.add_argument("json_file")
    p_dl.add_argument("--dest", default="rel18_pdfs")
    p_dl.add_argument("--workers", type=int, default=4)
    p_dl.set_defaults(func=download)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
