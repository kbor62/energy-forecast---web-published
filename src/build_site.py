"""Build the static GitHub Pages site from the latest forecasts.

Zone page (one per zone): reads data/forecast_<tag>.json/.csv and the newest
figs/forecast_<tag>_*.png written by forecast.py and writes them, plus an index.html, to
the output folder (default: site/<label>/, e.g. site/NO1/). Also writes feed.json:
today's and tomorrow's known day-ahead prices (from the zone's price file) and the
48-hour forecast in one document, for other apps to read.

Index (--index, after the zone pages are in place): writes site/index.html linking the
zones found, and copies the --root_zone files (feed.json, forecast.json, forecast.csv,
forecast.png) to the site root so the URLs from the single-zone site keep working.
Needs only the standard library.

Used by .github/workflows/forecast.yml; can also be run by hand to preview the pages.

    python src/build_site.py --zone NO_1 --tag lgbm_NO1_ex_nwp_tdiff_sameh_dl33
    python src/build_site.py --zone NO_2 --tag lgbm_NO2_ex_nwp_tdiff_sameh_dl33
    python src/build_site.py --index
"""

import argparse
import html
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

FEED_VERSION = 1
ROOT_FILES = ("feed.json", "forecast.json", "forecast.csv", "forecast.png")


def _day_prices(price, day, eur_nok: float) -> dict:
    """Known hourly prices for one local calendar day (empty list if not published yet)."""
    import pandas as pd

    start = pd.Timestamp(day).tz_convert(price.index.tz)
    s = price[(price.index >= start) & (price.index < start + pd.Timedelta(days=1))].dropna()
    return {
        "date": start.date().isoformat(),
        "available": bool(len(s)),
        "prices": [
            {
                "timestamp": ts.isoformat(),
                "price_EUR_per_kWh": round(float(v), 5),
                "price_NOK_per_kWh": round(float(v) * eur_nok, 4),
            }
            for ts, v in s.items()
        ],
    }


def build_feed(doc: dict, price_path: Path, zone_label: str = "NO1") -> dict:
    """feed.json: known prices for today and tomorrow plus the forecast hours."""
    import pandas as pd

    from config import TZ
    from price_io import load_price_series

    eur_nok = float(doc["eur_nok"])
    price = load_price_series(price_path, tz=TZ, interpolate=False, verbose=False)
    today = pd.Timestamp(doc["generated_at"]).tz_convert(TZ).normalize()
    return {
        "feed_version": FEED_VERSION,
        "zone": zone_label,
        "generated_at": doc["generated_at"],
        "unit": "price per kWh, day-ahead spot, excl. VAT and grid fees; hourly mean of 15-minute prices",
        "eur_nok": eur_nok,
        "eur_nok_source": doc["eur_nok_source"],
        "today": _day_prices(price, today, eur_nok),
        "tomorrow": _day_prices(price, today + pd.Timedelta(days=1), eur_nok),
        "forecast": {
            "origin": doc["forecast_origin"],
            "model": doc["model_dir"],
            "model_trained_at": doc.get("model_trained_at"),
            "hours": [
                {
                    "timestamp": h["timestamp"],
                    "hours_ahead": h["hours_ahead"],
                    "price_EUR_per_kWh": round(h["price_EUR_per_kWh"], 5),
                    "price_NOK_per_kWh": round(h["price_NOK_per_kWh"], 4),
                    "pi_80_NOK_per_kWh": [round(h["pi_80"]["lower_EUR"] * eur_nok, 4),
                                          round(h["pi_80"]["upper_EUR"] * eur_nok, 4)],
                }
                for h in doc["horizons"]
            ],
        },
    }


def _nav(current: str | None, prefix: str) -> str:
    """Links to the overview and every configured zone (prefix: path from the page to site/)."""
    from config import ZONES

    links = [f'<a href="{prefix}index.html">All zones</a>' if current else "<b>All zones</b>"]
    for z in ZONES.values():
        lab = html.escape(z["label"])
        links.append(f"<b>{lab}</b>" if z["label"] == current else f'<a href="{prefix}{lab}/">{lab}</a>')
    return '<nav class="meta">' + " · ".join(links) + "</nav>"


STYLE = """<style>
 body { font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #222; }
 img { max-width: 100%; }
 table { border-collapse: collapse; width: 100%; font-size: .9rem; }
 th, td { text-align: right; padding: .25rem .5rem; border-bottom: 1px solid #ddd; }
 th:first-child, td:first-child { text-align: left; }
 .meta { color: #666; font-size: .85rem; }
</style>"""


def build_index(site: Path, root_zone: str) -> list[str]:
    """site/index.html linking the zone pages that exist; root copies of root_zone's files.
    Returns the labels of the zones found. Standard library only."""
    from config import ZONES

    found = [z for z in ZONES.values() if (site / z["label"] / "forecast.json").exists()]
    if not found:
        raise SystemExit(f"No zone pages under {site}; build them first (--zone ... --tag ...)")
    items = []
    for z in found:
        doc = json.loads((site / z["label"] / "forecast.json").read_text(encoding="utf-8"))
        lab = html.escape(z["label"])
        img = f'<br><a href="{lab}/"><img src="{lab}/forecast.png" alt="Forecast {lab}"></a>' \
            if (site / z["label"] / "forecast.png").exists() else ""
        items.append(
            f'<h2><a href="{lab}/">{lab}</a> – {html.escape(z["name"])}</h2>'
            f'<p class="meta">Generated {html.escape(doc["generated_at"][:16].replace("T", " "))} · '
            f'<a href="{lab}/feed.json">feed.json</a>{img}</p>'
        )
    missing = [z["label"] for z in ZONES.values() if z not in found]
    note = f'<p class="meta">No forecast this run for: {", ".join(missing)}</p>' if missing else ""

    root = ZONES[root_zone]["label"]
    for name in ROOT_FILES:  # single-zone URLs (site root) keep serving the root zone
        src = site / root / name
        if src.exists():
            shutil.copyfile(src, site / name)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Electricity price forecasts</title>
{STYLE}</head><body>
<h1>Electricity price forecasts</h1>
{_nav(None, "")}
{note}
{"".join(items)}
<p class="meta">feed.json at the site root is {html.escape(root)} (kept for existing links).</p>
</body></html>
"""
    (site / "index.html").write_text(page, encoding="utf-8")
    print(f"Index written to {site}: zones {[z['label'] for z in found]}" + (f", missing {missing}" if missing else ""))
    return [z["label"] for z in found]


def main() -> None:
    from config import DEFAULT_ZONE, ZONES, zone_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zone", default=DEFAULT_ZONE, choices=list(ZONES), help=f"Zone (default {DEFAULT_ZONE})")
    ap.add_argument("--tag", help="Model directory name, e.g. lgbm_NO1_ex_nwp_tdiff_sameh_dl33")
    ap.add_argument("--out", default=None, help="Output folder (default: site/<label>/; with --index: site/)")
    ap.add_argument("--price", default=None,
                    help="Price file for today's/tomorrow's known prices in feed.json "
                         "(default: data/entsoe_<zone>_2020-01-01_now.parquet)")
    ap.add_argument("--index", action="store_true", help="Write site/index.html and the root copies (see above)")
    ap.add_argument("--root_zone", default=DEFAULT_ZONE, choices=list(ZONES),
                    help=f"Zone served at the site root with --index (default {DEFAULT_ZONE})")
    args = ap.parse_args()

    if args.index:
        build_index(REPO / (args.out or "site"), args.root_zone)
        return
    if not args.tag:
        ap.error("--tag is required (unless --index)")
    label = zone_config(args.zone)["label"]
    args.out = args.out or f"site/{label}"
    args.price = args.price or f"data/entsoe_{args.zone}_2020-01-01_now.parquet"

    src_json = REPO / f"data/forecast_{args.tag}.json"
    src_csv = REPO / f"data/forecast_{args.tag}.csv"
    if not src_json.exists():
        raise SystemExit(f"Missing {src_json}; run the forecast first")
    pngs = sorted((REPO / "figs").glob(f"forecast_{args.tag}_*.png"), key=lambda p: p.stat().st_mtime)

    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)

    doc = json.loads(src_json.read_text(encoding="utf-8"))
    doc["model_dir"] = str(doc.get("model_dir", "")).replace("\\", "/").rstrip("/").split("/")[-1] or args.tag  # no local paths
    (out / "forecast.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    if src_csv.exists():
        shutil.copyfile(src_csv, out / "forecast.csv")
    feed = build_feed(doc, REPO / args.price, label)
    (out / "feed.json").write_text(json.dumps(feed, indent=2), encoding="utf-8")
    img = ""
    if pngs:
        shutil.copyfile(pngs[-1], out / "forecast.png")
        img = '<img src="forecast.png" alt="Price forecast chart">'

    rows = "\n".join(
        "<tr><td>{}</td><td>{}</td><td>{:.3f}</td><td>{:.3f} – {:.3f}</td></tr>".format(
            html.escape(h["timestamp"][:16].replace("T", " ")),
            h["hours_ahead"],
            h["price_NOK_per_kWh"],
            h["pi_80"]["lower_EUR"] * doc["eur_nok"],
            h["pi_80"]["upper_EUR"] * doc["eur_nok"],
        )
        for h in doc["horizons"]
    )
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Electricity price forecast {label}</title>
{STYLE}</head><body>
<h1>Electricity price forecast – {label}</h1>
{_nav(label, "../")}
<p class="meta">Generated {html.escape(doc["generated_at"][:16].replace("T", " "))} ·
 origin {html.escape(doc["forecast_origin"][:16].replace("T", " "))} ·
 model {html.escape(doc["model_dir"])} (trained {html.escape(str(doc.get("model_trained_at", ""))[:16].replace("T", " "))}) ·
 EUR/NOK {doc["eur_nok"]:.4f} ({html.escape(doc["eur_nok_source"])})</p>
{img}
<p><a href="feed.json">feed.json</a> (today, tomorrow and forecast) · <a href="forecast.json">forecast.json</a> · <a href="forecast.csv">forecast.csv</a></p>
<table><thead><tr><th>Hour</th><th>h ahead</th><th>NOK/kWh</th><th>80 % interval</th></tr></thead>
<tbody>
{rows}
</tbody></table>
</body></html>
"""
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"Site written to {out} ({len(doc['horizons'])} hours, chart: {'yes' if img else 'no'}; "
          f"feed: today {len(feed['today']['prices'])}h, tomorrow {len(feed['tomorrow']['prices'])}h)")


if __name__ == "__main__":
    main()
