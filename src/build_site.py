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

Archive (--archive, after the zone pages are in place): site/archive/ keeps every day's
plots (forecast.png, and backtest.png on backtest runs) and forecast.json per zone, with
manifest.json and a viewer page (one slide per forecast origin). Pages replaces the whole
site on every publish, so the earlier days are read back from the published site
(--archive_from URL, or a local site folder) and this run's zone pages are added.
Needs only the standard library.

Used by .github/workflows/forecast.yml; can also be run by hand to preview the pages.

    python src/build_site.py --zone NO_1 --tag lgbm_NO1_ex_nwp_tdiff_sameh_dl33
    python src/build_site.py --zone NO_2 --tag lgbm_NO2_ex_nwp_tdiff_sameh_dl33
    python src/build_site.py --archive --archive_from https://kbor62.github.io/energy-forecast---web-published/
    python src/build_site.py --index
"""

import argparse
import html
import json
import re
import shutil
import sys
from datetime import datetime, timezone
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
    links.append("<b>Archive</b>" if current == ARCHIVE_DIR else f'<a href="{prefix}{ARCHIVE_DIR}/">Archive</a>')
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


# ---------------------------------------------------------------------------- archive

ARCHIVE_DIR = "archive"
ARCHIVE_VERSION = 1
PLOT_KINDS = ("forecast", "backtest")          # <kind>.png on a zone page
_SAFE_REL = re.compile(r"^[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+$")  # <label>/<file>, nothing else


def _http_fetch(url: str, tries: int = 3) -> bytes | None:
    """GET url. None on 404 (not published yet). Any other failure, after retries, stops
    with SystemExit, so a network problem never publishes a site without its archive."""
    import time
    import urllib.error
    import urllib.request

    err = ""
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"Cache-Control": "no-cache",
                                                       "User-Agent": "energy-forecast-build-site"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            err = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            err = str(exc)
        if attempt < tries:
            time.sleep(5 * attempt)
    raise SystemExit(f"Could not fetch {url} ({err}); archive not built, the published site is kept")


def source_reader(source):
    """rel_path -> bytes | None for the previous site: an http(s) URL, a local site folder,
    or None (no earlier days)."""
    if not source:
        return lambda rel: None
    s = str(source)
    if s.startswith(("http://", "https://")):
        base = s if s.endswith("/") else s + "/"
        return lambda rel: _http_fetch(base + rel)
    root = Path(s)
    return lambda rel: (root / rel).read_bytes() if (root / rel).is_file() else None


def _stamp(origin_iso: str) -> str:
    """'2026-12-01T23:00:00+01:00' -> '20261201_2300' (local time of the origin)."""
    return origin_iso[:16].replace("-", "").replace(":", "").replace("T", "_")


def update_archive(site: Path, read) -> dict:
    """Build site/archive/: earlier days (via read, see source_reader) plus this run's zone
    pages. An entry is one zone and one forecast origin; a re-run with the same origin
    replaces its files. Files the previous manifest lists but that cannot be found are
    dropped with a warning. Returns the manifest."""
    from config import ZONES

    arc = site / ARCHIVE_DIR
    arc.mkdir(parents=True, exist_ok=True)

    raw = read(f"{ARCHIVE_DIR}/manifest.json")
    old = json.loads(raw) if raw else {"entries": []}
    entries: dict[tuple[str, str], dict] = {}
    kept = missing = 0
    for e in old.get("entries", []):
        files = {}
        for kind, rel in (e.get("files") or {}).items():
            if not (isinstance(rel, str) and _SAFE_REL.match(rel) and ".." not in rel):
                continue
            data = read(f"{ARCHIVE_DIR}/{rel}")
            if data is None:
                missing += 1
                print(f"Archive: {rel} listed but not found; dropped")
                continue
            (arc / rel).parent.mkdir(parents=True, exist_ok=True)
            (arc / rel).write_bytes(data)
            files[kind] = rel
            kept += 1
        if any(k in files for k in PLOT_KINDS):
            entries[(e["zone"], e["origin"])] = {**e, "files": files}
    n_old = len(entries)

    added = []
    for z in ZONES.values():
        lab = z["label"]
        page = site / lab
        if not (page / "forecast.json").exists():
            continue
        doc = json.loads((page / "forecast.json").read_text(encoding="utf-8"))
        key = (lab, doc["forecast_origin"])
        stamp = _stamp(doc["forecast_origin"])
        files = dict(entries.get(key, {}).get("files", {}))
        (arc / lab).mkdir(parents=True, exist_ok=True)
        for kind in PLOT_KINDS:
            if (page / f"{kind}.png").exists():
                files[kind] = f"{lab}/{stamp}_{kind}.png"
                shutil.copyfile(page / f"{kind}.png", arc / files[kind])
        if not any(k in files for k in PLOT_KINDS):
            continue
        files["json"] = f"{lab}/{stamp}_forecast.json"
        shutil.copyfile(page / "forecast.json", arc / files["json"])
        entries[key] = {
            "zone": lab,
            "origin": doc["forecast_origin"],
            "generated_at": doc["generated_at"],
            "model": doc.get("model_dir"),
            "model_trained_at": doc.get("model_trained_at"),
            "files": files,
        }
        added.append(lab)

    manifest = {
        "archive_version": ARCHIVE_VERSION,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "entries": sorted(entries.values(),
                          key=lambda e: (datetime.fromisoformat(e["origin"]), e["zone"]), reverse=True),
    }
    (arc / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    page = (ARCHIVE_PAGE.replace("{style}", STYLE)
            .replace("{nav}", _nav(ARCHIVE_DIR, "../")))
    (arc / "index.html").write_text(page, encoding="utf-8")
    print(f"Archive written to {arc}: {len(manifest['entries'])} entries "
          f"({n_old} earlier, {kept} files copied, {missing} missing; added today: {added or 'none'})")
    return manifest


# Viewer: reads manifest.json; one slide per origin date, zone filter, keyboard navigation,
# thumbnails of every day. Deep links: #<zone>/<YYYY-MM-DD> (zone "all" for every zone).
ARCHIVE_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Forecast archive</title>
{style}
<style>
 body { max-width: 1100px; }
 .bar { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; margin: .8rem 0; }
 button { font: inherit; padding: .25rem .7rem; border: 1px solid #bbb; background: #f6f6f6; border-radius: 4px; cursor: pointer; }
 button[aria-pressed="true"] { background: #222; color: #fff; border-color: #222; }
 button:disabled { opacity: .4; cursor: default; }
 #day { font-weight: 600; min-width: 14rem; text-align: center; }
 #slider { flex: 1; min-width: 10rem; }
 figure { margin: 0 0 1.5rem; }
 figure h3 { margin: .5rem 0 .25rem; }
 figcaption { color: #666; font-size: .85rem; margin-top: .25rem; }
 .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: .6rem; }
 .grid a { display: block; font-size: .8rem; color: #222; text-decoration: none; border: 2px solid transparent; padding: 2px; }
 .grid a.on { border-color: crimson; }
 .grid img { display: block; width: 100%; }
</style></head><body>
<h1>Forecast archive</h1>
{nav}
<p class="meta">Every published forecast plot, one slide per forecast origin.
 Step through the days with the buttons, the slider or the ← → keys.</p>
<div class="bar" id="zones"></div>
<div class="bar">
 <button id="first" title="Oldest (Home)">⏮</button><button id="prev" title="Previous day (←)">◀</button>
 <span id="day"></span>
 <button id="next" title="Next day (→)">▶</button><button id="last" title="Latest (End)">⏭</button>
 <input type="range" id="slider" min="0" max="0" value="0" aria-label="Day">
</div>
<div id="slide"><p class="meta">Loading…</p></div>
<h2>All days</h2>
<div class="grid" id="grid"></div>
<script>
const $ = id => document.getElementById(id);
const fmt = iso => iso ? iso.slice(0, 16).replace("T", " ") : "";
const KINDS = [["forecast", "Forecast"], ["backtest", "Backtest"]];
let all = [], zones = [], zone = "all", i = 0;

function el(tag, attrs = {}, text) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
function days() {  // [[date, entries]] oldest first, filtered by zone
  return all.map(([d, es]) => [d, es.filter(e => zone === "all" || e.zone === zone)])
            .filter(([, es]) => es.length);
}
function zoneButtons() {
  const bar = $("zones"); bar.replaceChildren();
  for (const z of ["all", ...zones]) {
    const b = el("button", {"aria-pressed": String(z === zone)}, z === "all" ? "All zones" : z);
    b.onclick = () => { const d = days()[i]?.[0]; zone = z; const ds = days();
      const j = ds.findIndex(([x]) => x === d); i = j >= 0 ? j : ds.length - 1; zoneButtons(); grid(); show(); };
    bar.append(b);
  }
}
function grid() {
  const g = $("grid"); g.replaceChildren();
  days().forEach(([d, es], j) => {
    const e = es.find(x => x.files.forecast) || es[0];
    const a = el("a", {href: "#", "data-j": j});
    a.append(el("img", {src: e.files.forecast || e.files.backtest, alt: d, loading: "lazy"}), el("span", {}, d));
    a.onclick = ev => { ev.preventDefault(); i = j; show(); window.scrollTo({top: 0}); };
    g.prepend(a);  // newest first
  });
}
function show() {
  const ds = days(), slide = $("slide");
  if (!ds.length) { slide.replaceChildren(el("p", {class: "meta"}, "No plots archived yet.")); $("day").textContent = ""; return; }
  i = Math.max(0, Math.min(i, ds.length - 1));
  const [d, es] = ds[i];
  $("day").textContent = `Origin ${d}  (${i + 1} / ${ds.length})`;
  $("slider").max = ds.length - 1; $("slider").value = i;
  $("first").disabled = $("prev").disabled = i === 0;
  $("last").disabled = $("next").disabled = i === ds.length - 1;
  slide.replaceChildren();
  for (const e of [...es].sort((a, b) => a.zone.localeCompare(b.zone))) {
    for (const [k, title] of KINDS) {
      if (!e.files[k]) continue;
      const f = el("figure");
      f.append(el("h3", {}, `${e.zone} – ${title}`), el("img", {src: e.files[k], alt: `${title} ${e.zone} ${d}`}));
      const cap = el("figcaption", {}, `Origin ${fmt(e.origin)} · generated ${fmt(e.generated_at)} · model ${e.model || ""}` +
        (e.model_trained_at ? ` (trained ${fmt(e.model_trained_at)})` : "") + " · ");
      if (e.files.json) cap.append(el("a", {href: e.files.json}, "forecast.json"));
      f.append(cap); slide.append(f);
    }
  }
  for (const a of $("grid").children) a.classList.toggle("on", Number(a.dataset.j) === i);
  history.replaceState(null, "", `#${zone}/${d}`);
}
const go = j => { i = j; show(); };
$("first").onclick = () => go(0);
$("prev").onclick = () => go(i - 1);
$("next").onclick = () => go(i + 1);
$("last").onclick = () => go(days().length - 1);
$("slider").oninput = ev => go(Number(ev.target.value));
document.addEventListener("keydown", ev => {
  if (ev.target === $("slider") || ev.altKey || ev.ctrlKey || ev.metaKey) return;
  const k = {ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: days().length - 1}[ev.key];
  if (k !== undefined) { ev.preventDefault(); go(k); }
});
fetch("manifest.json", {cache: "no-cache"}).then(r => r.json()).then(m => {
  const by = new Map();
  for (const e of m.entries) { const d = e.origin.slice(0, 10); if (!by.has(d)) by.set(d, []); by.get(d).push(e); }
  all = [...by.entries()].sort((a, b) => a[0].localeCompare(b[0]));
  zones = [...new Set(m.entries.map(e => e.zone))].sort();
  const [hz, hd] = decodeURIComponent(location.hash.slice(1)).split("/");
  if (hz === "all" || zones.includes(hz)) zone = hz;
  const ds = days(), j = ds.findIndex(([x]) => x === hd);
  i = j >= 0 ? j : ds.length - 1;
  zoneButtons(); grid(); show();
}).catch(err => $("slide").replaceChildren(el("p", {class: "meta"}, "Could not load manifest.json: " + err)));
</script>
</body></html>
"""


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
    ap.add_argument("--archive", action="store_true", help="Write site/archive/ (see above)")
    ap.add_argument("--archive_from", default=None,
                    help="With --archive: the published site (URL) or a local site folder holding the "
                         "earlier days (default: none, the archive starts with this run)")
    ap.add_argument("--backtest", action="store_true",
                    help="Zone page: also publish the newest figs/backtest_rolling_lgbm_<label>_*.png "
                         "as backtest.png (use on runs with --backtest)")
    args = ap.parse_args()

    if args.archive:
        update_archive(REPO / (args.out or "site"), source_reader(args.archive_from))
        return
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
    if args.backtest:
        bts = sorted((REPO / "figs").glob(f"backtest_rolling_lgbm_{label}_*.png"), key=lambda p: p.stat().st_mtime)
        if bts:
            shutil.copyfile(bts[-1], out / "backtest.png")
            img += '\n<h2>Backtest</h2>\n<img src="backtest.png" alt="Backtest chart">'
        else:
            print(f"--backtest: no figs/backtest_rolling_lgbm_{label}_*.png found")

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
