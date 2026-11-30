"""Build the static GitHub Pages site from the latest forecast.

Reads data/forecast_<tag>.json/.csv and the newest figs/forecast_<tag>_*.png written by
forecast.py and writes them, plus an index.html, to the output folder (default: site/).
Used by .github/workflows/forecast.yml; can also be run by hand to preview the page.

    python src/build_site.py --tag lgbm_ex_nwp_tdiff_sameh_dl33
"""

import argparse
import html
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="Model directory name, e.g. lgbm_ex_nwp_tdiff_sameh_dl33")
    ap.add_argument("--out", default="site", help="Output folder (default: site/)")
    args = ap.parse_args()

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
<title>Electricity price forecast NO1</title>
<style>
 body {{ font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
 img {{ max-width: 100%; }}
 table {{ border-collapse: collapse; width: 100%; font-size: .9rem; }}
 th, td {{ text-align: right; padding: .25rem .5rem; border-bottom: 1px solid #ddd; }}
 th:first-child, td:first-child {{ text-align: left; }}
 .meta {{ color: #666; font-size: .85rem; }}
</style></head><body>
<h1>Electricity price forecast – NO1</h1>
<p class="meta">Generated {html.escape(doc["generated_at"][:16].replace("T", " "))} ·
 origin {html.escape(doc["forecast_origin"][:16].replace("T", " "))} ·
 model {html.escape(doc["model_dir"])} (trained {html.escape(str(doc.get("model_trained_at", ""))[:16].replace("T", " "))}) ·
 EUR/NOK {doc["eur_nok"]:.4f} ({html.escape(doc["eur_nok_source"])})</p>
{img}
<p><a href="forecast.json">forecast.json</a> · <a href="forecast.csv">forecast.csv</a></p>
<table><thead><tr><th>Hour</th><th>h ahead</th><th>NOK/kWh</th><th>80 % interval</th></tr></thead>
<tbody>
{rows}
</tbody></table>
</body></html>
"""
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"Site written to {out} ({len(doc['horizons'])} hours, chart: {'yes' if img else 'no'})")


if __name__ == "__main__":
    main()
