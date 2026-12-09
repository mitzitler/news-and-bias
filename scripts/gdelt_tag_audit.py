"""Audit every NATURAL_DISASTER_* GKG theme to decide which to map, review or exclude.

Samples random 15-minute GDELT 2.0 GKG files, then for each disaster tag reports:
  articles      distinct article URLs carrying the tag
  domains       distinct hostnames (low count / high top_domain_share = boilerplate)
  hazard        what the given hazards.py gkg_hazards() maps it to
  corroborated  share also carrying another disaster tag that maps to a real hazard
  url_hit       share whose URL mentions a disaster word (independent of GDELT tagging)
  on_topic      share with either signal -- the main number to judge a tag by
  verdict       keep / review / exclude-candidate / too-few (heuristic, read the examples)
  lift_themes   non-disaster themes over-represented vs. all disaster articles
                (e.g. IMMIGRATION for ICE) -- tells you *what else* the tag is catching
  examples      on-topic and off-topic URLs to eyeball

Usage (from the repo root):
  make audit-tags
  make audit-tags ARGS="--files 150 --start 2020-01-01 --end 2025-12-31"
  uv run python scripts/gdelt_tag_audit.py --hazards path/to/other/hazards.py

--hazards defaults to src/news_and_bias/hazards.py when it exists; without it the
hazard column is blank and corroboration counts any other disaster tag.
Writes docs/gdelt_tag_audit.md (committed) and .csv (gitignored). Downloads are
cached in data/gdelt_tag_audit_cache so reruns only fetch new files. Stdlib only.
"""

import argparse
import csv
import importlib.util
import random
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

GDELT = "https://data.gdeltproject.org/gdeltv2"
PREFIX = "NATURAL_DISASTER_"
ROOT = Path(__file__).resolve().parents[1]

# Static context written into every report; counts are from GDELT's Nov 2021 themes lookup.
SOURCES_SECTION = """
## Where these tags come from

GDELT does not publish how `NATURAL_DISASTER_*` tags are assigned or which words trigger them.

- The [GKG 2.1 codebook](http://data.gdeltproject.org/documentation/GDELT-Global_Knowledge_Graph_Codebook-V2.1.pdf)
  says only that `V1THEMES` (column 7) is "the list of all Themes found in the document" and that
  `V2ENHANCEDTHEMES` (column 8) adds "the character offsets of approximately where in the document
  they were found". It points to the Category List for the full list of themes.
- The [Category List](http://data.gdeltproject.org/documentation/GDELT-Global_Knowledge_Graph_CategoryList.xlsx)
  defines only the parent theme, `NATURAL_DISASTER`: "From floods to coldsnaps, wildfires to
  tornadoes". None of the subtags (`_ICE`, `_BLIZZARD`, ...) are listed.
- The [themes lookup](https://blog.gdeltproject.org/new-november-2021-gkg-2-0-themes-lookup/)
  ([file](https://data.gdeltproject.org/api/v2/guides/LOOKUP-GKGTHEMES.TXT)) counts every theme
  seen in the archive: 187 `NATURAL_DISASTER_*` subtags. It is an inventory, not a keyword list.
- The UK Office for National Statistics
  [studied GDELT for disaster reporting](https://www.ons.gov.uk/peoplepopulationandcommunity/birthsdeathsandmarriages/deaths/methodologies/explorationoftheglobaldatabaseofeventslanguageandtonegdeltwithspecificapplicationtodisasterreporting)
  and found that "the mechanism behind GDELT's theme allocation to articles is not clear, generally
  it maps words or phrases found in the text to themes", and that "filtering articles based on the
  theme of 'NATURAL_DISASTER' and identifying specific disasters in GDELT is difficult". It gives
  no precision figures.

The text after `NATURAL_DISASTER_` appears to be the literal word or phrase matched (`_FLOODED`,
`_RICHTER_SCALE`, `_OVERFLOWED_ITS_BANKS`), whatever its meaning. This is inferred from the tag
names and this audit, not documented. It explains the false matches, and it is archive-wide, not
a quirk of this sample:

| tag | articles in the whole archive (themes lookup) |
|---|---|
| ICE | 11.0M (the most common subtag) |
| EARTHQUAKE | 7.1M |
| FLOOD | 6.5M |
| DROWNING | 1.5M |
| CHILL | 1.1M |
| FAMINE | 0.85M |
| BLIZZARD | 0.71M |

That is why tags have to be judged empirically, as below.
"""
DEFAULT_HAZARDS = ROOT / "src" / "news_and_bias" / "hazards.py"

# Words that, in a URL slug, suggest the article is really about a natural hazard. Matched
# against whole words only (and adjacent pairs, so "heat-wave" = "heatwave"): a bare substring
# search counts "ukraine" as rain, "policy" as icy and "insurgents" as surge.
DISASTER_WORDS = re.compile(
    r"(flash)?floods?|flood(ed|ing|water|waters)|"
    r"(snow|thunder|wind|ice|dust|sand|hail|rain|winter|tropical)?storms?|stormy|"
    r"snow(s|y|fall|falls|ing)?|blizzards?|hurricanes?|typhoons?|cyclones?|"
    r"tornado(e?s)?|twisters?|(earth)?quakes?|temblors?|tremors?|aftershocks?|tsunamis?|"
    r"volcano(e?s)?|volcanic|erupt(s|ed|ing|ion|ions)?|lava|"
    r"(wild|bush|brush|forest|grass)fires?|fireweather|heatwaves?|extremeheat|coldsnaps?|"
    r"freez(e|es|ing)|frigid|windchill|arcticblast|icy|sleet|frost(s|y|bite)?|"
    r"avalanches?|(land|mud)slides?|droughts?|monsoons?|rains?|rainy|rainfall|downpours?|"
    r"weather|nws|noaa|evacuat(e|es|ed|ing|ion|ions)|disasters?|fema|poweroutages?|"
    r"hail(stones?)?|lightning|winds?|windy|fog(gy)?|surges?|erosion",
    re.I,
)


def url_mentions_disaster(url: str) -> bool:
    words = re.findall(r"[a-z]+", urlsplit(url).path.lower())
    pairs = [a + b for a, b in zip(words, words[1:], strict=False)]
    return any(DISASTER_WORDS.fullmatch(word) for word in words + pairs)


def sample_urls(start: datetime, end: datetime, n: int, seed: int) -> list[str]:
    slots = int((end - start).total_seconds() // 900)
    rng = random.Random(seed)
    stamps = sorted(start + timedelta(minutes=15 * i) for i in rng.sample(range(slots), n))
    return [f"{GDELT}/{t:%Y%m%d%H%M%S}.gkg.csv.zip" for t in stamps]


def fetch(url: str, cache: Path) -> Path | None:
    path = cache / url.rsplit("/", 1)[1]
    if not path.exists():
        try:
            with urllib.request.urlopen(url, timeout=90) as resp:
                data = resp.read()
        except Exception as exc:  # some 15-minute slots are missing
            print(f"skip {url}: {exc}")
            return None
        path.write_bytes(data)
    return path


def articles(path: Path):
    """Yield (url, themes) for each GKG row with at least one disaster tag."""
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as raw:
        for raw_line in raw:
            fields = raw_line.decode("utf-8", "replace").rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            # V1Themes (7) and V2EnhancedThemes (8, "THEME,offset;...")
            themes = {e.split(",", 1)[0].strip() for e in f"{fields[7]};{fields[8]}".split(";")}
            themes.discard("")
            if any(t.startswith(PREFIX) for t in themes):
                yield fields[4], themes


def load_mapper(path: str | None):
    if not path:
        return None
    spec = importlib.util.spec_from_file_location("hazards", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.gkg_hazards


def verdict(n: int, on_topic: float, min_n: int, keep: float, exclude: float) -> str:
    if n < min_n:
        return "too-few"
    if on_topic >= keep:
        return "keep"
    if on_topic < exclude:
        return "exclude-candidate"
    return "review"


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--files", type=int, default=40, help="15-minute GKG files to sample")
    p.add_argument("--start", default="2023-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--hazards",
        default=str(DEFAULT_HAZARDS) if DEFAULT_HAZARDS.exists() else None,
        help="hazards.py exposing gkg_hazards(); enables mapping columns",
    )
    p.add_argument("--note", default="", help="extra line for the report header")
    p.add_argument("--min-n", type=int, default=10, help="below this, verdict is too-few")
    p.add_argument("--keep", type=float, default=0.6, help="on_topic share for keep")
    p.add_argument(
        "--exclude", type=float, default=0.3, help="on_topic share below this = exclude-candidate"
    )
    p.add_argument(
        "--out", default=str(ROOT / "docs" / "gdelt_tag_audit"), help="output prefix for .csv/.md"
    )
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.files < 1:
        p.error("--files must be at least 1")

    gkg_hazards = load_mapper(args.hazards)
    mapped = {}  # tag -> hazard string, memoized

    def hazard_of(tag: str) -> str:
        if gkg_hazards is None:
            return ""
        if tag not in mapped:
            mapped[tag] = ",".join(gkg_hazards([tag]))
        return mapped[tag]

    def is_real_hazard(tag: str) -> bool:
        return tag.startswith(PREFIX) and (
            gkg_hazards is None or hazard_of(tag) not in ("", "unmapped_gdelt")
        )

    cache = ROOT / "data" / "gdelt_tag_audit_cache"
    cache.mkdir(parents=True, exist_ok=True)
    urls = sample_urls(
        datetime.fromisoformat(args.start), datetime.fromisoformat(args.end), args.files, args.seed
    )
    with ThreadPoolExecutor(args.workers) as pool:
        paths = [path for path in pool.map(lambda u: fetch(u, cache), urls) if path]
    print(f"read {len(paths)}/{len(urls)} files")

    seen = set()
    base_themes = Counter()  # non-disaster themes across all disaster articles
    n_base = 0
    count = Counter()
    corroborated = Counter()
    url_hit = Counter()
    on_topic = Counter()
    domains = defaultdict(Counter)
    co_themes = defaultdict(Counter)
    examples = defaultdict(lambda: {"on": [], "off": []})

    for path in paths:
        for url, themes in articles(path):
            if url in seen:
                continue
            seen.add(url)
            n_base += 1
            context = {t for t in themes if not t.startswith("NATURAL_DISASTER")}
            base_themes.update(context)
            tags = {t for t in themes if t.startswith(PREFIX)}
            hit = url_mentions_disaster(url)
            host = urlsplit(url).hostname or "?"
            for tag in tags:
                count[tag] += 1
                corr = any(is_real_hazard(o) for o in tags - {tag})
                corroborated[tag] += corr
                url_hit[tag] += hit
                on_topic[tag] += corr or hit
                domains[tag][host] += 1
                co_themes[tag].update(context)
                bucket = examples[tag]["on" if corr or hit else "off"]
                if len(bucket) < 4:
                    bucket.append(url)

    results = []
    for tag, n in count.most_common():
        lifts = []
        for theme, k in co_themes[tag].items():
            if k < max(5, 0.1 * n):
                continue
            lift = (k / n) / (base_themes[theme] / n_base)
            if lift >= 2:
                lifts.append((lift, theme, k))
        lifts.sort(reverse=True)
        top_host, top_n = domains[tag].most_common(1)[0]
        share = on_topic[tag] / n
        results.append(
            {
                "tag": tag,
                "articles": n,
                "domains": len(domains[tag]),
                "top_domain_share": round(top_n / n, 2),
                "top_domain": top_host,
                "hazard": hazard_of(tag),
                "corroborated": round(corroborated[tag] / n, 2),
                "url_hit": round(url_hit[tag] / n, 2),
                "on_topic": round(share, 2),
                "verdict": verdict(n, share, args.min_n, args.keep, args.exclude),
                "lift_themes": "; ".join(f"{t} x{lift:.1f} ({k})" for lift, t, k in lifts[:4]),
                "on_topic_examples": " ".join(examples[tag]["on"]),
                "off_topic_examples": " ".join(examples[tag]["off"]),
            }
        )

    # Bail out before opening the reports, so a failed run never truncates the last good ones.
    if not results:
        raise SystemExit(
            f"no disaster-tagged articles in {len(paths)}/{len(urls)} files; reports left unchanged"
        )

    out = Path(args.out)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    order = {"exclude-candidate": 0, "review": 1, "keep": 2, "too-few": 3}
    with open(out.with_suffix(".md"), "w") as f:
        hazards = Path(args.hazards).resolve() if args.hazards else None
        if hazards and hazards.is_relative_to(ROOT):
            hazards = hazards.relative_to(ROOT)
        f.write(
            "# GDELT disaster tag audit\n\n"
            "Generated by `scripts/gdelt_tag_audit.py` (rerun with `make audit-tags`). "
            "Verdicts are a heuristic; read the off-topic examples before excluding a tag.\n\n"
            f"- Sample: {n_base} distinct disaster-tagged articles from {len(paths)} random "
            f"15-minute GKG files, {args.start} to {args.end}, seed {args.seed}\n"
            f"- Hazard mapping: `{hazards or 'none'}`\n"
            "- on_topic = has another mapped hazard tag OR a whole disaster word in the URL; "
            f"keep >= {args.keep}, exclude-candidate < {args.exclude}, "
            f"too-few < {args.min_n} articles\n"
            "- over-represented themes = non-disaster GKG themes at least 2x more common "
            "with this tag than across all disaster articles\n"
        )
        if args.note:
            f.write(f"- {args.note}\n")
        f.write(SOURCES_SECTION)
        for v in sorted(order, key=order.get):
            group = [r for r in results if r["verdict"] == v]
            if not group:
                continue
            f.write(
                f"\n## {v} ({len(group)})\n\n"
                "| tag | n | hazard | on_topic | corr | url | domains | over-represented themes |\n"
                "|---|---|---|---|---|---|---|---|\n"
            )
            for r in group:
                cells = [r["tag"].removeprefix(PREFIX)] + [
                    r[k]
                    for k in ("articles", "hazard", "on_topic", "corroborated", "url_hit")
                    + ("domains", "lift_themes")
                ]
                f.write("| " + " | ".join(map(str, cells)) + " |\n")
            if v in ("exclude-candidate", "review"):
                f.write("\nOff-topic examples:\n\n")
                for r in group:
                    if r["off_topic_examples"]:
                        f.write(
                            f"- **{r['tag'].removeprefix(PREFIX)}**: "
                            + ", ".join(r["off_topic_examples"].split())
                            + "\n"
                        )

    print(f"\n{'tag':<38}{'n':>6}  {'hazard':<16}{'on':>5}{'corr':>6}{'url':>6}  verdict")
    for r in sorted(results, key=lambda r: (order[r["verdict"]], -r["articles"])):
        print(
            f"{r['tag'].removeprefix(PREFIX):<38}{r['articles']:>6}  {r['hazard'][:15]:<16}"
            f"{r['on_topic']:>5}{r['corroborated']:>6}{r['url_hit']:>6}  {r['verdict']}"
        )
    print(f"\nwrote {out.with_suffix('.csv')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
