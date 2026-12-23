"""Download the 10 real validation images from Wikimedia Commons (one-off acquisition).

Titles are listed explicitly below. For each, licence/author/URL are read from the
Commons API (not typed by hand) and the file is refused unless the licence is CC0,
public domain or CC BY. Writes images/<n>.jpg and images/SOURCES.csv
(filename,source_url,author,license). Stored files are Commons renderings at most
1280 px wide (the original if it is smaller); the source_url is the file page.

SOURCES.csv also pins a sha256 for every stored file. Behaviour:
  * file present, hash matches pin   -> kept ("ok")
  * file present, hash differs       -> error; never replaced (use --replace to override)
  * file missing                     -> downloaded, then checked against the pin;
                                        on mismatch the download is deleted and the run fails
  * --pin                            -> (maintainers) write sha256 column from the local files
Commons thumbnails are re-rendered server-side, so a legitimately different render
would fail the hash check; that is intended (the validation references depend on exact bytes).
"""
import argparse, csv, hashlib, html, json, re, time, urllib.parse, urllib.request
from common import ROOT, fail

TITLES = [  # (local name, Commons file title)
    ("golden_retriever", "Callie the golden retriever puppy.jpg"),
    ("zebra", "Masai Mara Zebra.jpg"),
    ("lighthouse", "Der Leuchtturm von Trézien im August 2025 01.jpg"),
    ("steam_locomotive", "Krauss 2-4-0 steam locomotive at Thachalom Railway Museum.jpg"),
    ("strawberries", "A Bowl Of Strawberries (63753985).jpeg"),
    ("giraffe", "Giraffa giraffa angolensis 247334327.jpg"),
    ("banana", "Banana - Q503.jpg"),
    ("bicycles", "Bikes (206845431).jpeg"),
    ("espresso_cup", "Coffee cup in hands at a cafe during a morning break with a focus on espresso served on a small plate.jpg"),
    ("mount_fuji", "Fuji, assorted - FujiAssorted6854.jpg"),
]
OK_LICENSE = re.compile(r"^(CC0|Public domain|CC BY \d\.\d)$")
UA = {"User-Agent": "convrt-validation/0.1 (research script)"}


def get(url):
    for attempt in range(6):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA)).read()
        except Exception as e:
            print("  retry:", e)
            time.sleep(20 * (attempt + 1))
    fail(f"download failed: {url}")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def commons_url(title):
    return "https://commons.wikimedia.org/wiki/File:" + urllib.parse.quote(title.replace(" ", "_"), safe="(),'!")


def read_sources(path):
    if not path.exists():
        return {}
    return {r["filename"]: r for r in csv.DictReader(path.open(newline="", encoding="utf-8"))}


def write_sources(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["filename", "source_url", "author", "license", "sha256"]); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", action="store_true", help="(maintainers) record sha256 of local files into SOURCES.csv")
    ap.add_argument("--replace", action="store_true", help="allow replacing local files whose hash differs from the pin")
    args = ap.parse_args()
    out = ROOT / "images"
    csv_path = out / "SOURCES.csv"
    known = read_sources(csv_path)
    pinned = {k: r.get("sha256", "") for k, r in known.items()}
    if not args.pin and not all(pinned.get(f"{n}.jpg") for n, _ in TITLES):
        fail("SOURCES.csv has no sha256 pins; refusing to download unpinned files (use --pin after a trusted download)")
    rows = []
    for name, title in TITLES:
        fname = f"{name}.jpg"; path = out / fname; pin = pinned.get(fname, "")
        meta = None
        if args.pin or not path.exists():
            q = urllib.parse.urlencode({
                "action": "query", "format": "json", "titles": "File:" + title, "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1280,
                "iiextmetadatafilter": "LicenseShortName|Artist"})
            time.sleep(5)
            j = json.loads(get("https://commons.wikimedia.org/w/api.php?" + q))
            page = next(iter(j["query"]["pages"].values()))
            if "imageinfo" not in page:
                fail(f"not found on Commons: {title}")
            ii = page["imageinfo"][0]; md = ii["extmetadata"]
            lic = md.get("LicenseShortName", {}).get("value", "")
            artist = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", md.get("Artist", {}).get("value", "")))).strip()
            if not OK_LICENSE.match(lic) or not artist or ii["mime"] != "image/jpeg":
                fail(f"{title}: rejected (licence={lic!r}, author={artist!r}, mime={ii['mime']})")
            meta = (artist, lic)
            if fname in known and (known[fname]["author"], known[fname]["license"]) != meta:
                fail(f"{fname}: Commons metadata changed (CSV has {known[fname]['author']!r}/{known[fname]['license']!r}, "
                     f"Commons now {meta}); review manually")
        if path.exists():
            h = sha256(path)
            if not args.pin and h != pin and not args.replace:
                fail(f"{fname}: local file hash {h} != pinned {pin}; refusing to replace or use it (--replace to override)")
            print(f"{fname}: local file present, sha256 {'pinned' if args.pin else 'matches pin'}")
        else:
            time.sleep(5)
            data = get(ii.get("thumburl") or ii["url"])
            h = hashlib.sha256(data).hexdigest()
            if h != pin:
                fail(f"{fname}: downloaded sha256 {h} != pinned {pin}; file not saved")
            path.write_bytes(data)
            print(f"{fname}: downloaded, sha256 verified")
        if meta is None:
            meta = (known[fname]["author"], known[fname]["license"])
        rows.append([fname, commons_url(title), meta[0], meta[1], h if args.pin else pin])
    if args.pin:
        write_sources(csv_path, rows)
        print("pinned hashes written to", csv_path)
    else:
        # SOURCES.csv must agree with this script's list (URL, author, licence)
        for r in rows:
            k = known[r[0]]
            if (k["source_url"], k["author"], k["license"]) != tuple(r[1:4]):
                fail(f"{r[0]}: SOURCES.csv differs from Commons/script data")
        print("all 10 images present and verified")


if __name__ == "__main__":
    main()
