"""Phase 4a: give every NMS record an approximate loss position and an uncertainty.

80% of NMS records have no coordinates, only free text such as
  "Tuskar, 0.5 miles NW of"  /  "Saltee Islands, Co Wexford, off"  /  "Fastnet, 56 miles SW 1/2 S of"
We resolve the place name against the open GeoNames gazetteer (Ireland + UK),
apply any "N miles <bearing> of" offset, and assign a 1-sigma uncertainty (km)
that reflects how vague the description is. Records that only name a coast or
country are left unlocated.

Output: data/processed/nms_located.parquet with columns
  loc_lat, loc_lon, loc_sigma_km, loc_method, loc_place
"""
from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GN_COLS = ["id", "name", "ascii", "alt", "lat", "lon", "fclass", "fcode", "country", "cc2", "adm1", "adm2", "adm3", "adm4",
           "pop", "elev", "dem", "tz", "mod"]
COMPASS = {p: i * 22.5 for i, p in enumerate(
    ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"])}
WORD_DIR = {"north": "N", "south": "S", "east": "E", "west": "W", "northeast": "NE", "northwest": "NW",
            "southeast": "SE", "southwest": "SW", "north-east": "NE", "north-west": "NW", "south-east": "SE", "south-west": "SW"}
VAGUE = re.compile(r"^(unknown|ireland|coast of ireland|irish coast|irish sea|atlantic|at sea|"
                   r"(north|south|east|west|n|s|e|w|nw|sw|ne|se|north-west|south-west|north-east|south-east)[ -]?(west|east)? ?coast( of ireland)?)\b", re.I)
STRIP_TAIL = re.compile(r"\b(harbour|harbor|bar|roads?|roadstead|quay|pier|strand|beach|coast|lighthouse|lh|lightship|lv|"
                        r"entrance|mouth|channel|sound|estuary|river|rocks?|point|head|bay|bank|island|islands|isle)$", re.I)
ALIASES = {"tuskar": "tuskar rock", "fastnet": "fastnet rock", "kish": "kish bank", "kingstown": "dun laoghaire",
           "queenstown": "cobh", "cove": "cobh", "dunmore": "dunmore east", "skelligs": "skellig michael",
           "the skelligs": "skellig michael", "smalls": "the smalls", "coningbeg": "coningbeg rock", "blaskets": "blasket islands",
           "the blaskets": "blasket islands", "bull rock": "the bull", "saltees": "saltee islands", "old head": "old head of kinsale",
           "kinsale head": "old head of kinsale", "daunt rock": "daunt rock", "daunts rock": "daunt rock", "arran islands": "aran islands",
           "tory": "tory island", "rathlin": "rathlin island", "inishtrahull": "inishtrahull", "eagle island": "eagle island",
           "blackwater bank": "blackwater bank", "wicklow": "wicklow", "derry": "londonderry", "galley head": "galley head",
           "copelands": "copeland islands", "maidens": "the maidens", "south rock": "south rock", "bailey": "baily",
           "poolbeg": "poolbeg lighthouse", "north bull": "bull island", "n bull": "bull island", "s bull": "sandymount strand",
           "south bull": "sandymount strand", "bishops": "bishops and clerks", "bardsey": "bardsey island", "holyhead": "holyhead"}
COUNTIES = ["carlow", "cavan", "clare", "cork", "donegal", "dublin", "galway", "kerry", "kildare", "kilkenny", "laois", "leitrim",
            "limerick", "longford", "louth", "mayo", "meath", "monaghan", "offaly", "roscommon", "sligo", "tipperary", "waterford",
            "westmeath", "wexford", "wicklow", "antrim", "down", "londonderry", "derry", "armagh", "fermanagh", "tyrone"]
# 1-sigma position uncertainty (km) by kind of named feature
SIGMA_BY_CLASS = {"T": 3.0, "U": 3.0, "H": 6.0, "S": 2.0, "L": 6.0, "P": 5.0, "A": 30.0, "R": 4.0, "V": 6.0}
PRIORITY = {"H": 0, "T": 0, "U": 0, "S": 1, "P": 1, "L": 2, "R": 3, "V": 3, "A": 4}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"['’`.]", "", s)
    s = re.sub(r"\bst\b", "saint", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def build_gazetteer() -> dict[str, list[tuple]]:
    frames = []
    for c in ("IE", "GB"):
        g = pd.read_csv(ROOT / f"data/raw/geonames/{c}.txt", sep="\t", names=GN_COLS, header=None, dtype=str,
                        keep_default_na=False, quoting=3)
        g["lat"] = g.lat.astype(float); g["lon"] = g.lon.astype(float)
        # keep the island of Ireland plus the UK west coast / Irish Sea approaches
        g = g[(g.lon < -2.5) & (g.lat > 49.5) & (g.lat < 59)]
        # buildings, roads and vegetation cause false hits ("Red Strand" -> a railway station); keep lighthouses only
        g = g[~g.fclass.isin(["R", "V"]) & ((g.fclass != "S") | g.fcode.isin(["LTHSE", "PIER", "HBR", "CSTL", "TOWR"]))]
        frames.append(g)
    g = pd.concat(frames, ignore_index=True)
    g["pop"] = pd.to_numeric(g["pop"], errors="coerce").fillna(0)
    gaz: dict[str, list[tuple]] = {}
    for r in g.itertuples():
        names = {r.name, r.ascii} | ({a for a in r.alt.split(",") if a and len(a) < 40} if r.alt else set())
        ent = (r.lat, r.lon, r.fclass, r.country, r.pop, r.name)
        for nm in names:
            k = norm(nm)
            if len(k) >= 3:
                gaz.setdefault(k, []).append(ent)
    return gaz


def county_centroids(gaz) -> dict[str, tuple[float, float]]:
    out = {}
    for c in COUNTIES:
        for key in (f"county {c}", f"{c} county", c):
            ents = [e for e in gaz.get(key, []) if e[2] == "A"]
            if ents:
                out[c] = (ents[0][0], ents[0][1]); break
    if "londonderry" in out:
        out["derry"] = out["londonderry"]
    return out


def pick(ents: list[tuple], near: tuple[float, float] | None) -> tuple | None:
    if not ents:
        return None
    if near is not None:
        def dkm(e):
            return math.hypot((e[0] - near[0]) * 111, (e[1] - near[1]) * 68)
        close = [e for e in ents if dkm(e) < 90]
        if close:
            ents = close
    # Irish before British, coastal/hydrographic features before towns, then bigger places
    return sorted(ents, key=lambda e: (e[3] != "IE", PRIORITY.get(e[2], 5), -e[4]))[0]


def lookup(text: str, gaz, near) -> tuple | None:
    k = norm(text)
    k = re.sub(r"\b(co|county)\s+\w+$", "", k).strip()
    k = re.sub(r"^(the|off|near|at|on|in)\s+", "", k)
    tries = [k, ALIASES.get(k, "")]
    k2 = STRIP_TAIL.sub("", k).strip()
    tries += [k2, ALIASES.get(k2, "")]
    words = k.split()
    if len(words) > 2:
        tries += [" ".join(words[:2]), " ".join(words[-2:])]
    for i, t in enumerate(tries):
        if t and len(t) >= 3 and t not in ("north", "south", "east", "west"):
            ents = gaz.get(t, [])
            if i >= 2:  # loosened spellings: Irish places only, to avoid chance matches in Britain
                ents = [e for e in ents if e[3] == "IE"]
            e = pick(ents, near)
            if e:
                return e
    return None


DIST_RE = re.compile(r"(?:c\.?\s*)?(\d+(?:\.\d+)?|half a|a)\s*(?:nautical\s*)?(miles?|nm|km|leagues?)\s*"
                     r"(?:to the\s*)?((?:N|S|E|W){1,3}|north[- ]?(?:east|west)?|south[- ]?(?:east|west)?|east|west)?\b", re.I)


def parse_offset(text: str) -> tuple[float, float | None] | None:
    """Return (distance_km, bearing_deg or None) from phrases like '12 miles ESE of'."""
    m = DIST_RE.search(text)
    if not m:
        return None
    q = m.group(1).lower()
    n = 0.5 if q == "half a" else 1.0 if q == "a" else float(q)
    unit = m.group(2).lower()
    km = n * (1.0 if unit == "km" else 5.556 if unit.startswith("league") else 1.852)
    b = m.group(3)
    bearing = None
    if b:
        b = WORD_DIR.get(b.lower().replace(" ", "-"), b.upper())
        bearing = COMPASS.get(b)
    return km, bearing


def locate(place: str, gaz, counties) -> dict:
    res = dict(loc_lat=np.nan, loc_lon=np.nan, loc_sigma_km=np.nan, loc_method="unlocated", loc_place="")
    if not isinstance(place, str) or not place.strip() or VAGUE.match(place.strip()):
        return res
    alt = place.split("/")[0]  # "A / B" gives alternatives; use the first
    parts = [p.strip() for p in alt.split(",") if p.strip()]
    county = None
    for p in parts:
        m = re.match(r"^(?:co\.?|county)\s+([A-Za-z]+)", p, re.I)
        if m and m.group(1).lower() in counties:
            county = m.group(1).lower()
    near = counties.get(county) if county else None
    ent = None
    for p in parts:
        if re.match(r"^(?:co\.?|county)\s", p, re.I) or DIST_RE.match(p):
            continue
        p_clean = DIST_RE.sub("", p)
        p_clean = re.sub(r"\b(off|near|offshore|outside|inside|entrance to|mouth of|of|from|the|between|about|approx\w*)\b", " ", p_clean, flags=re.I)
        ent = lookup(p_clean, gaz, near)
        if ent:
            break
    if ent is None:
        if county and near:
            res.update(loc_lat=near[0], loc_lon=near[1], loc_sigma_km=40.0, loc_method="county only", loc_place=f"Co. {county.title()}")
        elif parts and norm(parts[0]) in counties and counties.get(norm(parts[0])):
            c = counties[norm(parts[0])]
            res.update(loc_lat=c[0], loc_lon=c[1], loc_sigma_km=40.0, loc_method="county only", loc_place=parts[0])
        return res
    lat, lon, fclass = ent[0], ent[1], ent[2]
    sigma = SIGMA_BY_CLASS.get(fclass, 6.0)
    method = "place name"
    low = place.lower()
    if norm(ent[5]) in COUNTIES and fclass == "P" and len(parts) == 1:
        sigma, method = 15.0, "port/county name only"  # "Cork", "Wexford": the port or anywhere on that coast
    if re.search(r"\b(off|offshore|outside|near|between)\b", low):
        sigma *= 2.0; method = "place name (off/near)"
    off = parse_offset(place)
    if off:
        km, bearing = off
        if bearing is not None:
            lat += km * math.cos(math.radians(bearing)) / 111.2
            lon += km * math.sin(math.radians(bearing)) / (111.2 * math.cos(math.radians(lat)))
            sigma = max(2.0, 0.3 * km)  # bearing known: error grows with distance run
            method = "place + bearing/distance"
        else:
            sigma = max(sigma, 0.8 * km)  # distance but no direction: anywhere on a ring
            method = "place + distance (no bearing)"
    res.update(loc_lat=lat, loc_lon=lon, loc_sigma_km=sigma, loc_method=method, loc_place=ent[5])
    return res


def main() -> None:
    n = pd.read_parquet(ROOT / "data/processed/nms_clean.parquet")
    gaz = build_gazetteer()
    counties = county_centroids(gaz)
    print(f"gazetteer names: {len(gaz):,}; counties resolved: {len(counties)}")
    cache: dict[str, dict] = {}
    loc = [cache.setdefault(p, locate(p, gaz, counties)) for p in n.place_of_loss]
    L = pd.DataFrame(loc, index=n.index)
    # records that already carry coordinates: use them, with sigma from their precision tier
    sig = {"4+ dp (<=10 m nominal)": 0.3, "3 dp (~100 m)": 0.5, "arc-minute / 2 dp (~1-2 km)": 3.0, "whole degree (~100 km)": 60.0}
    has = n.has_pos.values
    shared = (n.n_same_coord.fillna(0) >= 3).values
    L.loc[has, "loc_lat"] = n.lat[has]; L.loc[has, "loc_lon"] = n.lon[has]
    L.loc[has, "loc_sigma_km"] = n.pos_tier[has].map(sig)
    L.loc[has & shared, "loc_sigma_km"] = np.maximum(L.loc[has & shared, "loc_sigma_km"], 30.0)
    L.loc[has, "loc_method"] = "NMS coordinates"
    out = pd.concat([n, L], axis=1)
    out.to_parquet(ROOT / "data/processed/nms_located.parquet", index=False)
    print(out.loc_method.value_counts().to_string())
    un = out[~out.has_pos]
    print(f"\nunpositioned records now located: {(un.loc_method != 'unlocated').mean():.1%} of {len(un)}")
    print("sigma km quantiles (located, previously unpositioned):",
          un.loc_sigma_km.dropna().quantile([.1, .5, .9]).round(1).to_dict())
    print("\nmost common still-unlocated places:\n", un[un.loc_method == "unlocated"].place_of_loss.value_counts().head(25).to_string())
    s = un[un.loc_method != "unlocated"].sample(14, random_state=2)
    print("\nspot check:\n", s[["place_of_loss", "loc_place", "loc_method", "loc_sigma_km"]].to_string(index=False))


if __name__ == "__main__":
    main()
