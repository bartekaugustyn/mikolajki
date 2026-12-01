"""
prepare_cache_lights.py - jednorazowe przygotowanie danych do notebooka "Światła Mikołaja".

Co robi:
  1. Geometrie z OpenStreetMap (Overpass API): lotnisko Rovaniemi (aeroway=aerodrome)
     i droga krajowa nr 4 (E75) od Rovaniemi w stronę Sodankylä -> aoi_lights/*.geojson
     Lokalizacje "domów Mikołaja" mają współrzędne sprawdzone w OSM Nominatim (2026-11-30).
  2. Roczne światła nocne VIIRS z MajorTOM (EODATA: geoAI-training/MajorTOM/Core-VIIRS-Nighttime-Light),
     lata 2015-2024. Źródło: EOG Annual VNL V2, jednostka nW·cm⁻²·sr⁻¹. Warstwy:
        average        średnia radiancja BEZ maski tła (widać szum, zorzę, odbicia)
        average_masked średnia z tłem wyzerowanym przez producenta
        cf_cvg         liczba bezchmurnych nocnych obserwacji w roku
     MajorTOM tnie Ziemię na komórki ok. 10 x 10 km (siatka 10 m w lokalnym UTM, zapis zlib w GeoParquet).
     Potrzebne komórki i pliki wyliczamy ze wzoru siatki MajorTOM, sklejamy je i uśredniamy do siatki 250 m.
  3. Populacja GHS-POP (EODATA: auxdata/external/pop_count_ghs_jrc, 2015-2021; plik trzyma liczbę osób x 100).
  Okna: 60 x 60 km wokół każdej lokalizacji (część A) i duże okno Rovaniemi-Sodankylä (część B),
  w układach metrycznych (Finlandia EPSG:3067, pozostałe lokalne UTM / SWEREF99), piksel 250 m
  -> cache_lights/<miejsce>_<warstwa>_<rok>.tif

Dostęp do danych: S3 Copernicus Data Space Ecosystem (https://eodata.dataspace.copernicus.eu) z kluczami użytkownika
w pliku cdse_creds.cfg (format AWS, jak dla s5cmd; patrz cdse.py). Nie potrzeba montażu /eodata ani VM CREODIAS.
Pliki GeoParquet MajorTOM (ok. 1.2 GB każdy) nie są pobierane w całości: czytamy tylko kolumnę tile_id
i te grupy wierszy (row groups), w których leżą potrzebne komórki, a z GeoTIFF (COG) tylko okna nad naszymi miejscami.

Uruchomienie:
    python prepare_cache_lights.py [--creds cdse_creds.cfg] [--profile default] [--out cache_lights]
Czas: kilkanaście-kilkadziesiąt minut (zależnie od łącza), wynik ok. 15 MB na dysku.
"""
import argparse
import json
import time
import warnings
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
import requests
from affine import Affine
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely import wkb
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import linemerge, unary_union

from cdse import s3_glob, s3fs, use_cdse_credentials

HERE = Path(__file__).resolve().parent
AOI = HERE / "aoi_lights"
CACHE = HERE / "cache_lights"
YEARS = range(2015, 2025)                         # lata dostępne w MajorTOM Core-VIIRS-Nighttime-Light
POP_YEARS = range(2015, 2022)                     # GHS-POP w OpenLandMap kończy się na 2021
RES = 250                                         # m
MT_DIR = "eodata/geoAI-training/MajorTOM/Core-VIIRS-Nighttime-Light"   # ścieżka w S3 (pyarrow)
warnings.filterwarnings("ignore", message="Mean of empty slice")
AGG = 8                                           # 1056 px x 10 m -> 132 px x 80 m przy odczycie każdej komórki
MT_LAYERS = {"avg": ("average", "<f4"), "avgmask": ("average_masked", "<f4"), "cfcvg": ("cf_cvg", "<u2")}
LIGHTS = "/vsis3/eodata/auxdata/external/nightlights_average_viirs_v21/arco/nightlights_average_viirs_v21_m_500m_s_{y}0101_{y}1231_go_epsg_4326_v20230823.tif"
POP = "/vsis3/eodata/auxdata/external/pop_count_ghs_jrc/arco/pop_count_ghs_jrc_m_100m_s_{y}0101_{y}1231_go_epsg_4326_v20230620.tif"

# id: (nazwa, tradycja, lat, lon, EPSG metryczny) - współrzędne z OSM Nominatim
PLACES = {
    "santa_village":  ("Santa Claus Village, Rovaniemi (FI)", "oficjalna wioska Mikołaja", 66.5433, 25.8458, 3067),
    "korvatunturi":   ("Korvatunturi (FI)", "fińska tradycja, dom Joulupukki", 68.0745, 29.3268, 3067),
    "north_pole_ak":  ("North Pole, Alaska (US)", "Santa Claus House", 64.7546, -147.3431, 32606),
    "uummannaq":      ("Uummannaq (GL)", "tradycja duńska", 70.6746, -52.1268, 32622),
    "mora_tomteland": ("Tomteland koło Mory (SE)", "park tematyczny Mikołaja", 60.8778, 14.5126, 3006),
    "drobak":         ("Drøbak (NO)", "dom świąteczny i poczta Mikołaja", 59.6633, 10.6293, 25832),
}
EXTRA_POINTS = {"rovaniemi_centrum": (66.4977, 25.7194), "sodankyla": (67.4167, 26.5900)}
HALF_A = 30_000                                   # okno 60 x 60 km
# część B: okno w EPSG:3067 względem wioski: 60 km na W/E, 40 km na S, 110 km na N (do Sodankylä)
B_EXTENT = (-60_000, -40_000, 60_000, 110_000)

OVERPASS = ["https://overpass-api.de/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter"]


def overpass(query):
    for attempt in range(6):
        url = OVERPASS[attempt % len(OVERPASS)]
        try:
            r = requests.post(url, data={"data": query}, timeout=120, headers={"User-Agent": "edu-notebook-xmas/1.0"})
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                return r.json()["elements"]
        except requests.RequestException:
            pass
        time.sleep(5)
    raise RuntimeError("Overpass nie odpowiada")


def build_aoi():
    AOI.mkdir(exist_ok=True)
    rows = [dict(id=k, nazwa=v[0], tradycja=v[1], epsg=v[4], geometry=Point(v[3], v[2])) for k, v in PLACES.items()]
    rows += [dict(id=k, nazwa=k, tradycja="", epsg=3067, geometry=Point(lon, lat)) for k, (lat, lon) in EXTRA_POINTS.items()]
    gpd.GeoDataFrame(rows, crs=4326).to_file(AOI / "miejsca.geojson")

    # lotnisko Rovaniemi
    el = overpass('[out:json][timeout:90];way["aeroway"="aerodrome"](66.53,25.75,66.60,25.90);out geom;')
    polys = [Polygon([(p["lon"], p["lat"]) for p in e["geometry"]]) for e in el if len(e.get("geometry", [])) > 3]
    ap = gpd.GeoDataFrame({"nazwa": ["Rovaniemi Airport (EFRO)"]}, geometry=[unary_union(polys)], crs=4326)
    ap.to_file(AOI / "rovaniemi_airport.geojson")

    # droga nr 4 (E75): odcinki z OSM łączymy w jeden ciąg od Rovaniemi na północ do Sodankylä.
    # Drogi dwujezdniowe dają równoległe odcinki, więc linemerge zostawia rozgałęzienia:
    # idziemy zachłannie od końca do końca, zawsze w stronę dalszego punktu na północy.
    el = overpass('[out:json][timeout:90];way["highway"]["ref"~"(^|;)4(;|$)"](66.45,25.55,67.50,26.80);out geom;')
    lines = [LineString([(p["lon"], p["lat"]) for p in e["geometry"]]) for e in el]
    merged = linemerge(unary_union(lines))
    parts = list(gpd.GeoSeries(list(merged.geoms), crs=4326).to_crs(3067))
    centrum = gpd.GeoSeries([Point(EXTRA_POINTS["rovaniemi_centrum"][::-1])], crs=4326).to_crs(3067).iloc[0]
    sodankyla_y = gpd.GeoSeries([Point(EXTRA_POINTS["sodankyla"][::-1])], crs=4326).to_crs(3067).iloc[0].y
    ends = [(i, Point(p.coords[k])) for i, p in enumerate(parts) for k in (0, -1)]
    start_i, start_pt = min(ends, key=lambda e: e[1].distance(centrum))
    cur = start_pt
    coords, used = [], set()
    while cur.y < sodankyla_y:
        cand = []
        for i, p in enumerate(parts):
            if i in used:
                continue
            for c in (list(p.coords), list(p.coords)[::-1]):
                if Point(c[0]).distance(cur) < 50 and c[-1][1] > cur.y:
                    cand.append((i, c))
        if not cand:
            break
        i, c = max(cand, key=lambda t: t[1][-1][1])     # odcinek, który kończy się najdalej na północy
        used.add(i)
        coords += c
        cur = Point(c[-1])
    g = LineString(coords)
    gpd.GeoDataFrame({"nazwa": ["droga nr 4 / E75"]}, geometry=[g], crs=3067).to_crs(4326).to_file(AOI / "road4_transect.geojson")

    # obszar referencyjny "ciemnego nieba": 20 x 20 km wokół Korvatunturi
    k = gpd.GeoSeries([Point(PLACES["korvatunturi"][3], PLACES["korvatunturi"][2])], crs=4326).to_crs(3067).iloc[0]
    dark = box(k.x - 10_000, k.y - 10_000, k.x + 10_000, k.y + 10_000)
    gpd.GeoDataFrame({"nazwa": ["ciemne niebo: 20 x 20 km wokół Korvatunturi"]}, geometry=[dark], crs=3067).to_crs(4326).to_file(AOI / "dark_reference.geojson")
    print("AOI zapisane w", AOI, "| droga nr 4:", round(g.length / 1000, 1), "km")


def cut(src_path, dst_crs, bounds, resampling, out_path, dtype, scale=1.0):
    """Wycina okno z globalnego COG (EPSG:4326) i przelicza je na siatkę metryczną 250 m."""
    minx, miny, maxx, maxy = bounds
    W, H = int((maxx - minx) / RES), int((maxy - miny) / RES)
    dst_tr = from_origin(minx, maxy, RES, RES)
    out = np.zeros((H, W), np.float32)
    with rasterio.open(src_path) as s:
        lon0, lat0, lon1, lat1 = transform_bounds(dst_crs, s.crs, *bounds, densify_pts=50)
        win = rasterio.windows.from_bounds(lon0 - 0.05, lat0 - 0.05, lon1 + 0.05, lat1 + 0.05, s.transform)
        src = s.read(1, window=win).astype(np.float32)
        src_tr = s.window_transform(win)
        nod = s.nodata
    if nod is not None:
        src[src == nod] = np.nan
    reproject(src * scale, out, src_transform=src_tr, src_crs="EPSG:4326", dst_transform=dst_tr, dst_crs=dst_crs,
              resampling=resampling, src_nodata=np.nan, dst_nodata=np.nan)
    with rasterio.open(out_path, "w", driver="GTiff", width=W, height=H, count=1, dtype=dtype, crs=dst_crs,
                       transform=dst_tr, compress="deflate", nodata=None) as d:
        d.write(np.nan_to_num(out).astype(dtype), 1)


def windows():
    """Okna analizy: {id: (epsg, (minx, miny, maxx, maxy))} w metrach, wyrównane do siatki 250 m."""
    jobs = {}
    for pid, (_, _, lat, lon, epsg) in PLACES.items():
        p = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(epsg).iloc[0]
        x0, y0 = round(p.x / RES) * RES, round(p.y / RES) * RES
        jobs[pid] = (epsg, (x0 - HALF_A, y0 - HALF_A, x0 + HALF_A, y0 + HALF_A))
    sv = gpd.GeoSeries([Point(PLACES["santa_village"][3], PLACES["santa_village"][2])], crs=4326).to_crs(3067).iloc[0]
    x0, y0 = round(sv.x / RES) * RES, round(sv.y / RES) * RES
    jobs["rovaniemi_region"] = (3067, (x0 + B_EXTENT[0], y0 + B_EXTENT[1], x0 + B_EXTENT[2], y0 + B_EXTENT[3]))
    return jobs


def build_pop():
    """Populacja GHS-POP: plik trzyma liczbę osób x 100 na piksel 100 m; dzielimy przez 100 i sumujemy do 250 m."""
    CACHE.mkdir(exist_ok=True)
    for pid, (epsg, bounds) in windows().items():
        for y in POP_YEARS:
            cut(POP.format(y=y), f"EPSG:{epsg}", bounds, Resampling.sum, CACHE / f"{pid}_pop_{y}.tif", "float32", scale=0.01)
    print("  populacja gotowa")


# ----------------------------------------------------------------------------- MajorTOM
# Siatka MajorTOM (Francis i Czerkawski 2024): wiersze co 180°/ceil(pi*R/D) szerokości, w każdym wierszu
# ceil(obwód_równoleżnika/D) kolumn. Komórki danych: D = 10 km (tile_id 'MT10_740U_114R'), pliki są
# pogrupowane w bloki tej samej siatki z D = 1000 km (nazwa pliku '..._MT24_1000_7U_1R-00.parquet').
R_EQ = 6378.137                                   # km, promień równikowy użyty w MajorTOM


def mt_row_col(lat, lon, dist_km):
    """Indeks wiersza i kolumny komórki MajorTOM zawierającej punkt (lat, lon) oraz jej lewy dolny róg i rozmiar w stopniach."""
    dlat = 180 / np.ceil(np.pi * R_EQ / dist_km)
    r = int(np.floor(lat / dlat))
    n = np.ceil(2 * np.pi * R_EQ * np.cos(np.radians(r * dlat)) / dist_km)
    dlon = 360 / n
    return r, int(np.floor(lon / dlon)), r * dlat, dlat, dlon


def mt_label(r, c):
    return (f"{r}U" if r >= 0 else f"{-r}D") + "_" + (f"{c}R" if c >= 0 else f"{-c}L")


def mt_cells_for_windows():
    """Komórki 10 km przecinające nasze okna (z zapasem 1 komórki) i blok 1000 km, w którym leży każda z nich."""
    path = CACHE / "majortom_cells.parquet"
    if path.exists():
        return pd.read_parquet(path)
    rows = []
    for pid, (epsg, bounds) in windows().items():
        lon0, lat0, lon1, lat1 = transform_bounds(f"EPSG:{epsg}", "EPSG:4326", *bounds, densify_pts=50)
        r0, _, _, dlat, _ = mt_row_col(lat0, lon0, 10)
        r1 = mt_row_col(lat1, lon0, 10)[0]
        for r in range(r0 - 1, r1 + 2):
            lat_r = r * dlat + dlat / 2
            _, c0, _, _, dlon = mt_row_col(lat_r, lon0, 10)
            c1 = mt_row_col(lat_r, lon1, 10)[1]
            for c in range(c0 - 1, c1 + 2):
                br, bc, *_ = mt_row_col(r * dlat, c * dlon, 1000)      # blok wg lewego dolnego rogu komórki
                rows.append(dict(tile_id="MT10_" + mt_label(r, c), okno=pid, block=mt_label(br, bc),
                                 minx=c * dlon, miny=r * dlat, maxx=(c + 1) * dlon, maxy=(r + 1) * dlat))
    cells = pd.DataFrame(rows)
    print(f"  komórek MajorTOM do pobrania: {cells.tile_id.nunique()} w {cells.block.nunique()} blokach")
    return cells


def mt_read_year(year, cells):
    """Czyta warstwy MT_LAYERS dla potrzebnych komórek z plików danego roku. Zwraca {tile_id: dict(crs, gt, warstwy, file)}."""
    yy = str(year)[2:]
    want = set(cells.tile_id)
    blocks = sorted(set(cells.block))
    fs = s3fs()
    files = sorted({f for b in blocks for f in s3_glob(fs, f"{MT_DIR}/{year}", f"*_MT{yy}_1000_{b}-*.parquet")})
    out = {}

    def one(f):
        res = {}
        err = None
        for attempt in range(4):
            try:
                pf = pq.ParquetFile(f, filesystem=fs)
                ids = pf.read(columns=["tile_id"]).column("tile_id").to_pylist()
                pos = [(g, r) for g in range(pf.num_row_groups) for r in range(pf.metadata.row_group(g).num_rows)]
                need = defaultdict(list)
                for k, tid in enumerate(ids):
                    if tid in want:
                        need[pos[k][0]].append((pos[k][1], tid))
                cols = ["crs", "geotransform"] + [c for c, _ in MT_LAYERS.values()]
                for g, items in need.items():
                    t = pf.read_row_group(g, columns=cols)
                    for r, tid in items:
                        gt = list(t.column("geotransform")[r].as_py())
                        gt[1] *= AGG                               # piksel 10 m -> 80 m (VIIRS i tak widzi ok. 460-750 m)
                        gt[5] *= AGG
                        d = {"crs": t.column("crs")[r].as_py(), "gt": gt, "file": f.split("/")[-1]}
                        for key, (col, dt) in MT_LAYERS.items():
                            a = np.frombuffer(zlib.decompress(t.column(col)[r].as_py()), dtype=dt)
                            n = int(round(np.sqrt(a.size)))
                            # od razu uśredniamy bloki AGG x AGG: 688 komórek x 3 warstwy w 10 m to ok. 9 GB RAM, w 80 m ok. 150 MB
                            b = a.reshape(n // AGG, AGG, n // AGG, AGG).astype(np.float32)
                            d[key] = np.nanmean(b, axis=(1, 3)).astype(np.float32)
                        res[tid] = d
                return res
            except Exception as e:
                err = e
                time.sleep(3)
        print("  ! błąd odczytu", f, err)
        return res

    with ThreadPoolExecutor(3) as ex:                           # CDSE: max 4 równoległe połączenia na konto (inaczej HTTP 429)
        for part in ex.map(one, files):
            out.update(part)
    print(f"  {year}: {len(files)} plików, znaleziono {len(out)} z {len(want)} komórek "
          f"(brakujące to zwykle morze: MajorTOM ma tylko komórki z lądem)")
    return out


def build_lights_majortom():
    CACHE.mkdir(exist_ok=True)
    cells = mt_cells_for_windows()
    for year in YEARS:
        t0 = time.time()
        data = mt_read_year(year, cells)
        if "file" not in cells:                                   # zapamiętaj, w którym pliku leży każda komórka (dla notebooka)
            cells["file"] = cells.tile_id.map(lambda t: data[t]["file"].replace(f"MT{str(year)[2:]}", "MT24") if t in data else None)
            cells.to_parquet(CACHE / "majortom_cells.parquet")
        for pid, (epsg, bounds) in windows().items():
            minx, miny, maxx, maxy = bounds
            W, H = int((maxx - minx) / RES), int((maxy - miny) / RES)
            dst_tr = from_origin(minx, maxy, RES, RES)
            for key in MT_LAYERS:
                dst = np.full((H, W), np.nan, np.float32)
                for tid in cells[cells.okno == pid].tile_id.unique():
                    if tid not in data:
                        continue
                    d = data[tid]
                    reproject(d[key], dst, src_transform=Affine.from_gdal(*d["gt"]), src_crs=d["crs"],
                              dst_transform=dst_tr, dst_crs=f"EPSG:{epsg}", resampling=Resampling.average,
                              src_nodata=np.nan, dst_nodata=np.nan, init_dest_nodata=False)
                with rasterio.open(CACHE / f"{pid}_{key}_{year}.tif", "w", driver="GTiff", width=W, height=H, count=1,
                                   dtype="float32", crs=f"EPSG:{epsg}", transform=dst_tr, compress="deflate",
                                   predictor=3, nodata=np.nan) as o:
                    o.write(dst, 1)
        print(f"  MajorTOM {year}: {len(data)} komórek, {time.time() - t0:.0f} s")
    json.dump({k: {"epsg": v[0], "bounds": v[1]} for k, v in windows().items()}, open(CACHE / "okna.json", "w"), indent=1)


def build_overview(year=2021):
    """Podgląd 50-75°N z wbudowanego overview pliku COG (co 8. piksel = ok. 0.033°), potem maksimum z bloków 2x2."""
    with rasterio.open(LIGHTS.format(y=year), overview_level=2) as s:
        win = rasterio.windows.from_bounds(-180, 50, 180, 75, s.transform).round_offsets().round_lengths()
        a = s.read(1, window=win)
    H, W = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:H, :W].reshape(H // 2, 2, W // 2, 2).max(axis=(1, 3))
    a[a < 0] = 0
    with rasterio.open(CACHE / f"overview_50N_75N_{year}.tif", "w", driver="GTiff", width=a.shape[1], height=a.shape[0], count=1,
                       dtype="int16", crs="EPSG:4326", transform=from_origin(-180, 75, 360 / a.shape[1], 25 / a.shape[0]),
                       compress="deflate") as d:
        d.write(a, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Cache do notebooka Światła Mikołaja (dane z EODATA przez S3 CDSE)")
    ap.add_argument("--creds", default=str(HERE / "cdse_creds.cfg"), help="plik z kluczami S3 CDSE (format AWS)")
    ap.add_argument("--profile", default="default")
    ap.add_argument("--out", default=str(CACHE), help="katalog wynikowy (domyślnie cache_lights/)")
    args = ap.parse_args()
    if not use_cdse_credentials(args.creds, args.profile):
        raise SystemExit(f"Brak kluczy CDSE w {args.creds} (profil [{args.profile}]). Opis formatu: cdse.py")
    CACHE = Path(args.out)
    if not (AOI / "miejsca.geojson").exists():
        build_aoi()
    build_pop()
    build_lights_majortom()
    build_overview()
