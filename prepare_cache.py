"""
prepare_cache.py - jednorazowe przygotowanie danych do notebooka "Białe święta".

Co robi:
  1. Granice: Polska, województwa, Kraków (GADM 4.1) -> aoi/*.geojson
     plus centrum Krakowa (bufor 3 km wokół Rynku) i pierścień zewnętrzny.
  2. MODIS MOD10A1 (Terra) + MYD10A1 (Aqua), kolekcja 6.1, dni 17-26 grudnia, lata 2000-2025:
       a) cała Polska: kafle h18v03, h19v03, h18v04, h19v04 -> siatka EPSG:2180, 1 km
          (dzienny kompozyt: najpierw Terra, a jeśli Terra nie widzi ziemi, to Aqua)
          -> cache/modis_snow_polska_1km.nc
       b) Kraków: natywne piksele MODIS (~463 m, projekcja sinusoidalna), osobno Terra i Aqua
          -> cache/modis_snow_krakow_native.nc
  3. Wysokość terenu (CGIAR SRTM 90 m z /eodata/auxdata) uśredniona do tej samej siatki 1 km.
  4. Stacje synoptyczne IMGW: wysokość pokrywy śnieżnej 17-26.12 -> cache/imgw_pokrywa_sniezna.csv

Uruchomienie (na VM CREODIAS z zamontowanym /eodata):
    python prepare_cache.py                    # czyta HDF bezpośrednio z /eodata
    python prepare_cache.py --raw /mnt/kopia   # albo z lokalnej kopii (ten sam układ katalogów RRRR/...)

Czas: ok. 10-20 min (2 000 plików HDF). Wynik: kilkadziesiąt MB w cache/.
"""
import argparse
import datetime as dt
import glob
import io
import os
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
import xarray as xr
from pyhdf.SD import SD, SDC
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

HERE = Path(__file__).resolve().parent
AOI = HERE / "aoi"
CACHE = HERE / "cache"
YEARS = range(2000, 2026)
DAYS = range(17, 27)                      # 7 dni przed wigilią + 24, 25, 26 grudnia
TILES_PL = ["h18v03", "h19v03", "h18v04", "h19v04"]
TILES_KRK = ["h19v03", "h19v04"]          # Kraków leży na granicy kafli (50°N): sklejamy je pionowo

# Siatka sinusoidalna MODIS (z StructMetadata.0 w plikach HDF)
SINU_CRS = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs"
TILE_SIZE = 1111950.519667
PIX = TILE_SIZE / 2400
X_MIN, Y_MAX = -20015109.354, 10007554.677

RYNEK = (19.9373, 50.0617)                # Rynek Główny, Kraków (lon, lat)
KRK_CENTER_M = 3000
KRK_BUFFER_M = 2000                       # bufor wokół granicy miasta w wycinku natywnym (+ zapas)

IMGW_STATIONS = {                         # kod IMGW -> nazwa, lat, lon (współrzędne: NOAA ISD, po indeksie WMO 12xxx)
    566: ("Kraków-Balice", 50.078, 19.785),
    375: ("Warszawa-Okęcie", 52.166, 20.967),
    625: ("Zakopane", 49.300, 19.967),
    195: ("Suwałki", 54.133, 22.950),
    205: ("Szczecin", 53.400, 14.617),
    155: ("Gdańsk-Świbno", 54.333, 18.933),
    330: ("Poznań-Ławica", 52.421, 16.826),
}
IMGW_URL = "https://danepubliczne.imgw.pl/data/dane_pomiarowo_obserwacyjne/dane_meteorologiczne/dobowe/synop"


# ----------------------------------------------------------------------------- 1. granice
def build_aoi():
    AOI.mkdir(exist_ok=True)
    out = {}
    for level, name in [(0, "polska"), (1, "wojewodztwa"), (2, "powiaty")]:
        url = f"https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_POL_{level}.json.zip"
        z = zipfile.ZipFile(io.BytesIO(requests.get(url, timeout=120).content))
        g = gpd.read_file(io.BytesIO(z.read(z.namelist()[0])))
        out[name] = g
    pl = out["polska"][["COUNTRY", "geometry"]]
    woj = out["wojewodztwa"][["NAME_1", "geometry"]].rename(columns={"NAME_1": "wojewodztwo"})
    krk = out["powiaty"].query("NAME_2 == 'Kraków(City)'")[["geometry"]].assign(nazwa="Kraków")   # uwaga: samo 'Kraków' w GADM to powiat krakowski
    # uproszczenie geometrii do ~100 m, żeby pliki były małe
    for g in (pl, woj):
        g["geometry"] = g.to_crs(2180).simplify(100).to_crs(4326)
    pl.to_file(AOI / "polska.geojson")
    woj.to_file(AOI / "wojewodztwa.geojson")
    krk.to_file(AOI / "krakow.geojson")

    krk92 = krk.to_crs(2180)
    centrum = gpd.GeoSeries(gpd.points_from_xy([RYNEK[0]], [RYNEK[1]]), crs=4326).to_crs(2180).buffer(KRK_CENTER_M)
    gpd.GeoDataFrame({"nazwa": ["centrum (3 km od Rynku)"]}, geometry=centrum).to_crs(4326).to_file(AOI / "krakow_centrum.geojson")
    ring = krk92.geometry.union_all().difference(centrum.iloc[0])
    gpd.GeoDataFrame({"nazwa": ["pierścień (Kraków bez centrum)"]}, geometry=[ring], crs=2180).to_crs(4326).to_file(AOI / "krakow_pierscien.geojson")
    st = pd.DataFrame([(k, *v) for k, v in IMGW_STATIONS.items()], columns=["kod", "stacja", "lat", "lon"])
    gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st.lon, st.lat), crs=4326).to_file(AOI / "stacje_imgw.geojson")
    print("AOI zapisane w", AOI)


# ----------------------------------------------------------------------------- 2. MODIS
def find_hdf(raw, prod, tile, date):
    sat = "Terra" if prod == "MOD10A1" else "Aqua"
    if raw:
        pat = f"{raw}/{date.year}/{prod}.A{date.year}{date.timetuple().tm_yday:03d}.{tile}.*/*.hdf"
    else:
        pat = f"/eodata/{sat}/MODIS/{prod}.061/{date:%Y/%m/%d}/*{tile}*/*.hdf"
    hits = sorted(glob.glob(pat))
    return hits[-1] if hits else None


def read_ndsi(path):
    """NDSI_Snow_Cover (uint8): 0-100 = NDSI*100 dla śniegu/ziemi, 200+ = kody (chmura 250, noc 211, ...)."""
    if path is None:
        return None
    for attempt in range(3):                       # montaż /eodata potrafi chwilowo zwrócić błąd I/O
        try:
            return SD(path, SDC.READ).select("NDSI_Snow_Cover").get()
        except Exception:
            if attempt == 2:
                print("  ! nie udało się odczytać", path)
                return None


def combine_terra_aqua(t, a):
    """Terra (10:30) ma pierwszeństwo, Aqua (13:30) wypełnia piksele, w których Terra nie widziała ziemi."""
    if t is None and a is None:
        return np.full((2400, 2400), 255, np.uint8)
    if t is None:
        return a
    if a is None:
        return t
    out = t.copy()
    use_aqua = (t > 100) & (a <= 100)
    out[use_aqua] = a[use_aqua]
    return out


def tile_transform(tile):
    h, v = int(tile[1:3]), int(tile[4:6])
    return from_origin(X_MIN + h * TILE_SIZE, Y_MAX - v * TILE_SIZE, PIX, PIX)


def build_poland_cube(raw):
    pl = gpd.read_file(AOI / "polska.geojson").to_crs(2180)
    minx, miny, maxx, maxy = (np.array(pl.total_bounds) / 1000).round() * 1000 + np.array([-5000, -5000, 5000, 5000])
    res = 1000
    W, H = int((maxx - minx) / res), int((maxy - miny) / res)
    dst_tr = from_origin(minx, maxy, res, res)
    cube = np.full((len(YEARS), len(DAYS), H, W), 255, np.uint8)
    for iy, y in enumerate(YEARS):
        for idd, d in enumerate(DAYS):
            date = dt.date(y, 12, d)
            dst = cube[iy, idd]
            for tile in TILES_PL:
                comb = combine_terra_aqua(read_ndsi(find_hdf(raw, "MOD10A1", tile, date)),
                                          read_ndsi(find_hdf(raw, "MYD10A1", tile, date)))
                reproject(comb, dst, src_transform=tile_transform(tile), src_crs=SINU_CRS,
                          dst_transform=dst_tr, dst_crs="EPSG:2180", resampling=Resampling.nearest,
                          src_nodata=255, dst_nodata=255, init_dest_nodata=False)
        print(f"  Polska: rok {y} gotowy")

    # maska Polski, numer województwa, wysokość terenu na tej samej siatce
    woj = gpd.read_file(AOI / "wojewodztwa.geojson").to_crs(2180).sort_values("wojewodztwo").reset_index(drop=True)
    woj_id = rasterize(((g, i + 1) for i, g in enumerate(woj.geometry)), out_shape=(H, W), transform=dst_tr, fill=0, dtype="uint8")
    in_pl = rasterize(((g, 1) for g in pl.geometry), out_shape=(H, W), transform=dst_tr, fill=0, dtype="uint8")
    dem = np.full((H, W), np.nan, np.float32)
    for f in ["39_02", "40_02", "41_02", "39_03", "40_03", "41_03"]:
        with rasterio.open(f"/eodata/auxdata/CSI-SRTM-DEM/srtm_5x5/TIFF_extracted/srtm_{f}.tif") as s:
            reproject(rasterio.band(s, 1), dem, dst_transform=dst_tr, dst_crs="EPSG:2180",
                      resampling=Resampling.average, src_nodata=s.nodata, dst_nodata=np.nan, init_dest_nodata=False)

    xs = minx + res * (np.arange(W) + 0.5)
    ys = maxy - res * (np.arange(H) + 0.5)
    ds = xr.Dataset(
        {"ndsi_snow_cover": (("year", "day", "y", "x"), cube),
         "w_polsce": (("y", "x"), in_pl),
         "wojewodztwo_id": (("y", "x"), woj_id),
         "wysokosc_m": (("y", "x"), dem)},
        coords={"year": list(YEARS), "day": list(DAYS), "y": ys, "x": xs},
        attrs={"crs": "EPSG:2180", "resolution_m": res,
               "source": "MODIS MOD10A1/MYD10A1 C6.1 NDSI_Snow_Cover, daily Terra-first composite, nearest resampling",
               "codes": "0-100 NDSI*100, 200 missing, 201 no decision, 211 night, 237 inland water, 239 ocean, 250 cloud, 254 saturated, 255 fill",
               "wojewodztwa": ";".join(f"{i + 1}={n}" for i, n in enumerate(woj.wojewodztwo)),
               "dem": "CGIAR SRTM 90 m v4 (/eodata/auxdata/CSI-SRTM-DEM), average to 1 km"})
    enc = {v: {"zlib": True, "complevel": 5} for v in ds.data_vars}
    ds.to_netcdf(CACHE / "modis_snow_polska_1km.nc", engine="h5netcdf", encoding=enc)
    print("  zapisano", CACHE / "modis_snow_polska_1km.nc")


def build_krakow_cube(raw):
    krk = gpd.read_file(AOI / "krakow.geojson").to_crs(SINU_CRS)
    minx, miny, maxx, maxy = krk.buffer(KRK_BUFFER_M + 8000).total_bounds   # zapas na stację Balice i otoczenie
    tr = tile_transform(TILES_KRK[0])                                      # początek układu: górny kafel
    c0, c1 = int((minx - tr.c) / PIX), int(np.ceil((maxx - tr.c) / PIX))
    r0, r1 = int((tr.f - maxy) / PIX), int(np.ceil((tr.f - miny) / PIX))
    cube = np.full((len(YEARS), len(DAYS), 2, r1 - r0, c1 - c0), 255, np.uint8)
    for iy, y in enumerate(YEARS):
        for idd, d in enumerate(DAYS):
            for isat, prod in enumerate(["MOD10A1", "MYD10A1"]):
                parts = [read_ndsi(find_hdf(raw, prod, t, dt.date(y, 12, d))) for t in TILES_KRK]
                parts = [p if p is not None else np.full((2400, 2400), 255, np.uint8) for p in parts]
                cube[iy, idd, isat] = np.vstack(parts)[r0:r1, c0:c1]
    xs = tr.c + PIX * (np.arange(c0, c1) + 0.5)
    ys = tr.f - PIX * (np.arange(r0, r1) + 0.5)
    ds = xr.Dataset({"ndsi_snow_cover": (("year", "day", "satelita", "y", "x"), cube)},
                    coords={"year": list(YEARS), "day": list(DAYS), "satelita": ["Terra", "Aqua"], "y": ys, "x": xs},
                    attrs={"crs": SINU_CRS, "resolution_m": PIX, "tiles": ",".join(TILES_KRK),
                           "codes": "0-100 NDSI*100, 200 missing, 201 no decision, 211 night, 237 inland water, 239 ocean, 250 cloud, 254 saturated, 255 fill"})
    ds.to_netcdf(CACHE / "modis_snow_krakow_native.nc", engine="h5netcdf",
                 encoding={"ndsi_snow_cover": {"zlib": True, "complevel": 5}})
    print("  zapisano", CACHE / "modis_snow_krakow_native.nc", cube.shape)


# ----------------------------------------------------------------------------- 4. IMGW
def build_imgw():
    rows = []
    for kod, (nazwa, lat, lon) in IMGW_STATIONS.items():
        for y in YEARS:
            fname = f"1996_2000/1996_2000_{kod}_s.zip" if y <= 2000 else f"{y}/{y}_{kod}_s.zip"
            r = requests.get(f"{IMGW_URL}/{fname}", timeout=60)
            if r.status_code != 200:
                print("  brak", fname)
                continue
            z = zipfile.ZipFile(io.BytesIO(r.content))
            csv = [n for n in z.namelist() if n.startswith("s_d_") and not n.startswith("s_d_t")][0]
            df = pd.read_csv(z.open(csv), header=None, encoding="cp1250")
            df = df[(df[2] == y) & (df[3] == 12) & (df[4].isin(DAYS))]
            for _, r_ in df.iterrows():
                status = r_[17]
                cm = np.nan if status == 8 else (0.0 if status == 9 else float(r_[16]))
                rows.append(dict(kod=kod, stacja=nazwa, lat=lat, lon=lon, rok=y, dzien=int(r_[4]), pokrywa_cm=cm))
    out = pd.DataFrame(rows).sort_values(["kod", "rok", "dzien"])
    out.to_csv(CACHE / "imgw_pokrywa_sniezna.csv", index=False)
    print("  zapisano", CACHE / "imgw_pokrywa_sniezna.csv", len(out), "wierszy")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help="lokalna kopia HDF (układ RRRR/<produkt>/*.hdf); domyślnie /eodata")
    ap.add_argument("--only", default="aoi,polska,krakow,imgw")
    args = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    steps = args.only.split(",")
    if "aoi" in steps:
        build_aoi()
    if "polska" in steps:
        build_poland_cube(args.raw)
    if "krakow" in steps:
        build_krakow_cube(args.raw)
    if "imgw" in steps:
        build_imgw()
