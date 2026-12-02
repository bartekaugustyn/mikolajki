"""
cdse.py - dostęp do repozytorium EODATA przez S3 Copernicus Data Space Ecosystem (CDSE) z kluczami użytkownika.

Klucze leżą w pliku w formacie AWS (ten sam plik czyta s5cmd):

    [default]
    aws_access_key_id = ...
    aws_secret_access_key = ...

    use_cdse_credentials(path)  -> ustawia zmienne środowiskowe dla GDAL/rasterio (ścieżki /vsis3/eodata/...)
    s3fs()                      -> pyarrow.fs.S3FileSystem (ścieżki 'eodata/...') do czytania GeoParquet
    s3_glob(fs, katalog, wzór)  -> lista plików w katalogu pasujących do wzorca (np. '*_MT21_1000_7U_1R-*.parquet')
"""
import configparser
import fnmatch
import os

ENDPOINT = "https://eodata.dataspace.copernicus.eu"


def use_cdse_credentials(path, profile="default"):
    """Przepisuje klucze z pliku do zmiennych środowiskowych tego procesu. Zwraca False, gdy pliku / profilu brak."""
    cfg = configparser.ConfigParser()
    if not cfg.read(path) or profile not in cfg:
        return False
    os.environ["AWS_ACCESS_KEY_ID"] = cfg[profile]["aws_access_key_id"].strip()
    os.environ["AWS_SECRET_ACCESS_KEY"] = cfg[profile]["aws_secret_access_key"].strip()
    os.environ.update({
        "AWS_S3_ENDPOINT": ENDPOINT.replace("https://", ""),   # serwer S3 CDSE, nie Amazon
        "AWS_VIRTUAL_HOSTING": "FALSE",                        # adresy w stylu serwer/bucket/klucz
        "AWS_HTTPS": "YES",
        "AWS_REGION": "default",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",           # nie listuj katalogu przy każdym otwarciu pliku
        # CDSE ogranicza liczbę zapytań (HTTP 429 "Too Many Requests"): GDAL sam ponawia z rosnącym odstępem
        "GDAL_HTTP_MAX_RETRY": "10",
        "GDAL_HTTP_RETRY_DELAY": "3",
    })
    return True


def s3fs():
    """System plików S3 dla pyarrow; wymaga wcześniejszego use_cdse_credentials(). Ponawia zapytania po błędach (np. 429)."""
    import pyarrow.fs as pafs
    return pafs.S3FileSystem(access_key=os.environ["AWS_ACCESS_KEY_ID"], secret_key=os.environ["AWS_SECRET_ACCESS_KEY"],
                             endpoint_override=ENDPOINT, region="default",
                             retry_strategy=pafs.AwsStandardS3RetryStrategy(max_attempts=10))


def s3_glob(fs, directory, pattern):
    """Pliki w `directory` (np. 'eodata/geoAI-training/.../2021') pasujące do wzorca nazwy, posortowane."""
    import pyarrow.fs as pafs
    infos = fs.get_file_info(pafs.FileSelector(directory, allow_not_found=True))
    return sorted(i.path for i in infos if i.type == pafs.FileType.File and fnmatch.fnmatch(i.base_name, pattern))
