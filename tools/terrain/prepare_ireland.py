import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
import urllib.parse
import urllib.request
import zipfile
import zlib

import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.vrt import WarpedVRT
from northern_ireland import sources_for_northern_ireland


VOID = -32768
HEADER = struct.Struct("<4sii4d")
DEFAULT_COUNTIES = ("all",)
DUBLIN_AREAS = ("Dublin", "Dublin City", "Fingal", "South Dublin", "DunLaoghaireRathdown")
SERVICES = (
    ("GSI/DCHG/Discovery Programme", "IE_GSI_LiDAR_Coverage_GSI_DCHG_DP_IE26_ITM", 0, "COUNTY"),
    ("GSI/Office of Public Works", "IE_GSI_LiDAR_Coverage_OPW_IE26_ITM", 3, "LOCATION"),
    ("GSI/Transport Infrastructure Ireland", "IE_GSI_LiDAR_Coverage_TII_IE26_ITM", 0, "LOCATION"),
)
RELEASE_URL = "https://github.com/DavidGarciaLLion/ALTGRAPH-Irish-Terrain/releases/download/terrain-ireland-5m-v2"


def request_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "ALTGRAPH-Irish-Terrain-Builder"})
    with urllib.request.urlopen(request, timeout=90) as response:
        result = json.load(response)
    if "error" in result:
        raise RuntimeError(f"GIS query failed: {result['error']}")
    return result


def sources_for(counties):
    all_island = counties == ("all",)
    areas = sorted(set(counties) | (set(DUBLIN_AREAS) if "Dublin" in counties else set()))
    if any(not area.replace(" ", "").isalpha() for area in areas):
        raise ValueError("County names must contain only letters and spaces")
    values = ",".join("'" + area + "'" for area in areas)
    sources = {}
    for provider, service, layer, area_field in SERVICES:
        offset = 0
        while True:
            parameters = urllib.parse.urlencode({
                "where": "1=1" if all_island else f"{area_field} IN ({values})",
                "outFields": f"DATA_URL,DATA_NAME,LICENCE,RESOLUTION,DATECAPTUR,{area_field}",
                "returnGeometry": "false",
                "resultOffset": offset,
                "resultRecordCount": 1000,
                "orderByFields": "OBJECTID",
                "f": "json",
            })
            url = f"https://gsi.geodata.gov.ie/server/rest/services/Lidar/{service}/MapServer/{layer}/query?{parameters}"
            result = request_json(url)
            features = result.get("features", [])
            if result.get("exceededTransferLimit") and not features:
                raise RuntimeError(f"GIS pagination made no progress: {service}")
            for feature in features:
                fields = feature["attributes"]
                url = fields["DATA_URL"]
                parsed = urllib.parse.urlparse(url)
                if parsed.scheme != "https" or parsed.hostname != "gsi.geodata.gov.ie" or not parsed.path.lower().endswith(".zip"):
                    raise ValueError(f"Unexpected terrain download URL: {url}")
                resolution = float(fields["RESOLUTION"])
                if not 0 < resolution <= 5:
                    raise ValueError(f"Unsupported source resolution: {resolution}")
                licence = fields["LICENCE"]
                if "CC BY 4.0" not in licence and "Creative Commons Attribution 4.0" not in licence:
                    raise ValueError(f"Unverified terrain licence: {fields['DATA_NAME']}")
                sources[url] = {
                    "url": url, "name": fields["DATA_NAME"], "provider": provider,
                    "area": fields[area_field], "resolution_m": resolution,
                    "capture_date": fields.get("DATECAPTUR"), "licence": licence,
                    "vertical_datum": "Malin Head (source surveys)",
                }
            if not result.get("exceededTransferLimit"):
                break
            offset += len(features)
    if all_island:
        for source in sources_for_northern_ireland():
            sources[source["url"]] = source
    if not sources:
        raise RuntimeError("No licensed terrain surveys found for the selected counties")
    return sorted(sources.values(), key=lambda item: (item["resolution_m"], item["url"]))


def download(url, destination):
    request = urllib.request.Request(url, headers={"User-Agent": "ALTGRAPH-Irish-Terrain-Builder"})
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as output:
        expected = response.headers.get("Content-Length")
        count = 0
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            count += len(chunk)
        if expected is not None and count != int(expected):
            raise IOError(f"Incomplete terrain download: {url}")


class NoDtmRasterError(ValueError):
    pass


class MissingProjectionError(ValueError):
    pass


def extract_dtm(archive, directory, tii_dtm_name=None):
    with zipfile.ZipFile(archive) as zipped:
        dtm_files = []
        for member in zipped.infolist():
            name = member.filename.replace("\\", "/")
            lower = name.lower()
            is_tii_dtm = tii_dtm_name is not None and Path(name).name.lower() == tii_dtm_name.lower() + ".tif"
            if member.is_dir() or ("dtm" not in lower and not is_tii_dtm) or "dsm" in lower:
                continue
            target = directory / name
            if not target.resolve().is_relative_to(directory.resolve()):
                raise ValueError("Terrain archive contains an unsafe path")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(member) as source, target.open("wb") as output:
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)
            if lower.endswith((".tif", ".tiff", ".asc", ".img")):
                dtm_files.append(target)
            elif lower.endswith("/hdr.adf"):
                dtm_files.append(target.parent)
    if not dtm_files:
        raise NoDtmRasterError(f"No labelled numeric DTM raster found in {archive.name}")
    return dtm_files


def tile_layout(south, west):
    north = south + 0.1
    rows = round(0.1 * 111320 / 5) + 1
    cols = round(0.1 * 111320 * math.cos(math.radians(south + 0.05)) / 5) + 1
    latitude_step = 0.1 / (rows - 1)
    longitude_step = 0.1 / (cols - 1)
    transform = Affine(longitude_step, 0, west - longitude_step / 2,
                       0, -latitude_step, north + latitude_step / 2)
    return rows, cols, north, latitude_step, longitude_step, transform


def tile_name(south, west):
    def coordinate(value):
        return ("m" if value < 0 else "p") + f"{round(abs(value) * 10):03d}"
    return f"dem5_{coordinate(south)}_{coordinate(west)}@ireland.bin"


def encode_tile(values, north, west, latitude_step, longitude_step):
    finite = np.isfinite(values)
    if np.any((values[finite] < -150) | (values[finite] > 2000)):
        raise ValueError("DTM heights are outside the expected Irish elevation range")
    samples = np.full(values.shape, VOID, dtype="<i2")
    samples[finite] = np.rint(values[finite] * 10).astype("<i2")
    header = HEADER.pack(b"DEM5", values.shape[0], values.shape[1],
                         north, west, latitude_step, longitude_step)
    return header + zlib.compress(samples.tobytes(), level=9)


def decode_tile(payload):
    magic, rows, cols, north, west, latitude_step, longitude_step = HEADER.unpack_from(payload)
    if magic != b"DEM5" or rows < 2 or cols < 2:
        raise ValueError("Invalid prepared terrain tile")
    samples = np.frombuffer(zlib.decompress(payload[HEADER.size:]), dtype="<i2").reshape(rows, cols)
    values = samples.astype("float32") / 10
    values[samples == VOID] = np.nan
    return values, north, west, latitude_step, longitude_step


def merge_raster(dataset, output, metadata, source):
    crs = dataset.crs
    if crs is None and Path(dataset.name).suffix.lower() == ".asc":
        projections = list(Path(dataset.name).parent.glob("*.prj"))
        if len(projections) == 1:
            crs = rasterio.crs.CRS.from_wkt(projections[0].read_text())
        elif source.get("crs"):
            crs = rasterio.crs.CRS.from_user_input(source["crs"])
        if crs is not None:
            with WarpedVRT(dataset, src_crs=crs, crs=crs) as projected:
                return merge_raster(projected, output, metadata, source)
    if crs is None:
        raise MissingProjectionError(f"No authoritative coordinate system for {dataset.name}")
    if dataset.count != 1:
        raise ValueError("DTM must have one elevation band")
    if dataset.dtypes[0] not in ("float32", "float64", "int16", "int32"):
        raise ValueError("DTM must contain numeric heights, not hillshade or colour pixels")
    left, bottom, right, top = transform_bounds(crs, "EPSG:4326", *dataset.bounds, densify_pts=21)
    if not (50 < bottom < top < 57 and -12 < left < right < -4):
        raise ValueError(f"DTM is outside Ireland: {dataset.name}")
    for latitude in range(math.floor(bottom * 10), math.ceil(top * 10)):
        south = latitude / 10
        for longitude in range(math.floor(left * 10), math.ceil(right * 10)):
            west = longitude / 10
            rows, cols, north, latitude_step, longitude_step, transform = tile_layout(south, west)
            values = np.full((rows, cols), np.nan, dtype="float32")
            reproject(
                source=rasterio.band(dataset, 1), destination=values,
                src_transform=dataset.transform, src_crs=crs, src_nodata=dataset.nodata,
                dst_transform=transform, dst_crs="EPSG:4326", dst_nodata=np.nan,
                resampling=Resampling.average, warp_mem_limit=32, num_threads=1,
            )
            valid = np.isfinite(values)
            if not np.any(valid):
                continue
            name = tile_name(south, west)
            target = output / name
            if target.exists():
                previous, old_north, old_west, old_lat_step, old_lng_step = decode_tile(target.read_bytes())
                if previous.shape != values.shape or (old_north, old_west, old_lat_step, old_lng_step) != (
                        north, west, latitude_step, longitude_step):
                    raise ValueError("Prepared terrain grids do not align")
                values = np.where(np.isfinite(previous), previous, values)
            payload = encode_tile(values, north, west, latitude_step, longitude_step)
            target.write_bytes(payload)
            item = metadata.setdefault(name, {
                "name": name, "south": south, "north": north, "west": west, "east": west + 0.1,
                "areas": [], "providers": [], "sources": [],
            })
            for key, value in (("areas", source["area"]), ("providers", source["provider"]), ("sources", source["url"])):
                if value not in item[key]:
                    item[key].append(value)
            item.update({
                "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
                "valid_fraction": float(np.isfinite(values).mean()),
                "minimum_m": float(np.nanmin(values)), "maximum_m": float(np.nanmax(values)),
            })


def prepare(output, counties):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Terrain output directory must be empty")
    sources = sources_for(counties)
    print(f"Preparing {len(sources)} licensed source archives for {', '.join(counties)}", flush=True)
    metadata = {}
    unavailable = []
    prepared_sources = []
    with rasterio.Env(GDAL_CACHEMAX=64 * 1024 * 1024):
        for number, source in enumerate(sources, 1):
            print(f"[{number}/{len(sources)}] {source['provider']}: {source['name']} ({source['area']})", flush=True)
            with tempfile.TemporaryDirectory(prefix="altgraph-irish-dtm-") as scratch:
                directory = Path(scratch)
                archive = directory / "source.zip"
                download(source["url"], archive)
                tii_name = source["name"] if source["provider"] == "GSI/Transport Infrastructure Ireland" else None
                try:
                    dtms = extract_dtm(archive, directory / "dtm", tii_name)
                except NoDtmRasterError as error:
                    print(f"EXCLUDED {source['url']}: {error}", flush=True)
                    unavailable.append({"source": source, "reason": str(error)})
                    continue
                missing_projections = []
                usable_rasters = 0
                for dtm in dtms:
                    with rasterio.open(dtm) as dataset:
                        try:
                            merge_raster(dataset, output, metadata, source)
                        except MissingProjectionError as error:
                            print(f"EXCLUDED raster in {source['url']}: {error}", flush=True)
                            missing_projections.append(str(error))
                        else:
                            usable_rasters += 1
                if missing_projections:
                    unavailable.append({"source": source, "reason": "Missing authoritative raster projection",
                                        "raster_count": len(missing_projections), "examples": missing_projections[:3]})
                if usable_rasters:
                    prepared_sources.append(source)
    if not metadata:
        raise RuntimeError("No valid elevation cells were produced")
    index = {
        "version": 1, "resolution_m": 5, "vertical_datum": "Original source survey datums; not harmonised",
        "coverage_note": "Survey coverage is partial. No 30 m terrain is relabelled as 5 m.",
        "counties": list(counties), "base_url": RELEASE_URL, "sources": prepared_sources,
        "unavailable_sources": unavailable,
        "tiles": sorted(metadata.values(), key=lambda item: item["name"]),
    }
    index_text = json.dumps(index, separators=(",", ":"))
    if len(index_text) > 4_000_000:
        raise ValueError("Prepared index exceeds the application's download limit")
    (output / "index.json").write_text(index_text, encoding="utf-8")
    attribution = sorted(set(source["licence"] for source in prepared_sources))
    (output / "ATTRIBUTION.txt").write_text(
        "Irish 5 m terrain derived from licensed bare-earth DTM surveys.\n"
        "Resampled to approximately 5 m horizontal grid spacing; this is not an altitude accuracy claim.\n"
        "Coverage gaps remain empty. Source dates and download URLs are in index.json.\n\n" +
        "\n\n".join(attribution) + "\n", encoding="utf-8")
    total = sum(item["bytes"] for item in metadata.values())
    print(f"Prepared {len(metadata)} tiles, {total / 1048576:.1f} MB; no source rasters included", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--counties", default=",".join(DEFAULT_COUNTIES))
    arguments = parser.parse_args()
    counties = tuple(dict.fromkeys(value.strip() for value in arguments.counties.split(",") if value.strip()))
    if not counties:
        parser.error("At least one county is required")
    prepare(arguments.output, counties)
