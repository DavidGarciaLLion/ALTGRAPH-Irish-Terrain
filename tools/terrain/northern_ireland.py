import json
import re
import urllib.parse
import urllib.request


OGL_URL = "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"
BELFAST_ATTRIBUTION = (
    "Belfast City LIDAR is provided by the Department for Infrastructure (Rivers) with the "
    "permission of the copyright owner, Cyient Europe Limited, and licensed under the "
    "Open Government Licence v3.0"
)
DOWNLOAD_HOSTS = {"admin.opendatani.gov.uk", "opendatani.blob.core.windows.net"}


def sources_from_datasets(datasets):
    sources = {}
    for dataset in datasets:
        notes = dataset.get("notes", "")
        if not re.search(r"\bDTM\b|digital terrain model", notes, re.IGNORECASE):
            continue
        if dataset.get("license_url") != OGL_URL:
            raise ValueError(f"Unverified Northern Ireland licence: {dataset['name']}")
        provider = dataset["organization"]["title"]
        licence = f"Contains Northern Ireland public sector information ({provider}), licensed under the Open Government Licence v3.0: {OGL_URL}"
        if dataset["name"] == "lidar-belfast-city-2006":
            licence += "\n" + BELFAST_ATTRIBUTION
        elif "attribution statement" in notes.lower():
            raise ValueError(f"Additional attribution needs verification: {dataset['name']}")
        for resource in dataset["resources"]:
            url = resource["url"]
            parsed = urllib.parse.urlparse(url)
            if not parsed.path.lower().endswith(".zip"):
                continue
            description = (resource.get("name", "") + " " + urllib.parse.unquote(parsed.path)).lower()
            if re.search(r"\blas\b|las_part|point.?cloud|coverage|extents?|grid.?index", description):
                continue
            if "dsm" in description and "dtm" not in description:
                continue
            if parsed.scheme != "https" or parsed.hostname not in DOWNLOAD_HOSTS:
                raise ValueError(f"Unexpected Northern Ireland download URL: {url}")
            sources[url] = {
                "url": urllib.parse.quote(url, safe=":/%?=&"),
                "name": resource.get("name") or urllib.parse.unquote(parsed.path.rsplit("/", 1)[-1]),
                "provider": provider, "area": "Northern Ireland",
                "resolution_m": 0.5 if dataset["name"] == "lidar-belfast-city-2006" else 1,
                "capture_date": dataset["name"], "licence": licence,
                "catalogue_url": "https://www.opendatani.gov.uk/dataset/" + dataset["name"],
                "vertical_datum": "Original source survey datum; not harmonised",
            }
            if dataset["name"] == "lidar-belfast-city-2006":
                sources[url]["crs"] = "EPSG:29902"
                sources[url]["projection_reference"] = "https://opendatani.blob.core.windows.net/dfiriverslidar/RiverBasin_LIDAR_Grid_Index.zip"
                sources[url]["vertical_datum"] = "Mean Sea Level Belfast"
    return list(sources.values())


def sources_for_northern_ireland():
    datasets = []
    offset = 0
    while True:
        query = urllib.parse.urlencode({"q": "lidar", "rows": 100, "start": offset})
        request = urllib.request.Request(
            "https://admin.opendatani.gov.uk/api/3/action/package_search?" + query,
            headers={"User-Agent": "ALTGRAPH-Irish-Terrain-Builder"},
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            data = json.load(response)
        if not data.get("success"):
            raise RuntimeError("Northern Ireland public catalogue query failed")
        result = data["result"]
        page = result["results"]
        datasets.extend(page)
        offset += len(page)
        if offset >= result["count"]:
            break
        if not page:
            raise RuntimeError("Northern Ireland catalogue pagination made no progress")
    sources = sources_from_datasets(datasets)
    if not sources:
        raise RuntimeError("No licensed Northern Ireland bare-earth archives found")
    return sources
