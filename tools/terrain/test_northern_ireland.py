import unittest

from northern_ireland import BELFAST_ATTRIBUTION, OGL_URL, sources_from_datasets


class NorthernIrelandCatalogueTest(unittest.TestCase):
    def dataset(self, name="osni-lidar"):
        return {
            "name": name, "notes": "Digital terrain model (DTM) and DSM",
            "license_url": OGL_URL, "organization": {"title": "OSNI"},
            "resources": [
                {"name": "Survey", "url": "https://admin.opendatani.gov.uk/survey.zip"},
                {"name": "LAS Part 1", "url": "https://admin.opendatani.gov.uk/las_part1.zip"},
                {"name": "Grid Index", "url": "https://admin.opendatani.gov.uk/index.zip"},
            ],
        }

    def test_selects_terrain_archives_not_point_clouds_or_coverage_maps(self):
        sources = sources_from_datasets([self.dataset()])
        self.assertEqual(1, len(sources))
        self.assertEqual("Northern Ireland", sources[0]["area"])
        self.assertIn("Open Government Licence", sources[0]["licence"])

    def test_preserves_required_belfast_copyright_attribution(self):
        source = sources_from_datasets([self.dataset("lidar-belfast-city-2006")])[0]
        self.assertIn(BELFAST_ATTRIBUTION, source["licence"])
        self.assertEqual(0.5, source["resolution_m"])

    def test_rejects_unverified_licences_and_download_hosts(self):
        dataset = self.dataset()
        dataset["license_url"] = "https://example.invalid/licence"
        with self.assertRaises(ValueError):
            sources_from_datasets([dataset])
        dataset = self.dataset()
        dataset["resources"][0]["url"] = "https://example.invalid/survey.zip"
        with self.assertRaises(ValueError):
            sources_from_datasets([dataset])

    def test_does_not_treat_point_cloud_only_datasets_as_bare_earth(self):
        dataset = self.dataset()
        dataset["notes"] = "Raw LAS point cloud"
        self.assertEqual([], sources_from_datasets([dataset]))
