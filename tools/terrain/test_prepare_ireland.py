from pathlib import Path
import tempfile
import unittest
import zipfile

from affine import Affine
import numpy as np
from rasterio.io import MemoryFile

from prepare_ireland import decode_tile, encode_tile, extract_dtm, merge_raster, tile_layout, tile_name


class TerrainPreparationTest(unittest.TestCase):
    def test_dem5_encoding_preserves_signed_heights_and_missing_cells(self):
        values = np.array([[12.34, -4.26], [np.nan, 52.0]], dtype="float32")
        encoded = encode_tile(values, 53.4, -6.3, 0.001, 0.001)
        result, north, west, latitude_step, longitude_step = decode_tile(encoded)
        np.testing.assert_allclose(result, [[12.3, -4.3], [np.nan, 52.0]], atol=0.001, equal_nan=True)
        self.assertEqual((53.4, -6.3, 0.001, 0.001), (north, west, latitude_step, longitude_step))

    def test_archive_extraction_rejects_traversal_and_never_selects_dsm(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            archive = root / "source.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("survey_dsm.tif", b"not terrain")
            with self.assertRaises(ValueError):
                extract_dtm(archive, root / "extracted")
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("../dtm_escape.tif", b"unsafe")
            with self.assertRaises(ValueError):
                extract_dtm(archive, root / "extracted")
            self.assertFalse((root / "dtm_escape.tif").exists())

    def test_numeric_resampling_keeps_gaps_and_does_not_fill_them_with_coarse_data(self):
        with tempfile.TemporaryDirectory() as scratch, MemoryFile() as memory:
            with memory.open(driver="GTiff", width=100, height=100, count=1, dtype="float32",
                             crs="EPSG:4326", transform=Affine(0.00002, 0, -6.301, 0, -0.00002, 53.401),
                             nodata=-9999) as dataset:
                values = np.full((100, 100), 100.0, dtype="float32")
                values[:50, :] = -9999
                dataset.write(values, 1)
                metadata = {}
                source = {"area": "test", "provider": "fixture", "url": "https://example.invalid/fixture"}
                merge_raster(dataset, Path(scratch), metadata, source)
                self.assertGreater(len(metadata), 0)
                self.assertTrue(all(0 < item["valid_fraction"] < 0.01 for item in metadata.values()))
                for item in metadata.values():
                    decoded, *_ = decode_tile((Path(scratch) / item["name"]).read_bytes())
                    self.assertTrue(np.isnan(decoded).any())
                    np.testing.assert_allclose(decoded[np.isfinite(decoded)], 100.0, atol=0.05)

    def test_unlabelled_tii_raster_requires_the_known_dtm_archive_identifier(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            archive = root / "source.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("TII_1852/TII_1852.tif", b"fixture")
                zipped.writestr("TII_1852/TII_1852_dsm.tif", b"not terrain")
            with self.assertRaises(ValueError):
                extract_dtm(archive, root / "unknown")
            self.assertEqual(1, len(extract_dtm(archive, root / "known", "TII_1852")))
            self.assertFalse((root / "known/TII_1852/TII_1852_dsm.tif").exists())

    def test_five_metre_grid_and_negative_longitude_names_match_android_reader(self):
        rows, cols, north, latitude_step, longitude_step, transform = tile_layout(53.3, -6.4)
        self.assertEqual("dem5_p533_m064@ireland.bin", tile_name(53.3, -6.4))
        self.assertAlmostEqual(53.4, north)
        self.assertLess(abs(latitude_step * 111320 - 5), 0.01)
        self.assertGreater(cols, 1000)
        x, y = transform * (0.5, 0.5)
        self.assertAlmostEqual(-6.4, x)
        self.assertAlmostEqual(north, y)
        self.assertEqual(rows, round(0.1 / latitude_step) + 1)

    def test_hillshade_pixels_are_rejected(self):
        with tempfile.TemporaryDirectory() as scratch, MemoryFile() as memory:
            with memory.open(driver="GTiff", width=2, height=2, count=1, dtype="uint8",
                             crs="EPSG:4326", transform=Affine(0.001, 0, -6.3, 0, -0.001, 53.4)) as dataset:
                with self.assertRaises(ValueError):
                    merge_raster(dataset, Path(scratch), {}, {})


if __name__ == "__main__":
    unittest.main()
