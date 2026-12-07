from pathlib import Path
import tempfile
import unittest
import zipfile

from affine import Affine
import numpy as np
from rasterio.io import MemoryFile

from prepare_ireland import decode_tile, encode_tile, extract_dtm, merge_raster, tile_layout, tile_name


class TerrainPreparationTest(unittest.TestCase):
    def test_northern_ireland_ascii_uses_shared_authoritative_projection(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            grid = root / "DTM_1M"
            grid.mkdir()
            raster = grid / "belfast_dtm.asc"
            raster.write_text(
                "ncols 16\nnrows 16\nxllcorner 333877.5\nyllcorner 370030.5\n"
                "cellsize 1\nNODATA_value -9999\n" +
                "\n".join(" ".join(["100"] * 16) for _ in range(16)) + "\n"
            )
            (grid / "survey_dtm.prj").write_text(
                'PROJCS["TM65_Irish_Grid",GEOGCS["GCS_TM65",DATUM["D_TM65",'
                'SPHEROID["Airy_Modified",6377340.189,299.3249646]],'
                'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],'
                'PROJECTION["Transverse_Mercator"],PARAMETER["False_Easting",200000.0],'
                'PARAMETER["False_Northing",250000.0],PARAMETER["Central_Meridian",-8.0],'
                'PARAMETER["Scale_Factor",1.000035],PARAMETER["Latitude_Of_Origin",53.5],'
                'UNIT["Meter",1.0]]'
            )
            import rasterio
            with rasterio.open(raster) as dataset:
                metadata = {}
                source = {"area": "Northern Ireland", "provider": "OSNI", "url": "https://example.invalid/fixture"}
                merge_raster(dataset, root, metadata, source)
                self.assertTrue(metadata)
                for item in metadata.values():
                    values, *_ = decode_tile((root / item["name"]).read_bytes())
                    np.testing.assert_allclose(values[np.isfinite(values)], 100.0, atol=0.05)
                    self.assertTrue(54 < item["south"] < 56)

    def test_ascii_extraction_preserves_projection_and_rejects_windows_traversal(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            archive = root / "source.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("DTM_1M\\terrain_dtm.asc", b"fixture")
                zipped.writestr("DTM_1M\\terrain_dtm.prj", b"projection")
                zipped.writestr("DSM_1M\\terrain_dsm.asc", b"not terrain")
            rasters = extract_dtm(archive, root / "extracted")
            self.assertEqual([root / "extracted/DTM_1M/terrain_dtm.asc"], rasters)
            self.assertTrue((root / "extracted/DTM_1M/terrain_dtm.prj").exists())
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("..\\dtm_escape.asc", b"unsafe")
            with self.assertRaises(ValueError):
                extract_dtm(archive, root / "unsafe")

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
