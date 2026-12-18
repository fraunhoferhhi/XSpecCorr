"""Regression tests for the Synth generator and flow format."""

# Copyright (c) 2026 Fraunhofer-Gesellschaft e.V.
# Contact: Eric L. Wisotzky, Fraunhofer HHI, Berlin, Germany

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import genflow
from config import MultiGridDatasetConfig, PerspectiveDatasetConfig, ZeroDatasetConfig
from sample_generator import generate_sample
from spectral_camera import BandType, CameraPairGenerator, SpectralMaterial
from utils import build_visible_flow_and_valid_mask, warp_rgba_with_flow_B2A, read_flow_flo, write_flow_flo
from create_flow_png import read_flow_file


class FixtureDatabase:
    def __init__(self, *args):
        pass

    def get_stats(self):
        return {}

    def sample_material_for_camera_pair(self, rng, camera_pair, exclude_ids=None, **kwargs):
        sid = str(len(exclude_ids or []))
        x = np.linspace(100, 15000, 2000)
        return SpectralMaterial(sid, 'fixture', x, .5 + .4 * np.sin(x / 1000 + int(sid)), 'fixture')


class GeneratorTests(unittest.TestCase):
    def test_camera_defaults(self):
        for seed in range(25):
            p = CameraPairGenerator().generate(np.random.default_rng(seed))
            self.assertNotEqual(p.camera_from.band_definition.band_type, p.camera_to.band_definition.band_type)
        with self.assertRaises(ValueError):
            CameraPairGenerator([BandType.VISIBLE])

    def test_visibility(self):
        a = np.ones((8, 12, 4), np.float32)
        u = np.full((8, 12), 2, np.float32)
        v = np.zeros_like(u)
        b = warp_rgba_with_flow_B2A(a, u, v)
        _, _, mask, _ = build_visible_flow_and_valid_mask([a], [b], [u], [v], .5)
        self.assertTrue(np.all(mask[:, :-2] == 255))
        self.assertTrue(np.all(mask[:, -2:] == 0))

    def test_flow_io(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'test.flo'
            flow = np.zeros((8, 12, 2), np.float32)
            write_flow_flo(flow, np.ones((8, 12), np.uint8), p)
            np.testing.assert_array_equal(read_flow_flo(p)[0], flow)
            data = p.read_bytes()
            for bad in (b'', data[:-4], data + b'x'):
                p.write_bytes(bad)
                with self.assertRaises(ValueError):
                    read_flow_file(str(p))

    def test_regimes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for cls in (MultiGridDatasetConfig, PerspectiveDatasetConfig, ZeroDatasetConfig):
                cfg = cls(H=32, W=48, num_polygons_range=(2, 2))
                cp = cfg.spectral_cfg.create_camera_pair()
                cp.initialize(np.random.default_rng(0))
                a = generate_sample(3, root / (cls.__name__ + 'a'), cfg, FixtureDatabase(), cp, relative_base_dir=root)
                b = generate_sample(3, root / (cls.__name__ + 'b'), cfg, FixtureDatabase(), cp, relative_base_dir=root)
                for key in ('img_from_relpath', 'img_to_relpath', 'flow_relpath'):
                    self.assertEqual((root / getattr(a, key)).read_bytes(), (root / getattr(b, key)).read_bytes())
                if cls is ZeroDatasetConfig:
                    flow, valid = read_flow_flo(root / a.flow_relpath)
                    self.assertTrue(np.all(flow[valid != 0] == 0))

    def test_cli_manifest_and_guard(self):
        original = genflow._build_zero_cfg
        def small(*args):
            cfg = original(*args)
            cfg.H, cfg.W = 32, 48
            return cfg
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / 'out'
            args = ['genflow.py', '--out-dir', str(out), '--bands', 'Visible,NIR',
                    '--flows', 'zero', '--colors', 'grayscale', '--polygons', '2',
                    '--samples-per-combination', '1']
            with patch.object(sys, 'argv', args), patch.object(genflow, 'MaterialDatabase', FixtureDatabase), \
                 patch.object(genflow, '_build_zero_cfg', small), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                genflow.main()
                with self.assertRaises(FileExistsError):
                    genflow.main()
            manifest = json.loads((out / 'manifest.json').read_text())
            self.assertTrue(manifest['complete'])
            self.assertEqual(manifest['generated'], 2)
            for r in manifest['samples']:
                self.assertTrue((out / r['flow_relpath']).is_file())
                self.assertIn('camera_ranges_nm', r)


if __name__ == '__main__':
    unittest.main()
