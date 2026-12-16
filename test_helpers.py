"""Small offline tests. Full positive checks require the pinned snapshots and runtime."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import layout
import materialize as m
import overlay
import verify


class Helpers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_wrong_input_and_clobber(self):
        with self.assertRaises(ValueError):
            m.extract(self.root, self.root / 'out')
        output = self.root / 'existing'
        output.write_bytes(b'existing')
        with self.assertRaises(FileExistsError):
            m.extract(self.root, output)
        self.assertEqual(output.read_bytes(), b'existing')
        with self.assertRaises(ValueError):
            m.verify(output)
        with self.assertRaises(ValueError):
            m.read_header(io.BytesIO((8_000_001).to_bytes(8, 'little')))

    def test_reject_manifest_traversal(self):
        recipe = self.root / 'DWM_RECIPE'
        recipe.mkdir()
        manifest = dict(all_non_target_bytes_equal=True, all_passed=True,
                        records=[dict(shard='../bad.safetensors')] * 26)
        (recipe / 'materialized-verification.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'invalid shard'):
            m.plan(self.root)

    def test_shards(self):
        self.assertEqual(len(m.NAMES), 52)
        self.assertEqual(layout.pieces(b'abcdefgh', 2), [b'abcd', b'efgh'])
        with self.assertRaises(ValueError):
            layout.pieces(b'abc', 2)

    def test_overlay(self):
        (self.root / 'config').mkdir()
        upstream = 'config/cluster.json'
        mounts = [['{checkout}/cache', '/cache', 'rw']]
        recipe = dict(model='v41-flash-1214', container=dict(image='spark-ds41f:1214', mounts=mounts))
        (self.root / upstream).write_text(json.dumps(recipe))
        a = overlay.profile(self.root, upstream, self.root)
        self.assertEqual(a['extends']['shape'], 'tp4-ring')
        self.assertEqual(a['set']['container']['mounts'], mounts + [[str(self.root), '/wob', 'ro']])
        self.assertEqual(a['serve_options']['--host'], '127.0.0.1')
        with patch.object(overlay.os, 'sysconf', return_value=4096):
            duo = overlay.profile(self.root, upstream, self.root, 'tp2-direct')
            self.assertEqual(duo['set']['expert_offload']['global_slots'], 8300)
            self.assertEqual(duo['serve_options']['--port'], '18000')
            self.assertEqual(duo['extends']['shape'], 'tp2-direct')
        with patch.object(overlay.os, 'sysconf', return_value=65536), self.assertRaises(ValueError):
            overlay.profile(self.root, upstream, self.root, 'tp2-direct')
        with self.assertRaises(ValueError):
            overlay.profile(self.root, upstream, Path('relative'))
        other = 'config/other.local.json'
        (self.root / other).write_text(json.dumps({'extends': {'config': upstream, 'shape': 'tp3-triangle'}}))
        with self.assertRaises(ValueError):
            overlay.profile(self.root, other, self.root)

    def test_three_labels_one_backend_fails(self):
        def fake(base, path, body=None):
            if path == 'models':
                return dict(data=[dict(id=m) for m in verify.MODELS.values()])
            scores = [{str(i): -i for i in range(5)}]
            return dict(model=body['model'], choices=[dict(logprobs=dict(top_logprobs=scores))], usage={})
        with patch.object(verify, 'call', fake), self.assertRaisesRegex(ValueError, 'identical'):
            verify.run('local')


if __name__ == '__main__':
    unittest.main()
