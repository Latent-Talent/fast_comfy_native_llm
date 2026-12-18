import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from qwen4.reuse import validate_export, fingerprint, asset_files, MIXED_FORMAT


class ReuseTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / 'model'
        self.source.mkdir()
        for name in ('model.safetensors.index.json','config.json','tokenizer.json','processor_config.json'):
            (self.source / name).write_bytes(b'{}')
        self.shard = self.source / 'model.safetensors'
        self.shard.write_bytes(b'test')
        self.dst = self.source.parent / 'model-W3A8-Mixed.safetensors'
        self.dst.write_bytes(b'export')
        self.settings = dict(progressive_fallback=True, max_error=20, codebook_selection='spread_probe_v1')
        self.records = [(self.shard,42,'expert',dict(shape=[8,64,256],dtype='BF16'),'expert-w3a8')]
        self.assets = asset_files(self.source)
        self.manifest = dict(source='model',format=MIXED_FORMAT,conversion_settings=self.settings,
            assets={k:k for k in self.assets},quantized={},fallback_bf16={},
            expert_banks={'expert':dict(original_shape=[8,64,256],original_dtype='BF16',
            groups=[dict(tensors={'weight':'w'},attempted_error_pct=[{'w3a8':12.0}]*8)])})
        self.reader = Mock()
        self.reader.keys.return_value = [*self.assets, 'w']

    def check(self):
        with patch('qwen4.reuse.read_manifest',return_value=self.manifest), patch('qwen4.reuse.read_asset',return_value=b'{}'):
            return validate_export(self.reader,self.source,self.dst,self.records,20,False,True)

    def test_legacy(self):
        self.assertTrue(self.check()['reused'])
        self.settings['max_error'] = 10
        with self.assertRaises(ValueError):
            self.check()
        self.settings['max_error'] = 20
        os.utime(self.shard,(self.dst.stat().st_mtime+5,)*2)
        with self.assertRaises(ValueError):
            self.check()
        self.assertEqual(self.dst.read_bytes(),b'export')

    def test_fingerprint(self):
        self.manifest['source_fingerprint'] = fingerprint(self.source,self.records,self.settings,self.assets)
        self.assertEqual(self.check()['match'],'fingerprint')
        (self.source/'tokenizer.json').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.check()

    def test_recipe(self):
        self.records[0] = (*self.records[0][:-1],'expert-w4a8')
        with self.assertRaises(ValueError):
            self.check()
