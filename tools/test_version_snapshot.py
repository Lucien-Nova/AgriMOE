from pathlib import Path
import importlib.util
import tempfile
import unittest
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('version_snapshot_tested',HERE/'version_snapshot.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class SnapshotTests(unittest.TestCase):
    def test_allowlist_no_results_or_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'outputs'/'example';out.mkdir(parents=True)
            for name in ('run.py','launch.sh','config.json','protocol.md','FINDINGS.md','weights.pt','predictions.json','references.json','result.json'):(out/name).write_text('{}')
            result=m.snapshot(root)
            self.assertEqual(len(result['artifacts']),5)
            self.assertFalse((root/'experiment_snapshots/example/weights.pt').exists())
            self.assertEqual(result,m.snapshot(root))
    def test_existing_snapshot_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'outputs'/'example';out.mkdir(parents=True);(out/'run.py').write_text('initial')
            m.snapshot(root);(out/'run.py').write_text('changed')
            with self.assertRaises(ValueError):m.snapshot(root)
            self.assertEqual((root/'experiment_snapshots/example/run.py').read_text(),'initial')
    def test_symlink_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'outputs'/'example';out.mkdir(parents=True)
            target=root/'private.py';target.write_text('private');(out/'leak.py').symlink_to(target)
            self.assertEqual(m.snapshot(root)['artifacts'],[])
    def test_oversize_candidate_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'outputs'/'example';out.mkdir(parents=True)
            with (out/'run.py').open('wb') as f:f.truncate(m.MAX_BYTES+1)
            with self.assertRaises(ValueError):m.snapshot(root)

if __name__=='__main__':unittest.main()
