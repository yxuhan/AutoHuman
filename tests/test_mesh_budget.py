import json
from pathlib import Path
import tempfile
import unittest
from autohuman.reconstruct.mesh_budget import export_with_budget

class MeshBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.model=Path(self.temp.name)/'model'
        self.output=self.model/'train/ours_30000';self.output.mkdir(parents=True)
        self.args=['-s','/unused/no_masks','-m',str(self.model),'--iteration','30000','--mesh_res','auto']

    def test_two_exports_correct_size_without_reading_masks(self):
        calls=[]
        def export(argv):
            resolution=int(argv[argv.index('--mesh_res')+1]);calls.append(resolution)
            (self.output/'fuse_post.ply').write_bytes(b'X'*round(.6*resolution**2))
        report=export_with_budget(self.args,export,10000,minimum=64,maximum=512,initial_resolution=192)
        self.assertEqual(len(calls),2);self.assertTrue(report['within_tolerance'])
        self.assertLess(calls[1],calls[0]);self.assertFalse(report['mask_occupancy_used'])
        self.assertEqual((self.output/'fuse_post.ply').stat().st_size,report['selected']['bytes'])

    def test_best_mesh_is_restored_when_second_is_worse(self):
        sizes=iter([15000,22000])
        def export(argv):(self.output/'fuse_post.ply').write_bytes(b'X'*next(sizes))
        report=export_with_budget(self.args,export,10000,tolerance=.01,minimum=64,maximum=512,initial_resolution=192)
        self.assertEqual(len(report['attempts']),2);self.assertFalse(report['within_tolerance'])
        self.assertEqual((self.output/'fuse_post.ply').stat().st_size,15000)

    def test_second_pass_is_bounded_and_failure_to_reach_size_is_reported(self):
        calls=[]
        def export(argv):
            calls.append(int(argv[argv.index('--mesh_res')+1]));(self.output/'fuse_post.ply').write_bytes(b'X'*100)
        report=export_with_budget(self.args,export,10000,minimum=64,maximum=256,initial_resolution=128)
        self.assertEqual(calls,[128,256]);self.assertTrue(report['second_resolution_clamped'])
        self.assertFalse(report['within_tolerance'])

    def test_empty_first_mesh_stops_before_a_second_export(self):
        calls=[]
        def export(argv):calls.append(argv);(self.output/'fuse_post.ply').write_bytes(b'')
        with self.assertRaisesRegex(ValueError,'empty'):export_with_budget(self.args,export,10000)
        self.assertEqual(len(calls),1)

if __name__=='__main__':unittest.main()
