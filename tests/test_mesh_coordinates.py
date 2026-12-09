import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
from mesh_coordinates import annotate_identity_coordinates


class CoordinateTests(unittest.TestCase):
    def test_import_discards_only_vertices_unused_by_faces(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'scan.obj'
            p.write_text('v 1 2 3\nv 4 5 6\nv 7 8 9\nv 99 99 99\nf 1/1 2/2 3/3 # surface\n')
            points=[[1,-2,3],[4,-5,6],[7,-8,9]]
            result={"target_vertex_scan_positions":[]}
            annotate_identity_coordinates(result,p,points)
            self.assertEqual(result['source_unreferenced_vertices'],1)
            for bad in (points[:-1], points+[[8,8,8]], [[1,2,3],[4,5,6],[7,8,9]]):
                with self.assertRaisesRegex(ValueError,'do not match'):
                    annotate_identity_coordinates({},p,bad)
            # Negative face indices are relative to vertices defined at that line.
            p.write_text('v 1 2 3\nv 4 5 6\nv 7 8 9\nf -3 -2 -1\nv 99 99 99\n')
            annotate_identity_coordinates(result,p,points)
            self.assertEqual(result['source_unreferenced_vertices'],1)

    def test_import_reflection_is_verified_without_assuming_vertex_order(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"scan.obj";p.write_text("v 1 2 3\nv 4 -5 6\n")
            a={"target_vertex_scan_positions":[[7,8,9]]}
            annotate_identity_coordinates(a,p,[[4,5,6],[1,-2,3],[1,-2,3]])
            self.assertEqual(a["target_vertex_source_obj_positions"],[[7,-8,9]])
            self.assertEqual(a["schema"],3)
            with self.assertRaisesRegex(ValueError,"do not match"):
                annotate_identity_coordinates({},p,[[1,2,3],[4,-5,6]])

if __name__=="__main__":unittest.main()
