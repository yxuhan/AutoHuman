"""Verify the native OBJ importer convention against actual UE vertex positions."""
import struct
import hashlib
from pathlib import Path



def obj_import_coordinates(source_obj, imported_positions):
    if Path(source_obj).suffix.lower() != ".obj":
        raise ValueError("Import coordinate verification currently requires OBJ")
    positions = [tuple(map(float, line.split()[1:4])) for line in
                 Path(source_obj).read_text().splitlines() if line.startswith("v ")]
    f32 = lambda p: struct.unpack("<fff", struct.pack("<fff", *p))
    reflected = {f32((p[0], -p[1], p[2])) for p in positions}
    actual = {tuple(p) for p in imported_positions}
    if not actual or actual != reflected:
        raise ValueError("Actual UE imported positions do not match the OBJ importer Y reflection; refusing an unverified coordinate conversion")
    return {"source_obj_to_identity_scan_matrix": [[1, 0, 0, 0], [0, -1, 0, 0],
                                                   [0, 0, 1, 0], [0, 0, 0, 1]],
            "import_vertex_positions_verified": True, "import_unique_positions": len(actual),
            "source_input_obj_sha256": hashlib.sha256(Path(source_obj).read_bytes()).hexdigest()}


def annotate_identity_coordinates(anchors, source_obj, imported_positions):
    anchors.update(obj_import_coordinates(source_obj, imported_positions))
    anchors["schema"] = 3
    anchors["target_vertex_source_obj_positions"] = [[p[0], -p[1], p[2]]
                                                     for p in anchors["target_vertex_scan_positions"]]
    return anchors
