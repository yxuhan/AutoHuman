"""Verify the native OBJ importer convention against actual UE vertex positions."""
import struct
import hashlib
from pathlib import Path



def obj_import_coordinates(source_obj, imported_positions):
    if Path(source_obj).suffix.lower() != ".obj":
        raise ValueError("Import coordinate verification currently requires OBJ")
    positions, references = [], []
    for line in Path(source_obj).read_text().splitlines():
        parts = line.split('#', 1)[0].split()
        if not parts:
            continue
        if parts[0] == 'v':
            positions.append(tuple(map(float, parts[1:4])))
        elif parts[0] == 'f':
            for corner in parts[1:]:
                index = int(corner.split('/')[0])
                if index == 0:
                    raise ValueError('OBJ vertex indices cannot be zero')
                references.append(index - 1 if index > 0 else len(positions) + index)
    if any(index < 0 or index >= len(positions) for index in references):
        raise ValueError('OBJ face references a missing vertex')
    # UE discards vertices unused by any polygon. They are not part of the
    # imported surface and cannot be evidence of an incorrect transform.
    used = set(references) if references else set(range(len(positions)))
    f32 = lambda p: struct.unpack("<fff", struct.pack("<fff", *p))
    reflected = {f32((positions[i][0], -positions[i][1], positions[i][2])) for i in used}
    actual = {tuple(p) for p in imported_positions}
    if not actual or actual != reflected:
        raise ValueError("Actual UE imported positions do not match the OBJ importer Y reflection; refusing an unverified coordinate conversion")
    return {"source_obj_to_identity_scan_matrix": [[1, 0, 0, 0], [0, -1, 0, 0],
                                                   [0, 0, 1, 0], [0, 0, 0, 1]],
            "import_vertex_positions_verified": True, "import_unique_positions": len(actual),
            "source_unreferenced_vertices": len(positions) - len(used),
            "source_input_obj_sha256": hashlib.sha256(Path(source_obj).read_bytes()).hexdigest()}


def annotate_identity_coordinates(anchors, source_obj, imported_positions):
    anchors.update(obj_import_coordinates(source_obj, imported_positions))
    anchors["schema"] = 3
    anchors["target_vertex_source_obj_positions"] = [[p[0], -p[1], p[2]]
                                                     for p in anchors["target_vertex_scan_positions"]]
    return anchors
