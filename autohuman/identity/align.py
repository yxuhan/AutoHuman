"""Export actual solved and conformed meshes back to raw 2DGS coordinates."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from autohuman.shared import scan_directory, identity_handoff, alignment_directory
from autohuman.shared import ROOT, read, write, sha, artifact, apply


def transforms(manifest, anchors, vertices):
    import numpy as np
    from autohuman.support.mesh_utils import similarity

    if anchors.get("schema", 0) < 3 or not anchors.get("import_vertex_positions_verified"):
        raise ValueError("Verified Identity import coordinates required")
    if anchors["source_input_obj_sha256"] != manifest["mesh"]["sha256"]:
        raise ValueError("Identity used a different scan")
    native = np.asarray(anchors["target_vertices"])
    if native.shape != vertices.shape or not np.allclose(native, vertices, atol=1e-5, rtol=0):
        raise ValueError("DNA correspondence belongs to another mesh")
    imported = np.asarray(anchors["source_obj_to_identity_scan_matrix"])
    fit = similarity(np.asarray(anchors["target_vertex_scan_positions"]), vertices)
    conform = np.asarray(manifest["source_obj_to_raw_matrix"]) @ np.linalg.inv(imported)
    return conform @ np.linalg.inv(fit), conform


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True, type=Path)
    a = p.parse_args()
    job = a.job.resolve()
    if job.parent != ROOT / "runs/autohuman":
        raise ValueError("Invalid experiment path")
    import numpy as np
    from autohuman.support.mesh_utils import load_obj
    from autohuman.support.mesh_utils import write_obj

    manifest = read(scan_directory(job) / "manifest.json")
    anchors = read(identity_handoff(job) / "identity_alignment.json")
    v, uv, f, ft = load_obj(identity_handoff(job) / "metahuman_face.obj")
    actual, conform = transforms(manifest, anchors, v)
    out = alignment_directory(job)
    out.mkdir(parents=True, exist_ok=True)

    def export(name, points, matrix):
        order = [0, 2, 1] if np.linalg.det(matrix[:3, :3]) < 0 else [0, 1, 2]
        path = out / name
        write_obj(path, apply(points, matrix), uv, f[:, order], ft[:, order])
        return artifact(path)

    report = {
        "mesh": export("metahuman_solved_2dgs.obj", v, actual),
        "identity_conformed": export(
            "identity_conformed_2dgs.obj", np.asarray(anchors["target_vertex_scan_positions"]), conform
        ),
        "character_to_reconstruction_matrix": actual.tolist(),
        "reference_mesh": manifest["raw_mesh"],
        "input_mesh_sha256": manifest["mesh"]["sha256"],
        "target_mesh_sha256": sha(identity_handoff(job) / "metahuman_face.obj"),
        "identity_alignment_sha256": sha(identity_handoff(job) / "identity_alignment.json"),
        "method": "inverse solved Identity similarity, verified import transform, recorded raw/canonical transform",
        "generic_template_mapping": False,
        "new_icp_or_registration": False,
    }
    write(out / "solved_alignment.json", report)
    stage = identity_handoff(job).parent
    write(
        stage / "manifest.json",
        {
            "alignment": artifact(out / "solved_alignment.json"),
            "geometry": artifact(identity_handoff(job) / "geometry.json"),
            "solve": artifact(identity_handoff(job) / "identity_solve.json"),
            "mesh": report["mesh"],
            "identity_conformed": report["identity_conformed"],
        },
    )
    print(__import__("json").dumps(report))


if __name__ == "__main__":
    main()
