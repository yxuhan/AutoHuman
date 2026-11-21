"""Compose a calibrated view with the solved Identity transform."""
import numpy as np


def camera_ue(c2w, source_to_character, calibration):
    """STFR/OpenCV -> calibrated OBJ -> verified UE import -> character mesh.

    STFR texture cameras are right/down/forward (render_gbuffer.compute_rays),
    while UE cameras are forward/right/up. The two
    handedness changes cancel. Use the recorded similarity, never ICP.
    """
    calibrated = np.eye(4)
    calibrated[:3,:3] = float(calibration['scale']) * np.asarray(calibration['rotation'])
    calibrated[:3,3] = calibration['translation']
    transform = np.asarray(source_to_character) @ calibrated
    scale = np.linalg.norm(transform[:3,:3], axis=0)
    if not np.allclose(scale, scale.mean(), rtol=1e-6) or scale.min() <= 0:
        raise ValueError('Camera transform must be a uniform similarity')
    basis = np.array([[0,1,0],[0,0,-1],[1,0,0]],float)
    pose = transform @ np.asarray(c2w)
    rotation = pose[:3,:3] @ basis / scale.mean()
    if not np.allclose(rotation.T @ rotation,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(rotation),1,atol=1e-5):
        raise ValueError('Camera handedness/rotation is invalid')
    return {'position_cm':pose[:3,3].tolist(), 'forward':rotation[:,0].tolist(),
            'right':rotation[:,1].tolist(), 'up':rotation[:,2].tolist()}
