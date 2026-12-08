"""Post-reconstruction Sim(3) alignment; reference JSON is c2w, quaternion xyzw."""
import numpy as np
from scipy.spatial.transform import Rotation

def align_sim3(source, target):
    source, target = np.asarray(source), np.asarray(target)
    x, y = source-source.mean(0), target-target.mean(0)
    u, values, vt = np.linalg.svd(y.T @ x / len(x))
    sign = np.diag([1.,1.,np.linalg.det(u@vt)])
    rotation = u@sign@vt
    scale = np.trace(np.diag(values)@sign) / np.mean(np.sum(x*x,axis=1))
    translation = target.mean(0)-scale*rotation@source.mean(0)
    assert scale > 0 and np.isfinite(scale)
    return scale, rotation, translation, values

def reference_c2w(record):
    pose = np.eye(4)
    pose[:3,:3] = Rotation.from_quat(record['cam_quat']).as_matrix()
    pose[:3,3] = record['cam_trans']
    return pose

def reference_to_model_w2c(c2w_reference, scale, rotation, translation):
    c2w = np.eye(4)
    c2w[:3,:3] = rotation.T @ c2w_reference[:3,:3]
    c2w[:3,3] = rotation.T @ (c2w_reference[:3,3]-translation) / scale
    return np.linalg.inv(c2w)
