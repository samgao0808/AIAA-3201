"""Audit course JSON convention against independently reconstructed COLMAP poses."""
import importlib.util
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('colmap_reader', root/'vendor/i3dgs/dataloaders/read_write_model.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
poses = reader.read_images_binary(str(root.parent/'data/local_colmap_runs/20261110_203417_204460/sparse/0/images.bin'))
reference = {r['image_name']:r for r in json.loads((root.parent/'data/phase2_re10k1/reference/cameras.json').read_text())}
centers, orientations, records = [], [], []
for item in poses.values():
    if item.name in reference:
        rwc = reader.qvec2rotmat(item.qvec)
        centers.append(-rwc.T @ item.tvec)
        orientations.append(rwc.T)
        records.append(reference[item.name])
x = np.array(centers)
estimated_rot = np.array(orientations)
results = {}
for convention in ['camera_to_world', 'world_to_camera']:
    rot = Rotation.from_quat([r['cam_quat'] for r in records]).as_matrix()
    center = np.array([r['cam_trans'] for r in records])
    if convention == 'world_to_camera':
        center = -np.einsum('nji,nj->ni',rot,center)
        rot = rot.transpose(0,2,1)
    matrix = np.einsum('nij,nkj->ik',rot,estimated_rot)
    u,s,v = np.linalg.svd(matrix)
    d = np.diag([1,1,np.linalg.det(u@v)])
    alignment = u@d@v
    xc = (x-x.mean(0)) @ alignment.T
    yc = center-center.mean(0)
    scale = np.sum(xc*yc)/np.sum(xc*xc)
    residual = scale*xc-yc
    rotation_error = Rotation.from_matrix(rot @ (alignment@estimated_rot).transpose(0,2,1)).magnitude()*180/np.pi
    results[convention] = {'rotation_constrained_scale':float(scale),
        'position_rmse':float(np.sqrt(np.mean(np.sum(residual**2,axis=1)))),
        'rotation_error_mean_degrees':float(rotation_error.mean()),
        'center_span':float(np.linalg.norm(np.ptp(center,axis=0)))}
report = {'quaternion_order':'xyzw', 'matched_training_cameras':len(records),
          'audit_source':'Independent first-phase COLMAP, not an i3dgs experiment outcome',
          'candidates':results}
(root/'evidence/reference_convention_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
