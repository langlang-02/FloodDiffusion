"""Root + two wrist-yaw and two ankle-roll poses, no rotational alignment."""
import torch
from g1.common import JOINT_NAMES

POINT_NAMES = ('root', 'left_hand', 'right_hand', 'left_foot', 'right_foot')
JOINTS = ('left_wrist_yaw_joint', 'right_wrist_yaw_joint',
          'left_ankle_roll_joint', 'right_ankle_roll_joint')
INDICES = [JOINT_NAMES.index(name) for name in JOINTS]

def poses(native, fk_result):
    # Positions use the same hinge anchors as MoMask; orientation is the body
    # after the endpoint hinge, so wrist-yaw and ankle-roll rotation are included.
    position = torch.cat((native[..., None, :3], fk_result['anchors'][..., INDICES, :]), -2)
    rotation = fk_result['body_rot'][..., [0] + [i+1 for i in INDICES], :, :]
    return position, rotation

def rotation_angle_deg(pred, target):
    delta = pred @ target.transpose(-1, -2)
    vee = torch.stack((delta[..., 2, 1]-delta[..., 1, 2],
                       delta[..., 0, 2]-delta[..., 2, 0],
                       delta[..., 1, 0]-delta[..., 0, 1]), -1)
    sine = .5*vee.norm(dim=-1)
    cosine = .5*(delta.diagonal(dim1=-2, dim2=-1).sum(-1)-1)
    return torch.atan2(sine, cosine).rad2deg()

def fivepoint_values(pred, gt, pred_fk, gt_fk):
    """Return per-frame values [...,T], retaining temporal dimension for reduction."""
    pp, pr = poses(pred, pred_fk); gp, gr = poses(gt, gt_fk)
    distance = (pp-gp).norm(dim=-1)*1000
    relative = ((pp-pp[..., :1, :])-(gp-gp[..., :1, :])).norm(dim=-1)*1000
    angle = rotation_angle_deg(pr, gr)
    values = {}
    for i, name in enumerate(POINT_NAMES):
        values[name+'_position_mm'] = distance[..., i]
        values[name+'_root_relative_position_mm'] = relative[..., i]
        values[name+'_rotation_deg'] = angle[..., i]
    values['fivepoint_position_mm'] = distance.mean(-1)
    values['fivepoint_root_relative_position_mm'] = relative.mean(-1)
    values['fivepoint_rotation_deg'] = angle.mean(-1)
    return values
