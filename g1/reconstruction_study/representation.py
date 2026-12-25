"""rot68_all changes exactly the six root rotation channels of canonical rot68."""
import numpy as np
import torch
from g1.rot6d68 import encode_native
from g1.kinematics import rot6d

SPEC = dict(id='rot68_all_v1', dim=68, fps=20,
            change='58:64 full root rotation including yaw; all other rot68 channels unchanged',
            decode='predicted full rotation; integrate current-heading XY; initial GT XY only')

def encode(native):
    feature, anchors = encode_native(native)
    feature[:, 58:64] = native[:, 3:9]
    return feature, anchors

def decode(feature, anchors):
    rotation = rot6d(feature[..., 58:64])
    yaw = torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
    c, s = yaw.cos(), yaw.sin()
    dx, dy = feature[..., 65], feature[..., 66]
    world = torch.stack((c*dx-s*dy, s*dx+c*dy), -1)
    xy = anchors[:, None, :2] + torch.cat((torch.zeros_like(world[:, :1]), world[:, 1:].cumsum(1)), 1)
    return torch.cat((xy, feature[..., 67:68], rotation[..., 0], rotation[..., 1], feature[..., :29]), -1)
