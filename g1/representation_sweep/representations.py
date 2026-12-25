"""Explicit G1 motion features and differentiable decoders (20 Hz, column 6D).

motion_ae70: user-specified Euler-yaw heading; backward physical velocities.
textop69: TextOp v3 expanded from 23 to 29 hinges; forward per-frame differences.
dart223: DART/TextOp v4-inspired redundant canonical pose features, using the
29 evaluation hinge anchors instead of the original 27 extended body points.
All adapters preserve the last frame; unused terminal forward differences are zero.
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from g1.common import rotation_6d_to_matrix, rotation_matrix_to_6d, extract_root_yaw, yaw_to_matrix
from g1.kinematics import rot6d
from g1.rot6d69 import encode_native as encode_rot69, decode_native as decode_rot69

SPECS = {
 'motion_ae70': dict(dim=70, fields=[['joint_pos',29],['joint_vel',29],['pelvis_rot6d_b',6],['pelvis_lin_vel_b',3],['pelvis_ang_vel_b',3]], anchors='initial GT XYZ and Euler yaw', derivative='backward / seconds', source='user-specified; current Euler-yaw heading'),
 'textop69': dict(dim=69, fields=[['roll_pitch_sincos',4],['yaw_delta',1],['contact',2],['local_xyz_delta',3],['height',1],['joint_pos',29],['joint_delta',29]], anchors='initial GT XY and Euler yaw; height predicted', derivative='forward / frame', source='TextOp public FeatureVersion3, 23->29 DoF adaptation'),
 'dart223': dict(dim=223, fields=[['native_pose',38],['xyz_delta',3],['rotation_delta6d',6],['joint_anchor_xyz',87],['joint_anchor_delta',87],['contact',2]], anchors='none; coordinates canonicalized by native data preprocessing', derivative='forward / frame', source='DART/TextOp v4-inspired adaptation, 29 hinge anchors, canonical native clip coordinates, height unshifted'),
 'rot69': dict(dim=69, fields=[['canonical_rot68',68],['absolute_yaw',1]], anchors='initial GT XY; yaw and height predicted', derivative='backward / frame', source='existing FD rot69 control'),
}

def encode(native, kind, contact=None, positions=None):
    x=np.asarray(native,dtype=np.float64);n=len(x)
    if kind=='rot69':return encode_rot69(native)[0]
    r=rotation_6d_to_matrix(x[:,3:9]);yaw=np.unwrap(extract_root_yaw(r));h=yaw_to_matrix(yaw)
    if kind=='motion_ae70':
        tilt=h.transpose(0,2,1)@r
        jv=np.concatenate((np.zeros((1,29)),np.diff(np.unwrap(x[:,9:],axis=0),axis=0)*20))
        v=np.concatenate((np.zeros((1,3)),np.diff(x[:,:3],axis=0)*20))
        w=np.concatenate((np.zeros((1,3)),Rotation.from_matrix(r[1:]@r[:-1].transpose(0,2,1)).as_rotvec()*20)) if n>1 else np.zeros((1,3))
        return np.concatenate((x[:,9:],jv,rotation_matrix_to_6d(tilt),np.einsum('tji,tj->ti',h,v),np.einsum('tji,tj->ti',h,w)),axis=-1).astype('float32')
    if contact is None:raise ValueError('Contact labels required')
    if kind=='textop69':
        roll=np.arctan2(r[:,2,1],r[:,2,2]);pitch=np.arctan2(-r[:,2,0],np.hypot(r[:,0,0],r[:,1,0]))
        sc=np.stack((np.sin(roll),np.cos(roll)-1,np.sin(pitch),np.cos(pitch)-1),-1)
        delta=np.concatenate((np.diff(x[:,:3],axis=0),np.zeros((1,3))))
        dy=np.concatenate((np.diff(yaw),[0]))[:,None]
        dq=np.concatenate((np.diff(x[:,9:],axis=0),np.zeros((1,29))))
        return np.concatenate((sc,dy,contact,np.einsum('tji,tj->ti',h,delta),x[:,2:3],x[:,9:],dq),-1).astype('float32')
    if kind=='dart223':
        if positions is None:raise ValueError('FK anchor positions required')
        dr=np.concatenate((r[1:]@r[:-1].transpose(0,2,1),np.eye(3)[None]))
        dp=np.concatenate((np.diff(positions,axis=0),np.zeros((1,29,3))))
        return np.concatenate((x,np.concatenate((np.diff(x[:,:3],axis=0),np.zeros((1,3)))),rotation_matrix_to_6d(dr),positions.reshape(n,87),dp.reshape(n,87),contact),-1).astype('float32')
    raise KeyError(kind)

def heading(yaw):
    c,s=yaw.cos(),yaw.sin();z=torch.zeros_like(c);o=torch.ones_like(c)
    return torch.stack((c,-s,z,s,c,z,z,z,o),-1).reshape(*yaw.shape,3,3)

def exp_so3(v):
    # Polynomial at zero avoids undefined sqrt/norm second derivatives.
    theta=v.square().sum(-1).clamp_min(1e-12).sqrt()
    a=torch.sinc(theta/torch.pi);b=.5*torch.sinc(theta/(2*torch.pi)).square()
    x,y,z=v.unbind(-1);zero=torch.zeros_like(x)
    skew=torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),-1).reshape(*v.shape[:-1],3,3)
    return torch.eye(3,device=v.device,dtype=v.dtype)+a[...,None,None]*skew+b[...,None,None]*(skew@skew)

def anchor(native):
    r=rotation_6d_to_matrix(native[:1,3:9])
    return np.concatenate((native[0,:3],[extract_root_yaw(r)[0]])).astype('float32')

def decode(feature, anchors, kind):
    f=feature.float();anchors=anchors.float()
    if kind=='rot69':return decode_rot69(f,anchors)
    if kind=='dart223':
        r=rot6d(f[...,3:9]);return torch.cat((f[...,:3],r[...,0],r[...,1],f[...,9:38]),-1)
    if kind=='motion_ae70':
        tilt=rot6d(f[...,58:64])
        # E=H_t^T (R_t R_{t-1}^T) H_t = tilt_t tilt_{t-1}^T H(delta_yaw).
        # Therefore H(delta_yaw)=tilt_{t-1} tilt_t^T Exp(omega_b/20).
        delta=tilt[:,:-1]@tilt[:,1:].transpose(-1,-2)@exp_so3(f[:,1:,67:70]/20)
        dy=torch.atan2(delta[...,1,0],delta[...,0,0])
        yaw=anchors[:,3:4]+torch.cat((f.new_zeros(len(f),1),dy.cumsum(1)),1)
        h=heading(yaw);r=h@tilt
        v=(h@f[...,64:67,None]).squeeze(-1)/20
        xyz=anchors[:,None,:3]+torch.cat((f.new_zeros(len(f),1,3),v[:,1:].cumsum(1)),1)
        return torch.cat((xyz,r[...,0],r[...,1],f[...,:29]),-1)
    if kind=='textop69':
        roll=torch.atan2(f[...,0],f[...,1]+1);pitch=torch.atan2(f[...,2],f[...,3]+1)
        yaw=anchors[:,3:4]+torch.cat((f.new_zeros(len(f),1),f[:,:-1,4].cumsum(1)),1)
        cr,sr,cp,sp=roll.cos(),roll.sin(),pitch.cos(),pitch.sin();z=torch.zeros_like(cr)
        tilt=torch.stack((cp,sp*sr,sp*cr,z,cr,-sr,-sp,cp*sr,cp*cr),-1).reshape(*roll.shape,3,3)
        h=heading(yaw);r=h@tilt;v=(h@f[...,7:10,None]).squeeze(-1)
        xy=anchors[:,None,:2]+torch.cat((f.new_zeros(len(f),1,2),v[:,:-1,:2].cumsum(1)),1)
        return torch.cat((xy,f[...,10:11],r[...,0],r[...,1],f[...,11:40]),-1)
    raise KeyError(kind)
