"""FloodDiffusion Wan 1D causal VAE with the seven active TextOp loss terms."""
import torch
from torch import nn
from torch.nn import functional as F
from models.vae_wan_1d import VAEWanModel
from .wan import WanVAE_
from g1.kinematics import matrix_quaternion

DEFAULT_WEIGHTS = dict(rec=1., kl=1e-4, body_trans=.05, body_rot=.01,
                       dof_pos=.03, dof_vel=1e-5, foot_contact=.01)


def masked_huber(pred, target, valid):
    error = F.huber_loss(pred, target, reduction='none', delta=1.)
    mask = valid
    while mask.ndim < error.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(error)
    return (error * mask).sum() / mask.sum().clamp_min(1)


class G1CausalVAE(VAEWanModel):
    def __init__(self, mean, std, **params):
        super().__init__(input_dim=len(mean), **params)
        if self.downsample_factor not in (2,4):
            raise ValueError('Supported temporal factors: 2,4')
        self.model = WanVAE_(input_dim=len(mean), **params)
        self.mean.copy_(torch.as_tensor(mean))
        self.std.copy_(torch.as_tensor(std))

    def reconstruct(self, features, sample=False):
        length = features.shape[1]
        normalized = (features - self.mean) / self.std
        padding = (-(length - 1)) % self.downsample_factor
        if padding:
            normalized = torch.cat((normalized, normalized[:, -1:].expand(-1, padding, -1)), 1)
        mu, logvar = self.model.encode(normalized.transpose(1, 2), [0, 1], return_dist=True)
        logvar = logvar.clamp(-10, 10)
        z = self.model.reparameterize(mu, logvar) if sample else mu
        pred = self.model.decode(z, [0, 1]).transpose(1, 2)[:, :length]
        if pred.shape != features.shape:
            raise RuntimeError(f'Unexpected output shape: {pred.shape} vs {features.shape}')
        return pred * self.std + self.mean, mu, logvar
