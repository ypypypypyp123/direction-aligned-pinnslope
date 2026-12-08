"""Matched, full-architecture PINNslope fits on one device."""
import hashlib
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn

from data import BATCH

WAVE_WIDTHS = (80, 512, 512, 512, 512, 1)
SLOPE_WIDTHS = (2, 2, 2, 1)


class PanelNetwork(nn.Module):
    """A batch of independent MLPs with one shared initialization."""
    def __init__(self, widths, panels, device):
        super().__init__()
        self.weights, self.biases = nn.ParameterList(),nn.ParameterList()
        for start,end in zip(widths[:-1],widths[1:]):
            ref = nn.Linear(start,end)
            weight = ref.weight.detach().T[None].repeat(panels,1,1).to(device)
            bias = ref.bias.detach()[None,None,:].repeat(panels,1,1).to(device)
            self.weights.append(nn.Parameter(weight.contiguous()))
            self.biases.append(nn.Parameter(bias.contiguous()))

    def layers(self):
        return zip(self.weights,self.biases)

    def forward(self,x):
        for w,b in list(self.layers())[:-1]:
            x = torch.tanh(torch.bmm(x,w)+b)
        return torch.bmm(x,self.weights[-1])+self.biases[-1]

    def residual_and_values(self, x, derivative, n_physics):
        """Forward-mode derivative along the local PDE direction."""
        for w,b in list(self.layers())[:-1]:
            x = torch.tanh(torch.bmm(x,w)+b)
            derivative = torch.bmm(derivative,w)*(1.-x[:,:n_physics].square())
        pde = torch.bmm(derivative,self.weights[-1]).squeeze(-1)
        observed = (torch.bmm(x[:,n_physics:],self.weights[-1])+self.biases[-1]).squeeze(-1)
        return pde, observed


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def configure():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def float_array(x,device):
    return torch.as_tensor(x,dtype=torch.float32,device=device)


def tensor_digest(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def parameter_count(model, panels):
    return sum(p.numel() for p in model.parameters())//panels


def batch_schedule(group, lengths, steps, salt):
    rng = np.random.default_rng(salt+group)
    arrays = tuple(rng.integers(0,size,size=(steps,BATCH)) for size in lengths)
    chain = hashlib.sha256(b"".join(a.tobytes() for a in arrays)).hexdigest()
    return arrays, chain


def rate(k, steps):
    return float(1e-6+(.001-1e-6)*.5*(1.+np.cos(np.pi*k/steps)))


def atomic_torch(path,payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload,temp)
    temp.replace(path)


def unpack_prediction(wave, features_on_grid, scale):
    with torch.no_grad():
        decoded = torch.cat([wave(part).squeeze(-1) for part in features_on_grid.split(384,dim=1)],dim=1)
    out = decoded.cpu().numpy()*scale[:,None]
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite model output")
    return out



