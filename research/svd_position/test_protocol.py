"""Regression checks for the structural operators and data release contracts."""
import numpy as np
import torch

from research.residual_20to20.models import Codec, unpack
from .evaluate import moments
from .export import spectrum
from .losses import eigensystem, penalty, physical_patches
from .model import PositionCorrector
from .train import diagnostic


def test_physical_patch_layout_is_lossless():
    x=torch.arange(2*2*20*32*64).view(2,2,20,32,64).float()
    z=physical_patches(x)
    assert z.shape==(2,20,32,8,16)
    restored=unpack(z.flatten(0,1)).view(2,20,2,32,64).transpose(1,2)
    torch.testing.assert_close(x,restored,rtol=0,atol=0)


def test_explicit_gram_eigenvalue_gradients_match_torch():
    field=torch.randn(2,3,10,4,4,dtype=torch.double,requires_grad=True)
    values,_,_=eigensystem(field)
    native=torch.linalg.eigvalsh(field.flatten(-2)@field.flatten(-2).transpose(-1,-2)/16).flip(-1)
    torch.testing.assert_close(values,native,rtol=1e-10,atol=1e-10)
    a,=torch.autograd.grad(values[...,:4].sum(),field,retain_graph=True)
    b,=torch.autograd.grad(native[...,:4].sum(),field)
    torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-10)


def test_absolute_error_modes_drop_with_amplitude():
    field=torch.randn(2,3,12,4,4,dtype=torch.double)
    a,_=penalty(field,'energy')
    b,_=penalty(field/2,'energy')
    torch.testing.assert_close(a,b*4.,rtol=1e-10,atol=1e-10)


def test_shared_gradient_norm_uses_only_common_layer_weights():
    g=(torch.tensor([2.,0]),torch.tensor([10.]))
    h=(torch.tensor([-4.,0]),None)
    actual=diagnostic(g,h,('a.weight','b.weight'))
    assert actual['common_mse_grad_norm']==2
    assert actual['svd_grad_norm']==4
    assert actual['cosine']==-1
    assert 'b/cosine' not in actual


def test_inference_contract_has_20_leads_and_frozen_codec():
    torch.set_num_threads(2)
    codec=Codec('reconstruction').state_dict()
    fit=PositionCorrector(codec,torch.zeros(2),torch.ones(2),torch.tensor(.01))
    x=torch.randn(1,2,20,32,64)
    delta,shallow,deep=fit(x,x,features=True)
    assert delta.shape==x.shape
    assert shallow.shape==deep.shape==(1,20,32,8,16)
    assert all(not p.requires_grad for p in fit.codec.parameters())
    assert moments(x,x,delta,.5).shape==(1,2,20,8)
    without_features=fit(x,x)
    torch.testing.assert_close(delta,without_features,rtol=0,atol=0)


def test_exported_rank_one_modes_recompose_retained_svd():
    z=np.random.default_rng(42).normal(size=(20,32,128))
    result=spectrum(z)
    modes=np.einsum('tij,tj,tjl->til',result['left5'],result['sigma'][:,:5],result['right5'])
    energy=(z**2).sum((1,2))
    residual=((z-modes)**2).sum((1,2))
    np.testing.assert_allclose(1-residual/energy,result['cum_energy'][:,4],rtol=1e-9)
