# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in sampled reference VAE normalization. CPU remains the default oracle."""
from __future__ import annotations
import math
import os
import torch

def _key(config):
    channels=int(config["latent_channels"])
    values=(config["latents_mean"],config["latents_std"])
    if channels<=0 or any(type(v) not in (list,tuple) or len(v)!=channels for v in values):
        return None
    try:
        if any(type(x) not in (int,float) or not math.isfinite(float(x)) for v in values for x in v):
            return None
    except (OverflowError,ValueError):
        return None
    try:
        if torch.get_default_device().type!="cpu":
            return None
    except (AttributeError,RuntimeError):
        return None
    return (channels,torch.get_default_dtype(),tuple(tuple((type(x),x.hex() if type(x) is float else x) for x in v) for v in values))

def _stats(config):
    channels=int(config["latent_channels"])
    return tuple(torch.tensor(config[k]).view(1,channels,1,1,1) for k in ("latents_mean","latents_std"))

def reference_stats(owner):
    config=owner.config_dict
    if os.environ.get("VLLM_OMNI_H3_VAE_REF_STATS_CACHE")!="1":
        return _stats(config)
    key=_key(config)
    if key is None:
        return _stats(config)
    cached=getattr(owner,"_h3_reference_cpu_stats",None)
    if cached is None or cached[0]!=key:
        cached=(key,_stats(config))
        owner._h3_reference_cpu_stats=cached
    return cached[1]

def prepare_reference_stats(owner):
    if os.environ.get("VLLM_OMNI_H3_VAE_REF_STATS_CACHE")=="1" and not getattr(owner,"decode_only",False):
        if _key(owner.config_dict) is not None:
            reference_stats(owner)

def _device_eligible(owner,latent,mean,std):
    if os.environ.get("VLLM_OMNI_H3_VAE_REF_DEVICE_NORM")!="1":
        return False
    if latent.device.type!="npu" or latent.ndim!=5 or latent.shape[1]!=int(owner.config_dict["latent_channels"]):
        return False
    if mean.dtype!=torch.float32 or std.dtype!=torch.float32 or mean.device.type!="cpu" or std.device.type!="cpu":
        return False
    if _key(owner.config_dict) is None or not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(std).all()) or not bool((std>0).all()):
        return False
    try:
        return not torch.is_autocast_enabled("npu")
    except (TypeError,RuntimeError):
        return False

def normalize_sampled_reference(owner,latent):
    """Return CPU normalized latent. Device transfers of stats are ephemeral."""
    mean,std=reference_stats(owner)
    if _device_eligible(owner,latent,mean,std):
        latent=latent.float()
        return ((latent-mean.to(latent.device))/std.to(latent.device)).cpu()
    return (latent.float().cpu()-mean)/std
