# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Conservative single-rank request-local video refiner reuse candidate."""
from __future__ import annotations
import torch

def _single_rank(model):
    parallel=getattr(model,"parallel_config",None)
    if parallel is None or getattr(parallel,"use_hsdp",False):
        return False
    sizes=("tensor_parallel_size","sequence_parallel_size","pipeline_parallel_size","data_parallel_size","cfg_parallel_size","ulysses_degree","ring_degree","allgather_degree")
    if any(getattr(parallel,name,None) not in (1,None) for name in sizes):
        return False
    if getattr(parallel,"tensor_parallel_size",None)!=1 or getattr(parallel,"sequence_parallel_size",None)!=1:
        return False
    return not torch.distributed.is_initialized() or torch.distributed.get_world_size()==1

def _static_model(model):
    config=getattr(model,"od_config",None)
    if config is None or not getattr(config,"enforce_eager",False) or getattr(model,"training",True):
        return False
    if getattr(config,"quantization_config",None) is not None or getattr(config,"lora_path",None):
        return False
    if getattr(config,"cache_backend",None) not in (None,"none") or getattr(config,"kv_offload_config",None) or getattr(config,"kv_isolate",False) or getattr(config,"diffusion_offload_config",None) or getattr(config,"diffusion_kv_cache_dtype",None) not in (None,"auto","float","bf16"):
        return False
    if getattr(model,"_hook_registry",None) is not None or getattr(model,"_attention_strategy_runner",None) is not None:
        return False
    if getattr(model,"vdn_config",None) is not None or getattr(model,"_serialized_weight_map",None) or getattr(model,"_serialized_mxfp4",False):
        return False
    if not _single_rank(model):
        return False
    if not torch.is_inference_mode_enabled() or torch.is_grad_enabled():
        return False
    for module in model.modules():
        name=type(module).__name__.lower()
        package=type(module).__module__.lower()
        if "lora" in name or "peft" in package or getattr(module,"active_adapters",None) or getattr(module,"lora_A",None):
            return False
        if getattr(module,"_forward_hooks",None) or getattr(module,"_forward_pre_hooks",None):
            return False
    for block in model.token_refiner.blocks:
        attention=block.attn.attention
        if getattr(attention,"_schedule_candidates",None) or getattr(attention,"_has_custom_attention",False):
            return False
        if getattr(attention,"attn_backend",None) is None or attention.attn_backend.get_name()!="FLASH_ATTN":
            return False
        if getattr(attention,"use_ring",False) or getattr(block.attn,"to_gate_compress",None) is not None:
            return False
    return True

def _signature(model):
    result=[]
    for module in (model.condition_proj,model.token_refiner):
        for p in module.parameters():
            if p.dtype not in (torch.bfloat16,torch.float32) or p.device.type not in ("npu","cuda"):
                return None
            try:
                result.append((id(p),p._version,p.data_ptr(),p.shape,p.dtype,p.device))
            except RuntimeError:
                return None
        for b in module.buffers():
            # Buffers may change independently of trainable weights.
            try:
                result.append((id(b),b._version,b.data_ptr(),b.shape,b.dtype,b.device))
            except RuntimeError:
                return None
    return tuple(result) if result else None

class VideoRefinedText:
    def __init__(self):
        self.clear()
    def clear(self):
        self.rows=None; self.signature=None; self.inputs=None
    def prepare(self,model,text,cu,max_seqlen,positions,num_requests,attention_layout):
        if num_requests!=1 or attention_layout is not None or text.dtype!=torch.bfloat16 or text.device.type not in ("npu","cuda"):
            self.clear();return False
        try:
            if torch.is_autocast_enabled(text.device.type) or torch.compiler.is_compiling() or not _static_model(model):
                self.clear();return False
            signature=_signature(model)
            if signature is None:
                self.clear();return False
            items=(text,cu,positions)
            key=(id(model),signature,max_seqlen,tuple((x.shape,x.dtype,x.device) for x in items))
            if self.signature!=key or self.inputs is None or not all(torch.equal(a,b) for a,b in zip(items,self.inputs)):
                self.clear()
                self.signature=key; self.inputs=tuple(x.detach().clone() for x in items)
            return True
        except (AttributeError,TypeError,RuntimeError):
            self.clear();return False

def make_video_refined_text(model,branch,base,reference_state,reference_isolation):
    config=getattr(model,"od_config",None)
    extra=getattr(config,"additional_config",None) or {}
    enabled=extra.get("minimax_h3_video_reuse_refined_text",False)
    if not isinstance(enabled,bool):
        raise ValueError("minimax_h3_video_reuse_refined_text must be a boolean")
    kwargs=branch.static_kwargs
    if not enabled or base is not None or reference_state is not None or reference_isolation is not None or kwargs.get("control_rows") is not None:
        return None
    return VideoRefinedText()
