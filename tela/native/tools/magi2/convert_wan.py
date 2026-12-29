#!/usr/bin/env python3
"""Convert the official Wan2.2 state dictionary to Tela's safetensors input.
Only weights_only loading is used; this script does not download checkpoints.
"""
import argparse
from pathlib import Path
import torch
from safetensors.torch import save_file

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--dtype",choices=("bf16","fp32"),default="bf16")
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    try:
        state=torch.load(a.source,map_location="cpu",weights_only=True,mmap=True)
    except RuntimeError:
        state=torch.load(a.source,map_location="cpu",weights_only=True)
    if not isinstance(state,dict) or not {"encoder.conv1.weight","decoder.conv1.weight","conv1.weight","conv2.weight"} <= state.keys():
        raise ValueError("expected official Wan2.2 full VAE state dict")
    if tuple(state["conv2.weight"].shape)!=(48,48,1,1,1):
        raise ValueError("expected Wan2.2 48-channel checkpoint")
    dtype=torch.bfloat16 if a.dtype=="bf16" else torch.float32
    out={}
    for key,value in state.items():
        if not isinstance(value,torch.Tensor) or not value.is_floating_point():
            raise ValueError("unexpected tensor "+key)
        out[key]=value.detach().to(dtype=dtype).contiguous().clone()
    save_file(out,str(a.output),metadata={"family":"wan2.2","source_format":"official_state_dict"})
if __name__=="__main__": main()
