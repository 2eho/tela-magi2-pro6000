#!/usr/bin/env python3
"""Dev-only bounded metadata/tile fetch, never downloads a complete weight shard.
The C++ runtime does not depend on this script. Model terms apply to the tile.
"""
import argparse
import json
import math
import pathlib
import struct
import urllib.request

MAX_HEADER = 1_000_000
BASE = "https://huggingface.co/sand-ai/MAGI-2/resolve/main/"
QUANT = "https://huggingface.co/mesmertech/MAGI-2-NVFP4/resolve/main/"
SHARD = "model-00004-of-00041.safetensors"


def read_bounded(url, maximum):
    with urllib.request.urlopen(url, timeout=30) as response:
        data = response.read(maximum + 1)
    if len(data) > maximum:
        raise RuntimeError("metadata exceeded permitted bytes")
    return data


def read_range(url, first, last):
    count = last - first + 1
    if not 0 < count <= MAX_HEADER:
        raise RuntimeError("refusing large or invalid byte range")
    request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"})
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {first}-{last}/"):
            raise RuntimeError("server did not honor bounded Range, refusing full shard")
        data = response.read(count)
    if len(data) != count:
        raise RuntimeError("short range")
    return data


def load_header(url):
    size = struct.unpack("<Q", read_range(url, 0, 7))[0]
    if not 0 < size <= MAX_HEADER:
        raise RuntimeError("header too large")
    return size, json.loads(read_range(url, 8, 7 + size))


def e4(v):
    exponent, mantissa = (v >> 3) & 15, v & 7
    if v & 128 or v == 127:
        raise ValueError("invalid positive E4M3 block scale")
    return mantissa / 512 if exponent == 0 else math.ldexp(1 + mantissa / 8, exponent - 7)


def e2(v):
    return (-1 if v & 8 else 1) * (0, .5, 1, 1.5, 2, 3, 4, 6)[v & 7]


def fixture(url, header_size, header):
    prefix = "block.layers.2.mlp.moe_mlp.W_gate_up."
    def read_prefix(name, count):
        a, b = header[prefix+name]["data_offsets"]
        if count > b-a:
            raise RuntimeError("tensor shorter than requested tile")
        return read_range(url, 8+header_size+a, 8+header_size+a+count-1)
    if json.loads(read_prefix("comfy_quant", 40)) != {"format":"nvfp4", "num_experts":4096}:
        raise RuntimeError("unexpected quant metadata, revalidate layout")
    r, c = 128, 512
    codes = read_prefix("weight", r*c//2)
    scales = read_prefix("weight_scale", r*c//16)
    global_bytes = read_prefix("weight_scale_2", 4)
    global_scale = struct.unpack("<f",global_bytes)[0]
    blocks = c//16
    logical = [None]*(r*blocks)
    pos = 0
    # Independent loop ordering: unpack source's tile traversal into logical indices.
    for rt in range(r//128):
        for ct in range(blocks//4):
            for x in range(32):
                for y in range(4):
                    for z in range(4):
                        logical[(rt*128+y*32+x)*blocks+ct*4+z] = e4(scales[pos])
                        pos += 1
    values = []
    for i in range(r):
        for j in range(c):
            q = codes[i*c//2+j//2]
            values.append(e2(q >> 4 if j%2 == 0 else q&15)*logical[i*blocks+j//16]*global_scale)
    return codes+scales+global_bytes+struct.pack(f"<{len(values)}f",*values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--tile", action="store_true", help="also fetch a tiny real expert test tile (model license applies)")
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for root, tag in ((BASE,"base"), (QUANT,"nvfp4")):
        data = read_bounded(root+"model.safetensors.index.json", MAX_HEADER)
        (a.output / f"{tag}-index.json").write_bytes(data)
        n, header = load_header(root+SHARD)
        (a.output / f"{tag}-layer2-header.json").write_text(json.dumps(header,indent=2))
        if tag == "nvfp4" and a.tile:
            payload=fixture(root+SHARD,n,header)
            (a.output / "real-expert-tile.bin").write_bytes(payload)
    print("Fetched checkpoint indexes and bounded layer-2 header ranges; no full weights downloaded.")

if __name__=="__main__":
    main()
