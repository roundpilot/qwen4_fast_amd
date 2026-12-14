"""Mixed 3-bit track: pick cold expert layers, print the llama-quantize command, verify the output."""
import argparse
import json
import struct
import subprocess
import sys

from tools.amd import gguf_inspect as g

MAGIC = 0x50453451
LAYERS, EXPERTS = 40, 256
IQ3_XXS = 18
KINDS = ("gate", "up", "down")


def read_profile(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) != 4 + 4 * LAYERS * EXPERTS:
        raise ValueError("bad profile size")
    if struct.unpack_from("<I", data)[0] != MAGIC:
        raise ValueError("bad profile magic")
    flat = struct.unpack_from(f"<{LAYERS * EXPERTS}I", data, 4)
    return [list(flat[l * EXPERTS:(l + 1) * EXPERTS]) for l in range(LAYERS)]


def choose_layers(profile, share):
    if not 0 < share <= 0.5:
        raise ValueError("share must be in (0, 0.5]")
    cold = sorted(((c, -(l * EXPERTS + e)) for l, row in enumerate(profile) for e, c in enumerate(row)))
    hits = [0] * LAYERS
    for _, neg in cold[:round(LAYERS * EXPERTS * share)]:
        hits[-neg // EXPERTS] += 1
    return sorted(range(LAYERS), key=lambda l: (hits[l], l), reverse=True)[:round(LAYERS * share)]


def quantize_command(llama_quantize, src, dst, layers, src_is_quantized):
    cmd = [llama_quantize] + (["--allow-requantize"] if src_is_quantized else [])
    for l in layers:
        for k in KINDS:
            cmd += ["--tensor-type", f"blk.{l}.ffn_{k}_exps.weight=iq3_xxs"]
    return cmd + [src, dst, "COPY"]


def verify(src_info, dst_info, layers):
    s = {t["name"]: t for t in src_info["tensors"]}
    d = {t["name"]: t for t in dst_info["tensors"]}
    errs = [f"missing in output: {n}" for n in s if n not in d]
    errs += [f"extra in output: {n}" for n in d if n not in s]
    chosen = {f"blk.{l}.ffn_{k}_exps.weight" for l in layers for k in KINDS}
    errs += [f"requested tensor not in source: {n}" for n in sorted(chosen - s.keys())]
    for n in s.keys() & d.keys():
        if n in chosen:
            if d[n]["type"] != IQ3_XXS:
                errs.append(f"{n}: type {d[n].get('type_name', d[n]['type'])}, expected IQ3_XXS")
            if d[n]["dims"] != s[n]["dims"]:
                errs.append(f"{n}: dims changed from source")
        elif (d[n]["type"], d[n]["dims"]) != (s[n]["type"], s[n]["dims"]):
            errs.append(f"{n}: changed from source")
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--profile", required=True)
    p.add_argument("--share", type=float, required=True)
    p.add_argument("--out", required=True)
    c = sub.add_parser("command")
    c.add_argument("--llama-quantize", required=True)
    for x in (c, sub.add_parser("verify")):
        x.add_argument("--src", required=True)
        x.add_argument("--dst", required=True)
        x.add_argument("--layers", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "plan":
            layers = choose_layers(read_profile(a.profile), a.share)
            with open(a.out, "w") as f:
                json.dump(layers, f)
            print(f"{len(layers)} layers: {layers}")
            return 0
        with open(a.layers) as f:
            layers = json.load(f)
        src = g.read_gguf(a.src)
        if a.cmd == "command":
            quant = any(t["type"] not in (0, 1, 30) for t in src["tensors"] if "_exps." in t["name"])
            argv = quantize_command(a.llama_quantize, a.src, a.dst, layers, quant)
            # list2cmdline quotes for cmd and PowerShell native-exe calls; the JSON line is the exact argv
            print(subprocess.list2cmdline(argv))
            print(json.dumps(argv))
            return 0
        errs = verify(src, g.read_gguf(a.dst), layers)
    except (ValueError, g.GgufError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    print("\n".join(errs) if errs else "OK")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
