"""GGUF header inspector and PLE type check; never reads tensor data except for sha256."""
import argparse
import hashlib
import json
import math
import os
import struct
import sys

# GGML type number -> (name, elements per block, bytes per block)
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
}
PLE_OK = {20, 8, 30}
MAX_DEPTH = 8
PLE_NAME = "per_layer_token_embd.weight"
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class GgufError(Exception):
    pass


def _read(f, n):
    b = f.read(n)
    if len(b) != n:
        raise GgufError("truncated header")
    return b


def _u32(f):
    return struct.unpack("<I", _read(f, 4))[0]


def _u64(f):
    return struct.unpack("<Q", _read(f, 8))[0]


def _str(f, size):
    n = _u64(f)
    if f.tell() + n > size:
        raise GgufError("truncated header")
    return _read(f, n).decode("utf-8", "replace")


def _seek(f, n, size):
    if f.tell() + n > size:
        raise GgufError("truncated header")
    f.seek(n, 1)


def _skip(f, t, size, depth=0):
    if depth > MAX_DEPTH:
        raise GgufError(f"array nesting depth exceeds {MAX_DEPTH}")
    if t == 8:
        _seek(f, _u64(f), size)
    elif t == 9:
        et, n = _u32(f), _u64(f)
        if et in _SCALARS:
            _seek(f, n * struct.calcsize(_SCALARS[et]), size)
        else:
            for _ in range(n):
                _skip(f, et, size, depth + 1)
    elif t in _SCALARS:
        _seek(f, struct.calcsize(_SCALARS[t]), size)
    else:
        raise GgufError(f"unknown kv type {t}")


def _nbytes(type_id, dims):
    if type_id not in TYPES:
        return 0
    _, blck, size = TYPES[type_id]
    return math.ceil(math.prod(dims) / blck) * size


def read_gguf(path):
    fsize = os.path.getsize(path)
    with open(path, "rb") as f:
        if _read(f, 4) != b"GGUF":
            raise GgufError("bad magic")
        version = _u32(f)
        if version not in (2, 3):
            raise GgufError(f"unsupported GGUF version {version}")
        n_tensors, n_kv = _u64(f), _u64(f)
        kv = {}
        for _ in range(n_kv):
            key, t = _str(f, fsize), _u32(f)
            if t == 8:
                kv[key] = _str(f, fsize)
            elif t in _SCALARS:
                fmt = _SCALARS[t]
                kv[key] = struct.unpack(fmt, _read(f, struct.calcsize(fmt)))[0]
            else:
                _skip(f, t, fsize)
        tensors = []
        for _ in range(n_tensors):
            name = _str(f, fsize)
            dims = [_u64(f) for _ in range(_u32(f))]
            type_id, offset = _u32(f), _u64(f)
            tensors.append({"name": name, "type": type_id,
                            "type_name": TYPES.get(type_id, (f"type_{type_id}",))[0],
                            "dims": dims, "offset": offset})
        alignment = kv.get("general.alignment", 32)
        if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment <= 0 or alignment & (alignment - 1):
            raise GgufError(f"invalid general.alignment {alignment}")
        data_start = -(-f.tell() // alignment) * alignment
    shards = kv.get("split.count", 1)
    if not isinstance(shards, int) or isinstance(shards, bool):
        raise GgufError(f"invalid split.count {shards!r}")
    if shards > 1:
        raise GgufError(f"split GGUF: {shards} shards")
    for t in tensors:
        if data_start + t["offset"] + _nbytes(t["type"], t["dims"]) > fsize:
            raise GgufError(f"tensor past end of file: {t['name']}")
    return {"version": version, "alignment": alignment, "kv": kv, "tensors": tensors, "data_start": data_start}


def check_ple(info):
    t = info["tensors"][0] if info["tensors"] else None
    res = {"status": "unsupported", "type_name": None, "rows": None, "row_bytes": None, "errors": []}
    if t is None or t["name"] != PLE_NAME:
        res["errors"].append(f"first tensor is {t['name'] if t else 'missing'}, expected {PLE_NAME}")
        return res
    if not t["dims"]:
        res["errors"].append("PLE tensor has no dims")
        return res
    res["type_name"] = t["type_name"]
    if t["dims"][0] != 128:
        res["errors"].append(f"dims[0] is {t['dims'][0]}, expected 128")
    res["rows"] = math.prod(t["dims"][1:])
    res["row_bytes"] = _nbytes(t["type"], t["dims"][:1])
    if t["type"] not in PLE_OK and t["type"] != 2:
        res["errors"].append(f"unsupported PLE type {t['type_name']}")
    if not res["errors"]:
        res["status"] = "needs_q4_0" if t["type"] == 2 else "ok"
    return res


def expert_types(info):
    by = {t["name"]: t["type"] for t in info["tensors"]}
    out = {}
    for name in by:
        if name.startswith("blk.") and name.endswith(".ffn_gate_exps.weight"):
            n = int(name.split(".")[1])
            out[n] = tuple(by.get(f"blk.{n}.ffn_{k}_exps.weight") for k in ("gate", "up", "down"))
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ple", action="store_true")
    a = ap.parse_args(argv)
    try:
        info = read_gguf(a.file)
    except (GgufError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    if a.ple:
        info["ple"] = check_ple(info)
    with open(a.out, "w") as f:
        json.dump(info, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
