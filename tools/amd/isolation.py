import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "tests" / "nvidia_baseline.json"
GUARDED = [f"csrc/{n}" for n in (
    "engine_iq.cu", "kernels_iq_sm86.cuh", "kernels_iq_w4.cuh", "ggml_iq_common.cuh",
    "ggml_iq_tables.cuh", "ggml_iq_tables_host.hpp", "sampling.cuh", "prefix_cache.cuh",
    "ple_table_iq.hpp", "cpu_moe_iq.hpp", "gguf_trunk.hpp", "model_format_iq.hpp", "engine.cu",
)] + [".github/workflows/ci.yml", ".github/workflows/build-release.yml"]

RAW = {"csrc/engine.cu", ".github/workflows/ci.yml", ".github/workflows/build-release.yml"}
_DIRECTIVE = re.compile(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)")


def strip_amd(text: str) -> str:
    """Drop the Q4_AMD_HIP side of every conditional, keeping the #else body."""
    out = []
    stack = []  # [is_amd_conditional, dropping_body]
    for line in text.replace("\r\n", "\n").splitlines(keepends=True):
        m = _DIRECTIVE.match(line)
        dropped = any(a and d for a, d in stack)
        if not m:
            if not dropped:
                out.append(line)
            continue
        kind, rest = m.groups()
        mentions = "Q4_AMD_HIP" in rest
        if kind in ("if", "elif") and mentions:
            raise ValueError(f"unsupported Q4_AMD_HIP condition: {line.strip()}")
        if kind in ("ifdef", "ifndef", "if"):
            amd = kind in ("ifdef", "ifndef") and rest.strip() == "Q4_AMD_HIP"
            stack.append([amd, kind == "ifdef"])
            if not amd and not dropped:
                out.append(line)
        elif not stack:
            raise ValueError(f"unbalanced #{kind}")
        elif kind == "elif":
            if stack[-1][0]:
                raise ValueError("#elif inside Q4_AMD_HIP block")
            if not dropped:
                out.append(line)
        elif kind == "else":
            if stack[-1][0]:
                stack[-1][1] = not stack[-1][1]
            elif not dropped:
                out.append(line)
        else:
            amd = stack.pop()[0]
            if not amd and not dropped:
                out.append(line)
    if stack:
        raise ValueError("unterminated conditional")
    return "".join(out)


def visible_sha256(path) -> str:
    text = Path(path).read_bytes().decode("utf-8")
    return hashlib.sha256(strip_amd(text).encode("utf-8")).hexdigest()


def guard_sha256(rel, root=ROOT) -> str:
    # files the port must not edit are hashed raw (CRLF folded), so any edit fails the guard
    if rel not in RAW:
        return visible_sha256(Path(root) / rel)
    return hashlib.sha256((Path(root) / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python -m tools.amd.isolation --write")
    BASELINE.write_text(json.dumps({r: guard_sha256(r) for r in GUARDED}, indent=2) + "\n")
