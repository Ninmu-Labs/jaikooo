#!/usr/bin/env python3
"""
Pack & ultra-compress jaikooo embedded assets (3 gfx1151 HSACOs + Web UI)
into a single Zstd-compressed bundle for C23 #embed.
"""
import struct
import subprocess
import sys

def main():
    if len(sys.argv) != 6:
        print(f"Usage: {sys.argv[0]} <phase0.hsaco> <gemv.hsaco> <ops.hsaco> <index.html> <out.zst>", file=sys.stderr)
        sys.exit(1)

    paths = sys.argv[1:5]
    out_path = sys.argv[5]
    blobs = []
    for p in paths:
        b = open(p, "rb").read()
        if p.endswith(".html"):
            import re
            s = b.decode("utf-8")
            s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
            s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
            s = re.sub(r"<style>(.*?)</style>", lambda m: "<style>" + re.sub(r"\s*([{:;,}])\s*", r"\1", re.sub(r"\s+", " ", m.group(1))) + "</style>", s, flags=re.S)
            s = "\n".join(ln.strip() for ln in s.splitlines() if ln.strip() and not ln.strip().startswith("//"))
            b = s.encode("utf-8")
        blobs.append(b)

    # Simple 16-byte header (4 x u32 uncompressed lengths) + concatenated payloads
    raw = struct.pack("<4I", *[len(b) for b in blobs]) + b"".join(blobs)

    res = subprocess.run(
        ["zstd", "-22", "--ultra", f"--stream-size={len(raw)}", "-q", "-c", "-"],
        input=raw,
        capture_output=True,
        check=True,
    )
    with open(out_path, "wb") as f:
        f.write(res.stdout)

    print(f"[pack_assets] {len(raw):,} B -> {len(res.stdout):,} B ({100.0 * len(res.stdout) / len(raw):.1f}% via zstd -19)")

if __name__ == "__main__":
    main()
