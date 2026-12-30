import glob
import os

root = os.path.dirname(os.path.abspath(__file__))
for first in sorted(glob.glob(os.path.join(root, "**", "*.part01"), recursive=True)):
    base = first[: -len(".part01")]
    parts = sorted(glob.glob(base + ".part*"))
    out = base + ".restored"
    size = 0
    with open(out, "wb") as w:
        for p in parts:
            with open(p, "rb") as r:
                buf = r.read()
            w.write(buf)
            size += len(buf)
    print("restored:", out, size, "bytes from", len(parts), "parts")
