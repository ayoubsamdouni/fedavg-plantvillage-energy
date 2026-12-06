"""Download the 8,146 PlantVillage test images (raw/color) from GitHub at a fixed commit and verify every file
against the git blob hash recorded in the local partial clone's tree."""
import concurrent.futures as cf
import hashlib
import os
import subprocess
import sys
import urllib.parse
import urllib.request

PV = "/home/claude/data/pv"
COMMIT = "7f7ecc7"
rel = open(sys.argv[1]).read().split("\n")
# blob ids from the local tree (no blob download needed)
out = subprocess.run(["git", "-C", PV, "ls-tree", "-r", "-z", "HEAD", "raw/color"], capture_output=True, check=True).stdout
blob = {}
for rec in out.split(b"\0"):
    if not rec:
        continue
    meta, path = rec.split(b"\t", 1)
    blob[path.decode()] = meta.split()[2].decode()


def git_sha(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def get(r):
    p = "raw/color/" + r
    dst = os.path.join(PV, p)
    if os.path.exists(dst):
        data = open(dst, "rb").read()
        if git_sha(data) == blob[p]:
            return "ok"
    url = f"https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/{COMMIT}/" + urllib.parse.quote(p)
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(url, timeout=60).read()
            if git_sha(data) != blob[p]:
                raise ValueError("hash mismatch")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "wb").write(data)
            return "dl"
        except Exception as e:  # noqa: BLE001
            err = e
    return f"FAIL {p} {err}"


res = {"ok": 0, "dl": 0}
fails = []
with cf.ThreadPoolExecutor(24) as ex:
    for i, r in enumerate(ex.map(get, rel)):
        if r in res:
            res[r] += 1
        else:
            fails.append(r)
        if (i + 1) % 1000 == 0:
            print(i + 1, res, len(fails), flush=True)
print("done", res, "failed:", len(fails))
for f in fails[:20]:
    print(f)
