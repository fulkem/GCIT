"""Read-only stream verification of all original evaluator files in a private tar.gz."""
import argparse, csv, hashlib, tarfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("manifest",type=Path)
    a=p.parse_args()
    with a.manifest.open(newline="") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    expected={r["file"]:r for r in rows}
    if len(expected)!=110 or len(rows)!=110:
        raise ValueError("expected 110 unique original evaluator files")
    seen=set()
    with tarfile.open(a.archive,"r|gz") as tf:
        for member in tf:
            name=member.name.removeprefix("./")
            if name not in expected: continue
            if name in seen or not member.isfile():
                raise ValueError(f"duplicate or nonregular member: {name}")
            r=expected[name]
            if member.size!=int(r["bytes"]):
                raise ValueError(f"size mismatch: {name}")
            h=hashlib.sha256()
            with tf.extractfile(member) as f:
                for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
            if h.hexdigest()!=r["sha256"]:
                raise ValueError(f"hash mismatch: {name}")
            seen.add(name)
    if seen!=set(expected):
        raise ValueError(f"missing files: {sorted(set(expected)-seen)}")
    print("PRIVATE_EVALUATION_PASS",len(seen),"original files; includes six timing tables")
if __name__=="__main__": main()
