"""Rebuild in a fresh directory, then compare with the bundled tables."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def call(cwd,script,*args):
    subprocess.run([sys.executable,"-B",str(ROOT/script),*map(str,args)],cwd=cwd,check=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--work",type=Path,help="fresh output directory, enables full retraining")
    args=ap.parse_args()
    call(ROOT,"training_check.py")
    if args.work is None:
        call(ROOT,"audit.py")
        return
    dst=args.work.resolve()
    dst.mkdir(parents=True,exist_ok=True)
    if any(dst.iterdir()):
        raise SystemExit("Choose an empty work folder.")
    call(dst,"run.py","--plans")
    call(dst,"run.py","--mixed","--plans")
    call(dst,"summary.py")
    call(dst,"sensitivity.py","--plans",dst/"mixed")
    call(ROOT,"audit.py","--archives",dst/"results",dst/"mixed")
    for sub in ("results","mixed"):
        for p in (ROOT/sub).glob("*.csv"):
            if p.read_bytes()!=(dst/sub/p.name).read_bytes():
                raise RuntimeError(f"reproduction differs: {sub}/{p.name}")
    print("All CSV tables reproduced byte for byte.")


if __name__=="__main__":
    main()
