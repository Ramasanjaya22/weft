#!/usr/bin/env python3
"""Compress existing bc7enc mip-0 4K DDS (direct from source) with zstd19 / Oodle K9 / L9."""
import os, sys, json, subprocess, concurrent.futures as cf
OB="/tmp/oodle-bench/oodlebench"
ENV=dict(os.environ, LD_LIBRARY_PATH=os.path.expanduser("~/.local/lib")+":"+os.environ.get("LD_LIBRARY_PATH",""))
ROOT=os.path.expanduser("~/.cache/weft-bench/eq")
def zstd(p): return len(subprocess.run(["zstd","-19","-T1","-q","-c",p],capture_output=True,check=True).stdout)
def oodle(a,p): return int(subprocess.run([OB,a,"9",p],capture_output=True,check=True,env=ENV,text=True).stdout.split("\t")[2])
assets=["metal_plate_02","bark_willow","green_metal_rust","fabric_pattern_07","cobblestone_floor_08","corrugated_iron"]
res={}
with cf.ThreadPoolExecutor(4) as ex:
    futs={}
    for a in assets:
        for s in ("src_bc1_bc5_bc4_4k","src_bc7_bc5_bc4_4k"):
            d=f"{ROOT}/{a}/{s}/dds"
            for f in sorted(os.listdir(d)):
                p=f"{d}/{f}"
                futs[(a,s,f,"raw")]=os.path.getsize(p)
                futs[(a,s,f,"z19")]=ex.submit(zstd,p)
                futs[(a,s,f,"k9")]=ex.submit(oodle,"kraken",p)
                futs[(a,s,f,"l9")]=ex.submit(oodle,"leviathan",p)
    out={}
    for k,v in futs.items():
        out["|".join(k)]=v if isinstance(v,int) else v.result()
json.dump(out,open(sys.argv[1],"w"),indent=1)
