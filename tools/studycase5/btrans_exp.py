#!/usr/bin/env python3
"""Per-file: raw, zstd19, Oodle K9/L9, and external btrans (5 streams per latent) zstd19/K9/L9. Reads .weft, offsets via `weft pack --verbose`."""
import sys, os, re, json, subprocess, tempfile, concurrent.futures as cf
import numpy as np
W=os.environ.get("WEFT_BIN", os.path.join(os.path.dirname(__file__), "..", "..", "target", "release", "weft"))
OB="/tmp/oodle-bench/oodlebench"
ENV=dict(os.environ, LD_LIBRARY_PATH=os.path.expanduser("~/.local/lib")+":"+os.environ.get("LD_LIBRARY_PATH",""))
def zstd(path,lvl=19):
    out=subprocess.run(["zstd",f"-{lvl}","-T1","-q","-c",path],capture_output=True,check=True).stdout
    return len(out)
def oodle(algo,lvl,path):
    r=subprocess.run([OB,algo,str(lvl),path],capture_output=True,check=True,env=ENV,text=True).stdout.split("\t")
    return int(r[2])
def segs(weft):
    o=subprocess.run([W,"pack",weft,"-o","/tmp/sc5/_seg.weftp","--verbose"],capture_output=True,text=True,check=True).stdout
    return [(int(m.group(1)),int(m.group(2))) for m in re.finditer(r"offset\s+(\d+)\s+btrans transform 1 \|\s+(\d+) ->",o)]
def work(weft, tag, td):
    d=open(weft,"rb").read()
    res={"file":weft,"raw":len(d)}
    ss=segs(weft)
    streams=[]  # (latent, comp, path)
    for li,(off,n) in enumerate(ss):
        a=np.frombuffer(d[off:off+n],dtype=np.uint8).reshape(-1,8)
        for ci in range(5):
            if ci<4: s=a[:,ci].tobytes()
            else: s=a[:,4:8].tobytes()  # indices 4 bytes
            p=f"{td}/{tag}_{li}_{ci}.bin"; open(p,"wb").write(s); streams.append((li,ci,p,len(s)))
    # meta (non-btrans bytes)
    mask=np.ones(len(d),bool)
    for off,n in ss: mask[off:off+n]=False
    mp=f"{td}/{tag}_meta.bin"; open(mp,"wb").write(np.frombuffer(d,dtype=np.uint8)[mask].tobytes())
    jobs={}
    with cf.ThreadPoolExecutor(4) as ex:
        jobs["raw_z19"]=ex.submit(zstd,weft)
        jobs["raw_k9"]=ex.submit(oodle,"kraken",9,weft)
        jobs["raw_l9"]=ex.submit(oodle,"leviathan",9,weft)
        jobs["meta_z19"]=ex.submit(zstd,mp)
        sj={}
        for li,ci,p,n in streams:
            sj[(li,ci,"z19")]=ex.submit(zstd,p)
            sj[(li,ci,"k9")]=ex.submit(oodle,"kraken",9,p)
            sj[(li,ci,"l9")]=ex.submit(oodle,"leviathan",9,p)
        for k,v in jobs.items(): res[k]=v.result()
        res["meta_z19"]=res.pop("meta_z19")
        for codec in ("z19","k9","l9"):
            res["bt_"+codec]=sum(sj[(li,ci,codec)].result() for li,ci,p,n in streams)
            for cj,name in enumerate(["c0lo","c0hi","c1lo","c1hi","idx"]):
                res[f"bt_{codec}_{name}"]=sum(sj[(li,ci,codec)].result() for li,ci,p,n in streams if ci==cj)
    for _,_,p,_ in streams: os.unlink(p)
    os.unlink(mp)
    return res
if __name__=="__main__":
    out=sys.argv[1]; files=sys.argv[2:]
    td=tempfile.mkdtemp(dir="/tmp/sc5")
    rs=[]
    for f in files:
        tag=os.path.basename(f).split(".")[0]
        r=work(f,tag,td); print(json.dumps(r),flush=True); rs.append(r)
    json.dump(rs,open(out,"w"),indent=1)
