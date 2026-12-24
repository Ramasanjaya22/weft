"""Score the studycase 4 bundles (2k) against their source maps. Run timing_2k.sh first."""
import json, importlib.util, os, time
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),"..",".."))
W=os.environ.get("WEFT_BIN",os.path.join(ROOT,"target/release/weft"))
S=os.environ.get("SC4_DIR","/tmp/sc4")
spec=importlib.util.spec_from_file_location("b",os.path.join(ROOT,"tools/bench-ktx2-vs-weft.py")); b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
b.SIZES=(2048,2048)
res={}
def rawmaps(d):
    return {"base":b.load_raw(f"{d}/diffuse.png","base"),"normal":b.load_raw(f"{d}/nor_gl.png","normal"),"arm":b.load_raw(f"{d}/arm.png","arm"),"displacement":b.load_raw(f"{d}/displacement.png","displacement")}
for mat,names in [("bark2k",["preview","low_it1000","low_it3000","low","medium"]),("metal2k",["preview","low"])]:
    raw=rawmaps(f"{S}/{mat}")
    for n in names:
        key=f"{mat}_{n}"; t=time.time()
        dec,ch=b.decode_weft(W,f"{S}/out/{key}.tsncx",f"{S}/dec/{key}",open(f"{S}/dec.log","a"))
        s=b.score(raw,dec,["base","arm","normal","displacement"])
        res[key]=s; print(key,{k:round(v,2) for k,v in s.items()},flush=True)
json.dump(res,open(f"{S}/quality.json","w"),indent=1)
