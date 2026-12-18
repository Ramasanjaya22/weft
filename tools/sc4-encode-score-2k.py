import sys, json, importlib.util, os, time
spec=importlib.util.spec_from_file_location("b","/home/rama/orca/workspaces/ntc-rs/sc4-encode/tools/bench-ktx2-vs-weft.py"); b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
b.SIZES=(2048,2048)
W="/mnt/karya/@workspace/ntc-rs/target/release/weft"
res={}
def rawmaps(d):
    return {"base":b.load_raw(f"{d}/diffuse.png","base"),"normal":b.load_raw(f"{d}/nor_gl.png","normal"),"arm":b.load_raw(f"{d}/arm.png","arm"),"displacement":b.load_raw(f"{d}/displacement.png","displacement")}
for mat,names in [("bark2k",["preview","low_it1000","low_it3000","low","medium"]),("metal2k",["preview","low"])]:
    raw=rawmaps(f"/tmp/sc4/{mat}")
    for n in names:
        key=f"{mat}_{n}"; t=time.time()
        dec,ch=b.decode_weft(W,f"/tmp/sc4/out/{key}.tsncx",f"/tmp/sc4/dec/{key}",open("/tmp/sc4/dec.log","a"))
        s=b.score(raw,dec,["base","arm","normal","displacement"])
        res[key]=s; print(key,{k:round(v,2) for k,v in s.items()},flush=True)
json.dump(res,open("/tmp/sc4/quality.json","w"),indent=1)
