import importlib.util
spec=importlib.util.spec_from_file_location("b","/home/rama/orca/workspaces/ntc-rs/sc4-encode/tools/bench-ktx2-vs-weft.py"); b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
W="/mnt/karya/@workspace/ntc-rs/target/release/weft"; d="/tmp/bench_corpus_4k/bark_willow/raw"
raw={"base":b.load_raw(f"{d}/diffuse.png","base"),"normal":b.load_raw(f"{d}/nor_gl.png","normal"),"arm":b.load_raw(f"{d}/arm.png","arm"),"displacement":b.load_raw(f"{d}/displacement.png","displacement")}
for n in ["preview","low_it1000","low"]:
    dec,ch=b.decode_weft(W,f"/tmp/sc4/out/bark4k_{n}.tsncx",f"/tmp/sc4/dec/bark4k_{n}",open("/tmp/sc4/dec.log","a"))
    print("bark4k_"+n,{k:round(v,2) for k,v in b.score(raw,dec,["base","arm","normal","displacement"]).items()},flush=True)
