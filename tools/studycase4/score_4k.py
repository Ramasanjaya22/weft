"""Score the studycase 4 bundles (4k) against their source maps. Run timing_4k.sh first."""
import importlib.util, os
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),"..",".."))
W=os.environ.get("WEFT_BIN",os.path.join(ROOT,"target/release/weft"))
S=os.environ.get("SC4_DIR","/tmp/sc4")
C=os.environ.get("SC4_CORPUS","/tmp/bench_corpus_4k")
spec=importlib.util.spec_from_file_location("b",os.path.join(ROOT,"tools/bench-ktx2-vs-weft.py")); b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
d=os.path.join(C,"bark_willow/raw")
raw={"base":b.load_raw(f"{d}/diffuse.png","base"),"normal":b.load_raw(f"{d}/nor_gl.png","normal"),"arm":b.load_raw(f"{d}/arm.png","arm"),"displacement":b.load_raw(f"{d}/displacement.png","displacement")}
for n in ["preview","low_it1000","low"]:
    dec,ch=b.decode_weft(W,f"{S}/out/bark4k_{n}.tsncx",f"{S}/dec/bark4k_{n}",open(f"{S}/dec.log","a"))
    print("bark4k_"+n,{k:round(v,2) for k,v in b.score(raw,dec,["base","arm","normal","displacement"]).items()},flush=True)
