import sys, os, json, importlib.util
REPO=os.path.abspath(os.path.join(os.path.dirname(__file__),"..",".."))
spec=importlib.util.spec_from_file_location("b",os.path.join(REPO,"tools","bench-ktx2-vs-weft.py"))
b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
W=os.environ.get("WEFT_BIN", os.path.join(os.path.dirname(__file__), "..", "..", "target", "release", "weft"))
asset,bundle,tag=sys.argv[1:4]
corpus=f"/tmp/bench_corpus_4k/{asset}"
j=json.load(open(os.path.join(REPO,"docs","perf","ktx2-bc7-vs-weft.json")))
present=j["assets"][asset]["maps"]
raw={m:b.load_raw(os.path.join(corpus,"raw",b.RAW_NAMES[m]),m) for m in present}
dec,ch=b.decode_weft(W,bundle,os.path.join(os.environ.get("SC5_DECODE_DIR","/tmp/sc5/decoded"),f"{asset}_{tag}"),None)
q=b.score(raw,dec,present)
print(json.dumps({"asset":asset,"tag":tag,"quality":q}))
