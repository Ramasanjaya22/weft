import sys, os, json, importlib.util
spec=importlib.util.spec_from_file_location("b","/home/rama/orca/workspaces/ntc-rs/sc5-oodle/tools/bench-ktx2-vs-weft.py")
b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
W="/mnt/karya/@workspace/ntc-rs/target/release/weft"
asset,bundle,tag=sys.argv[1:4]
corpus=f"/tmp/bench_corpus_4k/{asset}"
j=json.load(open("/home/rama/orca/workspaces/ntc-rs/sc5-oodle/docs/perf/ktx2-bc7-vs-weft.json"))
present=j["assets"][asset]["maps"]
raw={m:b.load_raw(os.path.join(corpus,"raw",b.RAW_NAMES[m]),m) for m in present}
dec,ch=b.decode_weft(W,bundle,f"/tmp/sc5/decoded/{asset}_{tag}",None)
q=b.score(raw,dec,present)
print(json.dumps({"asset":asset,"tag":tag,"quality":q}))
