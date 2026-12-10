import json,glob,os
for f in sorted(glob.glob('*/results_*.json')):
  if 'PARTIAL' in f: continue
  R=json.load(open(f)); w=R.get('wikitext_ppl') or {}
  print(os.path.basename(f), {k.replace('gptq|',''):(v if not isinstance(v,list) else [round(x,1) for x in v][:3]) for k,v in w.items()})
