"""Verify this publication without compiling or running any workload."""
from pathlib import Path
import hashlib,json
P=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 manifest=json.loads((P/'MANIFEST.json').read_text())
 for item in manifest['files']:
  p=P/item['path']
  assert p.is_file() and not p.is_symlink(),item['path']
  assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],item['path']
 actual={str(f.relative_to(P)) for f in P.rglob('*') if f.is_file() and f.name!='MANIFEST.json' and '__pycache__' not in f.parts}
 assert actual=={x['path'] for x in manifest['files']},'Unexpected or missing package files'
 perf=json.loads((P/'performance.json').read_text())
 variants=perf['variants'];assert len(variants)==26
 for v in variants:
  p=P/'versions'/v['variant'];scope=json.loads((p/'验证范围.json').read_text())
  for f,digest in scope['source_hashes'].items():assert sha(p/f)==digest
  for c in v['comparisons']:
   a=c['candidate_cycles'];b=c['baseline_cycles']
   assert abs(c['reduction_percent']-100*(b-a)/b)<1e-10
   assert abs(c['speedup']-b/a)<1e-10
   assert v['ordinary_cycles'][c['case']]==a
 for variant in ['sink_finalstatus']+[v['variant'] for v in variants]:
  d=json.loads((P/'versions'/variant/'验证范围.json').read_text())
  rows=next((d[k] for k in ['runs','large_results','results'] if isinstance(d.get(k),list)),[])
  saved={r['case']:r.get('median_cycles',r.get('cycles')) for r in rows}
  for f in (P/'evidence/measurements'/variant).glob('*.json'):
   r=json.loads(f.read_text());assert r['passed'] and saved[r['case']]==r['median_cycles']
   assert sorted(r['cycles'])[1]==r['median_cycles']
 print(json.dumps({'package_files_verified':len(manifest['files']),'optimization_versions':26,'baseline_versions':1,'archived_runs_rechecked_at_publication':json.loads((P/'evidence/publication_recheck.json').read_text())['checked_runs'],'new_simulations':0},ensure_ascii=False))
if __name__=='__main__':main()
