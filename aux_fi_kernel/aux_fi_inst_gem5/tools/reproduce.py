#!/usr/bin/env python3
"""Re-run one frozen variant using the current direct-guards-v5 benchmark."""
from pathlib import Path
import argparse,json,runpy,shutil,hashlib
A=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('version',help='r3/aux_codex32_tuasm')
 p.add_argument('cases',nargs='+')
 p.add_argument('--project-root',type=Path,required=True)
 p.add_argument('--out',type=Path,required=True)
 a=p.parse_args();root=a.project_root.resolve();out=a.out.resolve()
 if not out.is_relative_to(root):p.error('--out must be inside --project-root')
 srcdir=(A/'versions'/a.version).resolve()
 if not srcdir.is_relative_to(A/'versions') or not (srcdir/'manifest.json').is_file():p.error('unknown version')
 v=json.loads((srcdir/'manifest.json').read_text())['variant']
 if srcdir.parent.name!='r3':p.error('r1/r2 are compile-only archives; remeasurement requires their historical harness and scratch contract')
 registry=json.loads((A/'evidence/cases_round3.json').read_text())
 for c in a.cases:
  if c not in registry or not registry[c]['generic_generator']:p.error('case requires a custom fixture; see evidence/cases_round3.json: '+c)
  cfg=registry[c]['config'];_,n,k,e,q,_,_=cfg
  if v=='aux_codex_glm_e4_pop64' and (e>4 or n*k>2147483647):p.error('GLM specialization requires E<=4 and routes<=INT32_MAX')
  if e>1025 or n*k>2147483647:p.error('outside the archived experimental domain')
 stage=out/'work';kernels=stage/'kernels';here=stage/'bench'
 kernels.mkdir(parents=True,exist_ok=True);here.mkdir(parents=True,exist_ok=True)
 for x in srcdir.iterdir():
  if x.name.startswith(v+'.'):shutil.copy2(x,kernels/x.name)
 for name in ['guest.c','runtime_direct.c','embed.S']:shutil.copy2(A/'shared'/name,here/name)
 shutil.copytree(A/'shared/rvv-include',here/'rvv-include',dirs_exist_ok=True)
 ns=runpy.run_path(str(A/'shared/bench_round3.py'))
 g=ns['measure'].__globals__
 g.update(HERE=here,W=stage,ROOT=root,OUT=out/'results',BASE=root/'work/ame-tuning',
          SIM=root/'AME_gen5',RT=root/'AME_gen5/example/common',TC=root/'AME_gen5/toolchain/install',
          REF=A/'reference')
 for c in a.cases:
  m=registry[c];g['CASES'][c]=tuple(m['config']);g['CASE_SEEDS'][c]=m['seed']
  d=g['data'](c)
  for name,key in [('input.bin','input_sha256'),('gold.f32','gold_sha256')]:
   h=hashlib.sha256((d/name).read_bytes()).hexdigest()
   if h!=m[key]:raise RuntimeError('Generated data differs from archived input/reference: '+c+' '+name)
  g['measure'](v,c)
  result=sorted((g['OUT']/'runs'/v/c).glob('*/result.json'))[-1]
  j=json.loads(result.read_text())
  if not j.get('passed'):raise RuntimeError(str(result))
  print(json.dumps({'case':c,'passed':True,'median_cycles':j['median_cycles'],'result':str(result)}))
if __name__=='__main__':main()
