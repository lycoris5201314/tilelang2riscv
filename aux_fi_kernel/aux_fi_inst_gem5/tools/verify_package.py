#!/usr/bin/env python3
"""Verify frozen source, measurement and comparison consistency; no simulation."""
from pathlib import Path
import hashlib,json,statistics,math
A=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 manifest=json.loads((A/'SHA256.json').read_text())
 for rel,h in manifest.items():assert digest(A/rel)==h,rel
 records={}
 for p in (A/'versions').glob('*/*/manifest.json'):
  m=json.loads(p.read_text());d=p.parent;v=m['variant'];r=m['round']
  assert digest(d/(v+'.mlir'))==m['source_hashes']['mlir_sha256']
  for name,h in m['source_hashes'].items():
   if name!='mlir_sha256':assert digest(d/name)==h,name
  for j in json.loads((d/'measurements.json').read_text()):
   assert j['passed'] and j['full_output_rechecked']
   assert j['source_sha256']==m['source_hashes']['mlir_sha256']
   if 'helper_source_sha256' in j:assert digest(d/(v+'.helper.c'))==j['helper_source_sha256']
   assert len(j['cycles'])==3 and statistics.median(j['cycles'])==j['median_cycles']
   records[j['local_result']]=j
 for c in json.loads((A/'evidence/comparisons.json').read_text()):
  x=records[c['candidate_result']];y=records[c['baseline_result']]
  for k in ['config','input_sha256','reference_sha256','harness_revision','guest_source_sha256','runtime_source_sha256','hardware_fingerprint']:assert x.get(k)==y.get(k),(c['candidate'],k)
  assert x['median_cycles']==c['candidate_median'] and y['median_cycles']==c['baseline_median']
  pct=100*(1-x['median_cycles']/y['median_cycles'])
  assert math.isclose(pct,c['cycle_reduction_percent'],abs_tol=1e-10) and pct>=3
 print('Verified',len(manifest),'files;',len(records),'recorded runs; all comparisons consistent.')
if __name__=='__main__':main()
