"""Reuse the exact measured bench.py with explicit package/project paths."""
from pathlib import Path
import argparse, datetime, hashlib, json, shutil, sys
PACKAGE=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser(description='Replay an already published Sinkhorn case using the existing WSL toolchain.')
 ap.add_argument('--project-root',type=Path,required=True)
 ap.add_argument('--variant',required=True)
 ap.add_argument('--case',dest='cases',action='append',required=True)
 ap.add_argument('--dry-run',action='store_true',help='Check paths and hashes; do not generate input, compile or simulate.')
 args=ap.parse_args();root=args.project_root.resolve();v=args.variant
 source=PACKAGE/'versions'/v
 if source.parent != PACKAGE/'versions' or not source.is_dir():ap.error('Unknown variant')
 proof=json.loads((source/'验证范围.json').read_text())
 for name,digest in proof['source_hashes'].items():
  if hashlib.sha256((source/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Source hash mismatch: '+name)
 known=json.loads((PACKAGE/'harness/published_cases.json').read_text())
 published=next((proof[k] for k in ['runs','large_results','results'] if isinstance(proof.get(k),list)),[])
 allowed={r['case'] for r in published}
 for case in args.cases:
  if case not in allowed or case not in known:ap.error('Case is outside this version published scope: '+case)
 needed=['work/ame-tuning/build/bin/ame-tuning-translate','work/ame-tuning/build/bin/llc',
         'AME_gen5/build/RISCV/gem5.fast','AME_gen5/example/ame_config.py',
         'AME_gen5/example/common/crt0.S','AME_gen5/example/common/link.ld',
         'AME_gen5/toolchain/install/bin/clang','AME_gen5/toolchain/install/riscv64-unknown-elf/gcc/libgcc.a']
 if any(known[c][-1]=='stress_pool' for c in args.cases):
  needed += ['outputs/Sinkhorn_AME/inputs.f32le','outputs/Sinkhorn_AME/inputs.json']
 missing=[str(root/n) for n in needed if not (root/n).is_file()]
 if missing:raise RuntimeError('Existing toolchain/runtime/data required: '+'; '.join(missing))
 if not (root/'work/ame-validation/math-obj').is_dir():raise RuntimeError('Original math-obj directory required by the archived link recipe')
 if args.dry_run:
  print(json.dumps({'dry_run':True,'variant':v,'cases':args.cases,'source_hashes_match':True,'required_files_present':True,'runs_started':0},ensure_ascii=False))
  return
 # Only an explicit non-dry invocation enters the compilation/simulation path.
 import bench as b
 stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
 stage=root/'work/sinkhorn-repository-replay'/stamp
 stage.mkdir(parents=True,exist_ok=False)
 (stage/'kernels').mkdir()
 for f in source.iterdir():
  if f.is_file() and (f.name.startswith(v+'.')):shutil.copyfile(f,stage/'kernels'/f.name)
 b.ROOT=root;b.W=stage;b.HERE=PACKAGE/'harness'
 b.OUT=root/'outputs/Sinkhorn_repository_replay'/stamp
 b.BASE=root/'work/ame-tuning';b.SIM=root/'AME_gen5';b.RT=b.SIM/'example/common';b.TC=b.SIM/'toolchain/install'
 b.REF=PACKAGE/'reference'
 b.CASES.update({c:tuple(x) for c,x in known.items()})
 b.torch.set_num_threads(1)
 for case in args.cases:b.measure(v,case)
 print('Results:',b.OUT)
if __name__=='__main__':main()
