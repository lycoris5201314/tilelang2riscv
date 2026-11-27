#!/usr/bin/env python3
"""Compile a frozen source package with the already installed AME toolchain."""
from pathlib import Path
import argparse,json,subprocess
A=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('version',help='e.g. r3/aux_codex32_tuasm')
 p.add_argument('--project-root',type=Path,required=True)
 p.add_argument('--out',type=Path,required=True)
 a=p.parse_args();root=a.project_root.resolve();out=a.out.resolve()
 if not out.is_relative_to(root):p.error('--out must be inside --project-root')
 srcdir=(A/'versions'/a.version).resolve()
 if not srcdir.is_relative_to(A/'versions') or not (srcdir/'manifest.json').is_file():p.error('unknown version')
 v=json.loads((srcdir/'manifest.json').read_text())['variant']
 out.mkdir(parents=True,exist_ok=True);base=root/'work/ame-tuning/build/bin'
 commands=[]
 def run(argv,stdout=None):
  commands.append(list(map(str,argv)))
  (out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
  with (out/'compile.log').open('ab') as log:
   subprocess.run(argv,check=True,stdout=stdout or log,stderr=log,cwd=out)
 with (out/'kernel.ll').open('wb') as f:run([base/'ame-tuning-translate',srcdir/(v+'.mlir')],f)
 opt=srcdir/(v+'.opt.json')
 if opt.exists():
  (out/'kernel.raw.ll').write_bytes((out/'kernel.ll').read_bytes())
  run([base/'opt','-mtriple=riscv64','-mattr=+m,+a,+f,+d,+c,+xame,+xame-gem5',*json.loads(opt.read_text()),'-S',out/'kernel.raw.ll','-o',out/'kernel.ll'])
 flags=['-mtriple=riscv64','-mattr=+m,+a,+f,+d,+c,+xame,+xame-gem5','-target-abi=lp64d','-code-model=medium','-verify-machineinstrs']
 fp=srcdir/(v+'.flags.json')
 if fp.exists():flags+=json.loads(fp.read_text())
 for kind,ext in [('asm','s'),('obj','o')]:run([base/'llc',*flags,'-filetype='+kind,out/'kernel.ll','-o',out/('kernel.'+ext)])
 helper=srcdir/(v+'.helper.c')
 if helper.exists():
  hf=['-I'+str(A/'shared/rvv-include'),'-target','riscv64-unknown-elf','-march=rv64gcv_xxiangshanztt','-mabi=lp64d','-mcmodel=medany','-O2','-ffreestanding','-fno-builtin','-fno-vectorize','-fno-slp-vectorize']
  fp=srcdir/(v+'.helper.flags.json')
  if fp.exists():hf+=json.loads(fp.read_text())
  for mode,ext in [('-S','s'),('-c','o')]:run([root/'AME_gen5/toolchain/install/bin/clang',*hf,mode,helper,'-o',out/('helper.'+ext)])
 print('Compiled:',a.version,'->',out)
if __name__=='__main__':main()
