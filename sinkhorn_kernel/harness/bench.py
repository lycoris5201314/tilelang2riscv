"""Build and measure one implementation against the original CPU reference.

Run with .venv-cpu/bin/python -B bench.py VARIANT CASE [CASE ...].
Variants and raw measurements are append-only at the level of run directories.
"""
from pathlib import Path
import argparse, hashlib, json, os, runpy, shutil, statistics, struct, subprocess, time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
W=HERE.parent
ROOT=W.parents[1]
OUT=ROOT/'outputs/Sinkhorn_tuning'
BASE=ROOT/'work/ame-tuning'
SIM=ROOT/'AME_gen5'
RT=SIM/'example/common'
TC=SIM/'toolchain/install'
REF=ROOT/'tilelang-riscv/3rdparty/TileKernels/tile_kernels/torch'
CASES={'s_scale64k': ('sink', 65536, 0, 0, 0, 20, 'mixed'), 's_scale16k': ('sink', 16384, 0, 0, 0, 20, 'mixed'), 's_empty': ('sink', 0, 0, 0, 0, 3, 'mixed'), 's_tiny': ('sink', 8, 0, 0, 0, 3, 'mixed'), 's_mid': ('sink', 128, 0, 0, 0, 3, 'mixed'), 's_r1': ('sink', 1024, 0, 0, 0, 1, 'mixed'), 's_r10': ('sink', 1024, 0, 0, 0, 10, 'mixed'), 's_large': ('sink', 4096, 0, 0, 0, 20, 'mixed'), 's_check2': ('sink', 7, 0, 0, 0, 2, 'mixed'), 's_check4': ('sink', 7, 0, 0, 0, 4, 'mixed'), 's_check5': ('sink', 7, 0, 0, 0, 5, 'mixed'), 's_check8': ('sink', 7, 0, 0, 0, 8, 'mixed'), 's_check9': ('sink', 7, 0, 0, 0, 9, 'mixed'), 's_check16': ('sink', 7, 0, 0, 0, 16, 'mixed'), 's_check17': ('sink', 7, 0, 0, 0, 17, 'mixed'), 's_prod': ('sink', 1024, 0, 0, 0, 20, 'mixed')}
CASES.update({
 's_tail20':('sink',17,0,0,0,20,'mixed'),
 's_batch3':('sink',4096,0,0,0,3,'mixed'),
 's_profile20':('sink',256,0,0,0,20,'mixed'),
})
CASES.update({
 's_scale16k3':('sink',16384,0,0,0,3,'mixed'),
 's_scale64k3':('sink',65536,0,0,0,3,'mixed'),
 's_batch3_s2':('sink',4096,0,0,0,3,'mixed'),
 's_large_s2':('sink',4096,0,0,0,20,'mixed'),
})
CASES.update({
 's_one3':('sink',1,0,0,0,3,'mixed'),
 's_one20':('sink',1,0,0,0,20,'mixed'),
 's_two20':('sink',2,0,0,0,20,'mixed'),
 's_three20':('sink',3,0,0,0,20,'mixed'),
})
CASES['s_scale64kodd']=('sink',65537,0,0,0,20,'mixed')
CASES['s_four20']=('sink',4,0,0,0,20,'mixed')
CASES['s_five20']=('sink',5,0,0,0,20,'mixed')
CASES['s_nine20']=('sink',9,0,0,0,20,'mixed')
CASES['s_ten20']=('sink',10,0,0,0,20,'mixed')
CASES['s_fifteen20']=('sink',15,0,0,0,20,'mixed')
CASES.update({
 's_stress256r3':('sink',256,0,0,0,3,'stress_pool'),
 's_stress256r20':('sink',256,0,0,0,20,'stress_pool'),
 's_stress257r20':('sink',257,0,0,0,20,'stress_pool'),
 's_stress263r20':('sink',263,0,0,0,20,'stress_pool'),
 's_stress256r17':('sink',256,0,0,0,17,'stress_pool'),
})
CASES['s_tail4097']=('sink',4097,0,0,0,20,'mixed')
CASES['s_scale256k']=('sink',262144,0,0,0,20,'mixed')
CASE_SEEDS={'s_batch3_s2':20261125,'s_large_s2':20261125}
def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def writejson(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def data(case):
    d=OUT/'inputs'/case
    d.mkdir(parents=True,exist_ok=True)
    if (d/'meta.json').is_file():
        m=json.loads((d/'meta.json').read_text())
        assert m['config']==list(CASES[case]), 'Saved input configuration differs from requested case'
        assert m['seed']==CASE_SEEDS.get(case,20261119), 'Saved input seed differs from requested case'
        assert hashfile(d/'input.bin')==m['input_sha256'] and hashfile(d/'gold.f32')==m['gold_sha256']
        if CASES[case][-1]=='stress_pool':
            assert m['stress_pool']['source_sha256']==hashfile(ROOT/'outputs/Sinkhorn_AME/inputs.f32le')
            assert m['stress_pool']['case_metadata_sha256']==hashfile(ROOT/'outputs/Sinkhorn_AME/inputs.json')
        return d
    op,n,k,e,q,rounds,dist=CASES[case]
    seed=CASE_SEEDS.get(case,20261119)
    rng=np.random.default_rng(seed)
    extra={}
    if dist=='stress_pool':
        origin=ROOT/'outputs/Sinkhorn_AME'
        pool=np.fromfile(origin/'inputs.f32le','<f4').reshape(-1,4,4)
        idx=np.resize(rng.permutation(len(pool)),n)
        arr=pool[idx].copy()
        cases=json.loads((origin/'inputs.json').read_text())
        extra['stress_pool']={'source_sha256':hashfile(origin/'inputs.f32le'),'case_metadata_sha256':hashfile(origin/'inputs.json'),'source_matrices':len(pool),'original_cases':len(cases),'policies':sorted({x['policy'] for x in cases}),'matrix_indices':idx.tolist(),'purpose':'Every original pressure matrix enters the full eight-matrix path; optional tail repeats source matrices.'}
    else:
        arr=rng.normal(0,3,(n,4,4)).astype('<f4')
        arr[::11]=0
        if n>2: arr[2]=np.arange(16,dtype=np.float32).reshape(4,4)*8-64
        if n>3: arr[3]=1e-6*rng.normal(size=(4,4))
    ref=runpy.run_path(str(REF/'mhc.py'))['sinkhorn_normalize_ref'](torch.from_numpy(arr),repeat=rounds,eps=1e-6)
    arr.tofile(d/'input.bin'); ref.numpy().astype('<f4').tofile(d/'gold.f32')
    writejson(d/'meta.json',dict(shape=list(arr.shape),config=CASES[case],seed=seed,provenance="repacked_original_MutaKernel_pressure_inputs" if dist=="stress_pool" else "synthetic_random_at_requested_scale",
              input_sha256=hashfile(d/'input.bin'),gold_sha256=hashfile(d/'gold.f32'),**extra))
    return d
def measure(variant,case):
    op,n,k,e,q,rounds,dist=CASES[case]
    if variant.endswith('_tilelang') and ((op=='aux' and (k,e)!=(3,4)) or (op=='sink' and rounds!=3)):
        raise ValueError('The saved TileLang object is specialized for a different shape or iteration count')
    if variant.startswith('sink_static') and rounds!=int(variant.removeprefix('sink_static')):
        raise ValueError('Specialized repeat differs from the test case')
    if not variant.startswith(op+'_'):raise ValueError('Variant and case must be for the same operator')
    if variant.endswith('_profile') and (n==0 or rounds not in (3,10,20)):
        raise ValueError('Phase profiler requires positive N and specialized rounds 3/10/20')
    d=data(case)
    run=OUT/'runs'/variant/case/(time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns()%1000000))
    run.mkdir(parents=True)
    (run/'input.bin').symlink_to(d/'input.bin')
    count=e if op=='aux' else n*16
    reps=3
    defines=dict(TOKENS=n,TOPK=k,EXPERTS=e,DENOM=q,ROUNDS=rounds,OUTPUTS=count,SCRATCH=max(8*(e+16)+128,8200),REPS=reps)
    (run/'case.h').write_text(''.join(f'#define {name} {v}\n' for name,v in defines.items())+
                              '#define OUTPUT_PATH "'+str(run/'actual.f32')+'"\n')
    if variant.endswith('_profile'):
        with (run/'case.h').open('a') as h:
            h.write('#define PROFILE_PATH "'+str(run/'profile.bin')+'"\n')
    if variant.endswith('_diag'):
        with (run/'case.h').open('a') as h: h.write('#define GUARD_DIAG 1\n')
    commands=[]
    def execute(argv,log,timeout=5400):
        argv=list(map(str,argv))
        commands.append(argv);writejson(run/'commands.json',commands)
        with (run/log).open('wb') as f:
            ret=subprocess.run(argv,stdout=f,stderr=subprocess.STDOUT,cwd=run,timeout=timeout)
        if ret.returncode:raise RuntimeError(f'{ret.returncode} from {argv[0]}: '+(run/log).read_text(errors='replace')[-1500:])
    src=HERE/('scalar_'+op+'.c') if variant==op+'_scalar' else (HERE/(variant+'.c') if variant.endswith('_tilelang') else W/'kernels'/(variant+'.mlir'))
    report=dict(case=case,variant=variant,harness_revision='direct-guards-v5',guest_source_sha256=hashfile(HERE/'guest.c'),runtime_source_sha256=hashfile(HERE/'runtime_direct.c'),config=CASES[case],input_sha256=hashfile(d/'input.bin'),
                reference_sha256=hashfile(d/'gold.f32'),source_sha256=hashfile(src),
                cpu='MinorCPU 1GHz, default matrix issue/operation latency 16 cycles; no caches',
                timing='raw fence rw,rw; rdcycle around kernel, final fence inside ROI; host allocation and I/O excluded; any kernel-local scratch allocation included')
    try:
        shutil.copyfile(src,run/('source'+src.suffix))
        shutil.copyfile(HERE/'guest.c',run/'guest-source.c')
        shutil.copyfile(HERE/'runtime_direct.c',run/'runtime-source.c')
        profile_config=W/'kernels'/(variant+'.profile.json')
        if profile_config.exists():
            shutil.copyfile(profile_config,run/'profile-metadata.json')
            report['profile_metadata_sha256']=hashfile(profile_config)
        policy=W/'kernels'/(variant+'.policy.json')
        if policy.exists():
            shutil.copyfile(policy,run/'policy.json')
            report['policy_sha256']=hashfile(policy)
        if src.suffix=='.mlir':
            compiler=BASE/'build/bin/ame-tuning-translate'
            commands.append([str(compiler),str(src)]);writejson(run/'commands.json',commands)
            with (run/'kernel.ll').open('w') as fout,(run/'translation.log').open('w') as ferr:
                subprocess.run([compiler,src],stdout=fout,stderr=ferr,check=True)
            optconfig=W/'kernels'/(variant+'.opt.json')
            if optconfig.exists():
                shutil.copyfile(run/'kernel.ll',run/'kernel.raw.ll')
                optflags=json.loads(optconfig.read_text())
                report['opt_flags']=optflags
                execute([BASE/'build/bin/opt','-mtriple=riscv64','-mattr=+m,+a,+f,+d,+c,+xame,+xame-gem5',*optflags,'-S',run/'kernel.raw.ll','-o',run/'kernel.ll'],'opt.log')
            flags=['-mtriple=riscv64','-mattr=+m,+a,+f,+d,+c,+xame,+xame-gem5','-target-abi=lp64d','-code-model=medium','-verify-machineinstrs']
            extra=W/'kernels'/(variant+'.flags.json')
            if extra.exists():
                flags+=json.loads(extra.read_text())
                report['extra_llc_flags']=json.loads(extra.read_text())
            for kind,ext in [('asm','s'),('obj','o')]:
                execute([BASE/'build/bin/llc',*flags,'-filetype='+kind,run/'kernel.ll','-o',run/('kernel.'+ext)],'llc-'+kind+'.log')
            obj=run/'kernel.o'
        else:
            obj=src
        mathobjs=sorted((ROOT/'work/ame-validation/math-obj').glob('*.o')) if op=='sink' else []
        helper=W/'kernels'/(variant+'.helper.c')
        if helper.exists():
            shutil.copyfile(helper,run/'helper-source.c')
            report['helper_source_sha256']=hashfile(helper)
            shutil.copyfile(HERE/'rvv-include/riscv_vector.h',run/'rvv-header.h')
            report['rvv_header_sha256']=hashfile(HERE/'rvv-include/riscv_vector.h')
            report['implementation']='RVV+AME mixed; RVV required, same simulator hardware configuration'
            helperflags=['-I'+str(HERE/'rvv-include'),'-target','riscv64-unknown-elf','-march=rv64gcv_xxiangshanztt','-mabi=lp64d','-mcmodel=medany','-O2','-ffreestanding','-fno-builtin','-fno-vectorize','-fno-slp-vectorize']
            helper_extra=W/'kernels'/(variant+'.helper.flags.json')
            if helper_extra.exists():
                helperflags+=json.loads(helper_extra.read_text())
                shutil.copyfile(helper_extra,run/'helper.flags.json')
            report['helper_flags']=helperflags
            execute([TC/'bin/clang',*helperflags,'-S',helper,'-o',run/'helper.s'],'helper-asm.log')
            execute([TC/'bin/clang',*helperflags,'-c',helper,'-o',run/'helper.o'],'helper-obj.log')
            mathobjs.append(run/'helper.o')
        if variant.endswith('_tilelang'):
            prev=ROOT/'outputs/Buddy_v0.1.2_validation'/('sinkhorn' if op=='sink' else 'aux_fi')/'kernel.o'
            mathobjs.append(prev);report['prior_tilelang_object_sha256']=hashfile(prev)
        execute([TC/'bin/clang','-target','riscv64-unknown-elf','-march=rv64gcv_xxiangshanztt','-mabi=lp64d','-mcmodel=medany',
                '-O2','-ffreestanding','-fno-builtin','-ffp-contract=off','-fno-vectorize','-fno-slp-vectorize',
                '-nostdlib','-static','-I'+str(RT/'include'),'-I'+str(run),RT/'crt0.S',HERE/'runtime_direct.c',HERE/'guest.c',HERE/'embed.S',obj,
                *mathobjs,TC/'riscv64-unknown-elf/gcc/libgcc.a','-Wl,-T,'+str(RT/'link.ld'),'-o',run/'guest.elf'],'link.log')
        execute([SIM/'build/RISCV/gem5.fast','-d',run/'m5out',SIM/'example/ame_config.py','--cpu','minor','--mem-size','128MiB',
                 '--cmd',str(run/'guest.elf')+' '+str(run/'cycles.bin')],'gem5.log')
        packet=(run/'cycles.bin').read_bytes()
        if len(packet)!=8*(reps+2)+4*count:raise ValueError(f'Incomplete guest packet: {len(packet)} bytes')
        raw=struct.unpack_from('<'+'Q'*(reps+2),packet)
        (run/'actual.f32').write_bytes(packet[8*(reps+2):])
        assert raw[-2:]==(count,0x414d4531) and min(raw[:reps])>0
        actual=np.fromfile(run/'actual.f32','<f4').astype('float64')
        gold=np.fromfile(d/'gold.f32','<f4').astype('float64');assert actual.shape==gold.shape==(count,)
        dr=np.abs(actual-gold)
        atol,rtol=(1e-7,1e-6) if op=='aux' else (1e-6,1e-5)
        ok=np.isfinite(actual)&(dr<=atol+rtol*np.abs(gold))
        report.update(passed=bool(ok.all()),cycles=list(raw[:reps]),median_cycles=statistics.median(raw[:reps]),
                      max_abs_error=float(dr.max(initial=0)) if np.isfinite(dr).all() else None,
                      mismatches=int(np.count_nonzero(~ok)),atol=atol,rtol=rtol)
    except Exception as exc:
        report.update(passed=False,error=str(exc));raise
    finally:
        writejson(run/'result.json',report);print(case,variant,report.get('passed'),report.get('cycles'),report.get('max_abs_error'),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('variant');ap.add_argument('cases',nargs='+',choices=CASES)
    args=ap.parse_args();torch.set_num_threads(1)
    for name in args.cases:measure(args.variant,name)
