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
OUT=ROOT/'outputs/AME_tuning_round3'
BASE=ROOT/'work/ame-tuning'
SIM=ROOT/'AME_gen5'
RT=SIM/'example/common'
TC=SIM/'toolchain/install'
REF=ROOT/'tilelang-riscv/3rdparty/TileKernels/tile_kernels/torch'
CASES={
    'a_scale64k50_s2': ('aux',65536,8,256,8,0,'uniform50'),
    'a_scale64k65_s2': ('aux',65536,8,256,8,0,'uniform65'),
    'a_scale64k90_s2': ('aux',65536,8,256,8,0,'uniform90'),
    'a_routes15': ('aux',15,1,5,2,0,'uniform'),
    'a_routes16': ('aux',16,1,5,2,0,'uniform'),
    'a_routes17': ('aux',17,1,5,2,0,'uniform'),
    'a_routes31': ('aux',31,1,5,2,0,'uniform'),
    'a_routes32': ('aux',32,1,5,2,0,'uniform'),
    'a_routes33': ('aux',33,1,5,2,0,'uniform'),
    'a_routes63': ('aux',63,1,5,2,0,'uniform'),
    'a_routes64': ('aux',64,1,5,2,0,'uniform'),
    'a_routes65': ('aux',65,1,5,2,0,'uniform'),
    'a_scaleodd1025': ('aux',65537,3,1025,2,0,'uniform'),
    's_scale64k': ('sink',65536,0,0,0,20,'mixed'),
    'a_scale1m': ('aux',1048576,8,256,8,0,'uniform'),
    'a_place_stack': ('aux',65536,8,256,8,-1,'uniform'),
    'a_place_0': ('aux',65536,8,256,8,0,'uniform'),
    'a_place_1': ('aux',65536,8,256,8,1,'uniform'),
    'a_place_16': ('aux',65536,8,256,8,16,'uniform'),
    'a_place_31': ('aux',65536,8,256,8,31,'uniform'),
    'a_scale64ksame': ('aux',65536,8,256,8,0,'same'),
    'a_scale64khotset': ('aux',65536,8,256,8,0,'hotset'),
    'a_policy8191_exact': ('aux',8191,1,64,1,0,'uniform'),
    'a_scaleodd': ('aux',65537,3,256,2,0,'uniform'),
    'a_policy8191': ('aux',1023,8,64,8,0,'uniform'),
    'a_policy8192': ('aux',1024,8,64,8,0,'uniform'),
    'a_policy8193': ('aux',2731,3,5,3,0,'uniform'),
    'a_scale64kslotmask': ('aux',65536,8,256,8,0,'slotmask'),
    'a_scale64kblockmask': ('aux',65536,8,256,8,0,'blockmask'),
    'a_scale64k65': ('aux',65536,8,256,8,0,'uniform65'),
    'a_scale64k75': ('aux',65536,8,256,8,0,'uniform75'),
    'a_policy_short': ('aux',4095,8,256,8,0,'uniform'),
    'a_scale64k_s2': ('aux',65536,8,256,8,0,'uniform'),
    'a_scale64k0': ('aux',65536,8,256,8,0,'uniform0'),
    'a_scale64k50': ('aux',65536,8,256,8,0,'uniform50'),
    'a_scale64k90': ('aux',65536,8,256,8,0,'uniform90'),
    'a_scale64khot0': ('aux',65536,8,256,8,0,'skew0'),
    'a_scale64k': ('aux',65536,8,256,8,0,'uniform'),
    'a_scale256k': ('aux',262144,8,256,8,0,'uniform'),
    'a_scale64khot': ('aux',65536,8,256,8,0,'skew'),
    'a_scale64k1024': ('aux',65536,8,1024,8,0,'uniform'),
    's_scale16k': ('sink',16384,0,0,0,20,'mixed'),
    'a_empty': ('aux',0,3,4,2,0,'uniform'),
    's_empty': ('sink',0,0,0,0,3,'mixed'),
    'a_med5': ('aux',4096,3,5,2,0,'uniform'),
    'a_med8': ('aux',4096,3,8,2,0,'uniform'),
    'a_med9': ('aux',4096,3,9,2,0,'uniform'),
    'a_med16': ('aux',4096,3,16,2,0,'uniform'),
    'a_e8': ('aux',17,3,8,2,0,'uniform'),
    'a_e9': ('aux',17,3,9,2,0,'uniform'),
    'a_med8mask': ('aux',4096,3,8,2,0,'masked'),
    'a_med16same': ('aux',4096,3,16,2,0,'same'),
    'a_e5': ('aux',17,5,5,3,0,'uniform'),
    'a_e15': ('aux',31,3,15,2,0,'uniform'),
    'a_e16': ('aux',33,4,16,3,0,'uniform'),
    'a_e17': ('aux',17,4,17,2,0,'uniform'),
    'a_e31': ('aux',63,4,31,3,0,'uniform'),
    'a_e32': ('aux',64,4,32,3,0,'uniform'),
    'a_e33': ('aux',65,5,33,2,0,'uniform'),
    'a_e1025': ('aux',129,5,1025,3,0,'uniform'),
    'a_empty17': ('aux',0,3,17,2,0,'uniform'),
    'a_e1': ('aux',129,1,1,2,0,'uniform'),
    'a_e2': ('aux',129,2,2,2,0,'uniform'),
    'a_e3': ('aux',129,3,3,2,0,'uniform'),
    'a_smallE': ('aux',4096,3,4,2,0,'uniform'),
    'a_shortE': ('aux',17,3,4,2,0,'uniform'),
    'a_tiny': ('aux',16,3,4,2,0,'uniform'),
    'a_odd': ('aux',127,5,130,2,0,'uniform'),
    'a_tail': ('aux',257,3,64,3,0,'uniform'),
    'a_prod': ('aux',4096,8,256,8,0,'uniform'),
    'a_large': ('aux',16384,8,256,8,0,'uniform'),
    'a_many': ('aux',4096,8,1024,8,0,'uniform'),
    'a_same': ('aux',4096,8,256,8,0,'same'),
    'a_mask': ('aux',4096,8,256,8,0,'masked'),
    'a_hot': ('aux',4096,8,256,8,0,'skew'),
    's_tiny': ('sink',8,0,0,0,3,'mixed'),
    's_mid': ('sink',128,0,0,0,3,'mixed'),
    's_r1': ('sink',1024,0,0,0,1,'mixed'),
    's_r10': ('sink',1024,0,0,0,10,'mixed'),
    's_large': ('sink',4096,0,0,0,20,'mixed'),
    's_check2': ('sink',7,0,0,0,2,'mixed'),
    's_check4': ('sink',7,0,0,0,4,'mixed'),
    's_check5': ('sink',7,0,0,0,5,'mixed'),
    's_check8': ('sink',7,0,0,0,8,'mixed'),
    's_check9': ('sink',7,0,0,0,9,'mixed'),
    's_check16': ('sink',7,0,0,0,16,'mixed'),
    's_check17': ('sink',7,0,0,0,17,'mixed'),
    's_prod': ('sink',1024,0,0,0,20,'mixed'),
    # 2026-11-25: large-N cases in the ORIGINAL specialised shape (K=3, E=4), same 'uniform' distribution and
    # default seed as a_smallE.  Added so the small-expert-count path can be profiled by differencing
    # against a_smallE (N=4096): the guest's untimed start-up work is identical, the kernel is 4x / 16x.
    'a_smallE16k': ('aux',16384,3,4,2,0,'uniform'),
    'a_smallE64k': ('aux',65536,3,4,2,0,'uniform'),
    # 2026-11-25: extreme mask distributions in the same specialised shape at large N, so that changes to the
    # small-expert-count hot loop are checked on more than the ~12%-invalid 'uniform' input.
    'a_smallE64k_s2': ('aux',65536,3,4,2,0,'uniform'),
    'a_smallE64k0': ('aux',65536,3,4,2,0,'uniform0'),
    'a_smallE64k90': ('aux',65536,3,4,2,0,'uniform90'),
    'a_smallE64kmask': ('aux',65536,3,4,2,0,'masked'),
    'a_smallE64ksame': ('aux',65536,3,4,2,0,'same'),
    # 2026-11-25: small-expert-count path away from the specialised shape. The hot loop takes 128 routes per
    # iteration, so route counts straddling 128 (and large N whose route count is not a multiple of 128) matter.
    'a_smallE64k_k1': ('aux',65536,1,4,2,0,'uniform'),     # 65536 routes  = 512 x 128
    'a_smallE64k_k2': ('aux',65536,2,4,2,0,'uniform'),     # 131072 routes = 1024 x 128
    'a_smallE63k_k3': ('aux',65535,3,4,2,0,'uniform'),     # 196605 routes  = 1535 x 128 + 125  -> remainder path
    # The generator draws K distinct experts per token, so K must be <= E here.
    'a_smallE1e_k1':  ('aux',65536,1,1,1,0,'uniform'),     # E=1, K=1
    'a_smallE2e_k2':  ('aux',65536,2,2,2,0,'uniform'),     # E=2, K=2
    'a_smallE3e_k3':  ('aux',65536,3,3,2,0,'uniform'),     # E=3, K=3
    'a_r127': ('aux',127,1,4,1,0,'uniform0'),              # one route short of the 128 batch
    'a_r128': ('aux',128,1,4,1,0,'uniform0'),              # exactly one batch
    'a_r129': ('aux',129,1,4,1,0,'uniform0'),              # one route past the batch
    'a_r255': ('aux',255,1,4,1,0,'uniform0'),
    'a_r256': ('aux',256,1,4,1,0,'uniform0'),
    'a_r257': ('aux',257,1,4,1,0,'uniform0'),
}
CASE_SEEDS={'a_scale64k_s2':20261120,'a_scale64k50_s2':20261120,'a_scale64k65_s2':20261120,'a_scale64k90_s2':20261120,'a_smallE64k_s2':20261120}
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
        return d
    op,n,k,e,q,rounds,dist=CASES[case]
    seed=CASE_SEEDS.get(case,20261119)
    rng=np.random.default_rng(seed)
    if op=='aux':
        prob=None
        if dist in ('skew','skew0'):
            prob=np.ones(e);prob[:16]=8;prob/=prob.sum()
        arr=(np.stack([rng.choice(min(e,8) if dist=='hotset' else e,k,replace=False,p=prob) for _ in range(n)]).astype('<i8')
             if n else np.empty((0,k),dtype='<i8'))
        mask_rate={'uniform0':0.0,'skew0':0.0,'slotmask':0.0,'blockmask':0.0,'uniform50':0.5,'uniform65':0.65,'uniform75':0.75,'uniform90':0.9}.get(dist,0.12)
        arr[rng.random(arr.shape)<mask_rate]=-1
        if n:
            if dist in ('uniform0','skew0','slotmask','blockmask'):
                # Strictly unmasked cases: preserve distinct IDs when injecting the boundary expert.
                found=np.flatnonzero(arr[-1,:-1]==e-1)
                if len(found): arr[-1,found[0]]=arr[-1,-1]
                arr[-1,-1]=e-1
            else:
                arr[0,:]=-1
                arr[-1,-1]=e-1
                # Keep the final positive ID distinct within the constructed last token.
                arr[-1,:-1][arr[-1,:-1]==e-1]=-1
        if dist=='slotmask': arr[:,1:]=-1
        if dist=='blockmask': arr[:3*n//4,:]=-1
        if dist=='same': arr[:]=e-1
        if dist=='masked': arr[:]=-1
        ref=runpy.run_path(str(REF/'moe.py'))['aux_fi'](torch.from_numpy(arr),e,q)
    else:
        arr=rng.normal(0,3,(n,4,4)).astype('<f4')
        arr[::11]=0
        if n>2: arr[2]=np.arange(16,dtype=np.float32).reshape(4,4)*8-64
        if n>3: arr[3]=1e-6*rng.normal(size=(4,4))
        ref=runpy.run_path(str(REF/'mhc.py'))['sinkhorn_normalize_ref'](torch.from_numpy(arr),repeat=rounds,eps=1e-6)
    arr.tofile(d/'input.bin'); ref.numpy().astype('<f4').tofile(d/'gold.f32')
    writejson(d/'meta.json',dict(shape=list(arr.shape),config=CASES[case],seed=seed,provenance="synthetic_random_at_requested_scale",
              input_sha256=hashfile(d/'input.bin'),gold_sha256=hashfile(d/'gold.f32')))
    return d
def measure(variant,case):
    op,n,k,e,q,rounds,dist=CASES[case]
    if variant.endswith('_tilelang') and ((op=='aux' and (k,e)!=(3,4)) or (op=='sink' and rounds!=3)):
        raise ValueError('The saved TileLang object is specialized for a different shape or iteration count')
    if variant.startswith('sink_static') and rounds!=int(variant.removeprefix('sink_static')):
        raise ValueError('Specialized repeat differs from the test case')
    if not variant.startswith(op+'_'):raise ValueError('Variant and case must be for the same operator')
    if variant=='aux_adaptive8_t60_profile' and (op!='aux' or e!=256 or n*k<32768):
        raise ValueError('Profiler timing area and stages require E256 and at least 32768 routes')
    if variant.startswith('aux_ameprobe') and case!='a_empty':
        raise ValueError('Timing probe is restricted to the zero-input diagnostic fixture')
    if 'stack' in variant and variant.startswith('aux_rvv') and e>1025:
        raise ValueError('Stack-width experiment currently validated only up to 1025 experts')
    if variant=='aux_placementprobe' and (n,k,e,rounds) not in [(65536,8,256,s) for s in (-1,0,1,16,31)]:
        raise ValueError('Placement probe requires the fixed diagnostic shape and bounded selector')
    if variant.startswith('aux_hybrid16') and e>1025:
        raise ValueError('Hybrid16 experiment currently validated only up to 1025 experts')
    if variant=='aux_rvv16stackmasked_profile' and (e not in (256,1024) or n*k<32768):
        raise ValueError('Masked16 profiler supports E256/E1024 and at least 32768 routes')
    if variant in ('aux_hybrid16_vzero_profile','aux_hybrid16_lanemajor_profile') and (e not in (256,1024) or n*k<max(32768,128*e)):
        raise ValueError('Profile requires the large RVV path with E256/E1024')
    if variant=='aux_rvv16lanemajor' and e>1025:
        raise ValueError('Lane-major experiment currently supports up to 1025 experts')
    if variant in ('aux_rvv16direct','aux_rvv32direct','aux_rvv32compact','aux_rvv32compactfixed') and e>1025:
        raise ValueError('Direct-index candidate requires E<=1025')
    if variant in ('aux_rvv16preload2','aux_rvv32preload2','aux_rvv16ptrloop','aux_rvv32ptrloop') and e>1025:
        raise ValueError('Preload experiment requires E<=1025')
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
