"""Rebuild and measure one package with the original direct-compile gem5 guest."""
from pathlib import Path
import sys, os, struct, json, hashlib, re, statistics, subprocess, shutil, base64, zlib
from collections import Counter
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text())

def check(ok, what):
    if not ok:
        raise ValueError(what)

def exe(args, cwd, log, timeout=180):
    with (cwd/log).open('w') as f:
        cmd=list(map(str,args))
        with (cwd/'commands.jsonl').open('a') as diary:
            print(json.dumps(cmd),file=diary)
        subprocess.run(cmd,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,check=True,
                       timeout=timeout,env=dict(os.environ,TMPDIR=str(cwd),LC_ALL='C'))

def build(g, shared, src, d, baseline=None):
    cc=g/'toolchain/install/bin/clang'
    rt=g/'example/common'
    flags=['--target=riscv64-unknown-elf','-march=rv64gc','-mabi=lp64d','-mcmodel=medany',
           '-ffreestanding','-fno-builtin','-fno-vectorize','-fno-slp-vectorize',
           '-I'+str(rt/'include'),'-O2','-ffp-contract=off']
    objs=['kernel.o']
    if baseline:
        shutil.copyfile(baseline,d/'kernel.o')
    elif (src/'kernel.s').exists():
        # Remove only the LLVM 24 architecture attribute (unrecognized by LLVM 21).
        asm=(src/'kernel.s').read_text().splitlines(True)
        (d/'baseline.s').write_text(''.join(x for x in asm if not re.match(r'\s*\.attribute\s+5,',x)))
        exe([cc,*flags,'-mno-relax','-c','baseline.s','-o','kernel.o'],d,'assemble.log')
    else:
        for name,extra in read(src/'build.json').items():
            obj=Path(name).stem+'.o'
            arch=[x if x!='-march=rv64gc' else '-march=rv64gcv' for x in flags]
            check(extra in [[],['-mllvm','-align-all-blocks=6'],['-falign-loops=64']], 'flags')
            if name=='dispatch.c' and not (src/'pop.c').exists():
                arch=flags  # scalar-only E<=4 scatter code, including local zero-fill
            exe([cc,*arch,'-fno-vectorize','-fno-slp-vectorize',*extra,'-c',src/name,'-o',obj],d,obj+'.log')
            if obj not in objs:
                objs.append(obj)
    exe([cc,*flags,'-nostdlib','-static','-I'+str(g/'include'),rt/'crt0.S',
         shared/'runtime_direct.c',shared/'aux_guest.c',shared/'embed.S',*objs,
         g/'util/m5/src/abi/riscv/m5op.S',g/'toolchain/install/riscv64-unknown-elf/gcc/libgcc.a',
         '-Wl,-T,'+str(rt/'link.ld'),'-o','guest.elf'],d,'link.log')
    for f in ['guest.elf',*objs]:
        exe([cc.parent/'llvm-objdump','-d','--mattr=+v,+xxiangshanztt',f],d,f+'.disasm')
    return objs

def audit(d,objs):
    scalar=set('''add addi addiw addw and andi auipc beq beqz bge bgeu bgez blez blt bltu bltz
        bne bnez bgtz ebreak fadd.s fcvt.s.w fcvt.s.l fcvt.s.lu fcvt.s.wu fcvt.w.s
        fdiv.s fmul.s fmv.w.x fmv.s.x fmv.s fmv.x.w fsub.s fence flw fsw j jal jalr jr
        lbu lb lh lhu ld li lui lw lwu mul mulh mulhu mulw mv neg negw not nop or ori
        remu remuw divu divuw div rem ret sb sd sh seqz sext.w sll sllw slli slliw
        slt slti sltiu sltu snez sltz sgtz sra srai sraiw srl srli srliw sub subw sw
        xor xori zext.b zext.w'''.split())
    vector=set('''vsetvli vsetivli vle32.v vse32.v vmv.v.i vmv.v.v vlseg2e32.v
        vfcvt.f.x.v vfmul.vf vid.v vsll.vi vmseq.vi vmseq.vx vmsltu.vx
        vmand.mm vadd.vv vadd.vi vluxei32.v vsuxei32.v vmerge.vim vmerge.vvm
        vcpop.m vcompress.vm vmsgt.vi vmv.x.s vmv.s.x vmsne.vi vredsum.vs
        vs2r.v vs1r.v vadd.vx vmnot.m vmnand.mm vmslt.vi vmsgtu.vi vmseq.vv'''.split())
    def parse(path,guest):
        cur=''
        counts=Counter()
        other=Counter()
        special=[]
        ins=[]
        body=[]
        m=0
        padding=[]
        symbols={}
        if guest:
            table=subprocess.check_output(['readelf','-Ws',d/'guest.elf'],text=True)
            for entry in table.splitlines():
                cols=entry.split()
                if len(cols)>=8 and cols[3]=='FUNC' and cols[6]!='UND':
                    symbols[cols[7]]=(int(cols[1],16),int(cols[2]))
        for line in path.read_text().splitlines():
            fun=re.match(r'^\w+ <([^>]+)>:',line)
            if fun:
                cur=fun[1]
                continue
            if not re.match(r'^\s*[0-9a-f]+:',line):
                continue
            parts=line.split()
            raw,op=parts[1:3]
            check(len(raw) in (4,8) and int(raw,16)>=0,line)
            op_region=not guest or cur.split('.')[0] in ('kernel','_mlir_ciface_aux_fi_kernel',
                'aux_fi_kernel','aux_rvv_count','route_count4','small','scan','vector_count','normalize','pop','histogram','compute_e4','aux_generic_fallback','aux_rvv_zero','aux_rvv_count4','e4_path')
            if op=='unimp' and guest and raw=='0000':
                addr=int(parts[0][:-1],16)
                start,size=symbols[cur]
                check(size>0 and addr>=start+size and (addr+2)%16==0 and
                      any(s==addr+2 for s,n in symbols.values()),line)
                padding.append([cur,start+size,addr+2])
                continue
            if op=='<unknown>':
                check(guest and cur.startswith('m5_') and int(raw,16)&0x1ffffff==0x7b, (cur,line))
                special.append([cur,raw])
                continue
            if not op_region:
                check(op in scalar|{'wfi','rdcycle','csrs'},(cur,line))
                other[op]+=1
                continue
            if op=='csrr':
                check(raw.startswith('c22') and 'vlenb' in line,line)
            else:
                check(op in scalar|vector,(cur,line))
            if op in vector:
                args=''.join(parts[3:])
                regs=[int(i) for i in re.findall(r'\bv(\d+)',args)]
                if op.startswith('vset'):
                    typ=re.search(r',e32,m([124]),t[au],m[au]$',args)
                    check(typ,line)
                    m=int(typ[1])
                else:
                    check(m and all(0<=r<32 for r in regs),line)
                    groups=[r for r in regs if r>=4]
                    check(all(r%m==0 and r+m<=32 for r in groups),line)
                    if op=='vlseg2e32.v':
                        check(2*m<=8 and regs[0]+2*m<=32,line)
                    if op in ('vluxei32.v','vsuxei32.v','vcompress.vm'):
                        check(regs[0]!=regs[1] and regs[0]>=4 and regs[1]>=4,line)
                    if 'v0.t' in args:
                        check(regs[0]!=0,line)
                ins.append(op+' '+args)
            counts[op]+=1
            body.append(raw)
        return dict(kernel=dict(counts),harness=dict(other),gem5_pseudo=special,alignment_gaps=padding,
                    vector_operands=sorted(set(ins)),code_hash=hashlib.sha256(''.join(body).encode()).hexdigest())
    final=parse(d/'guest.elf.disasm',True)
    for o in objs:
        parse(d/(o+'.disasm'),False)
    check(final['kernel'] and final['gem5_pseudo'],'ELF audit')
    binary=(d/'guest.elf').read_bytes()
    off=struct.unpack_from('<Q',binary,32)[0]
    size,n=struct.unpack_from('<HH',binary,54)
    ranges=[]
    for i in range(n):
        typ,fl,ofs,addr,phys,filesz,memsz,al=struct.unpack_from('<IIQQQQQQ',binary,off+i*size)
        if typ==1:
            check(0x80000000<=addr<=addr+memsz<=0x88000000,'ELF memory')
            ranges.append([addr,addr+memsz])
    check(ranges,'ELF load')
    return dict(status='passed',elf=digest(d/'guest.elf'),loads=ranges,
        scope='All kernel objects and linked .text. m5_* pseudo-ops, startup and rdcycle are harness only.',
        **final)

def simulate(g,d):
    exe([g/'build/RISCV/gem5.fast','-d',d/'m5out',g/'example/ame_config.py',
         '--cpu','minor','--mem-size','128MiB','--cmd',str(d/'guest.elf')+' '+str(d/'cycles-output.bin')],
         d,'gem5.log')

def results(d,meta,gold):
    inp=(d/'input.bin').read_bytes()
    check(hashlib.sha256(inp).hexdigest()==meta['input_sha256'],'input')
    check(hashlib.sha256(gold).hexdigest()==meta['reference_sha256'],'reference')
    n,k=meta['input_shape']
    e=meta['output_shape'][0]
    q=meta['parameters']['num_aux_topk']
    ref=struct.unpack('<%df'%e,gold)
    ids=struct.unpack('<%dq'%(n*k),inp)
    count=Counter(ids)
    check(all(i<e for i in count),'input range')
    check('semi:ADP_Stopped_ApplicationExit' in (d/'gem5.log').read_text(),'gem5 exit')
    data=(d/'cycles-output.bin').read_bytes()
    raw=struct.unpack('<3Q%df'%(3*e),data)
    cyc=list(raw[:3])
    out=[list(raw[3+i*e:3+(i+1)*e]) for i in range(3)]
    err=[]
    for arr in out:
        for i,y in enumerate(arr):
            for v in (ref[i],count[i]*e/(n*q) if n else 0):
                check(abs(y-v)<=1e-7+1e-6*abs(v),(i,y,v))
            err.append(abs(y-ref[i]))
    chunks=(d/'m5out/stats.txt').read_text().split('Begin Simulation Statistics')[1:]
    check(len(chunks)>=3,'stats')
    rows=[]
    for c,chunk in zip(cyc,chunks):
        info={t.split()[0]:t.split()[1] for t in chunk.splitlines() if len(t.split())>=2}
        keys=['simInsts','simOps','system.cpu.numCycles','system.cpu.ipc','system.mem_ctrl.readReqs',
              'system.mem_ctrl.writeReqs','system.cpu.commitStats0.committedInstType::Matrix']
        row={key:float(info[key]) if key.endswith('ipc') else int(info[key]) for key in keys}
        check(0<c<=row[keys[2]]<c+5000 and row[keys[-1]]==0,'ROI consistency')
        rows.append(row)
    return dict(cycles=cyc,median=statistics.median(cyc),gold=ref,actual=out,counts=[count[i] for i in range(e)],
        max_abs_error=max(err),packet_hex=data.hex(),checked=len(err),passed=True,stats=rows,
        result_sha256=digest(d/'cycles-output.bin'),elf_sha256=digest(d/'guest.elf'))

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    g=Path(sys.argv[1]).resolve()
    name=sys.argv[2]
    dest=Path(sys.argv[3]).resolve()
    dest.mkdir(parents=True,exist_ok=False)
    h=root/'harness'
    src=root/('baseline' if name=='baseline' else 'versions/'+name)
    meta=read(h/'case.json')
    idx=zlib.decompress(base64.b85decode((h/'routes.b85').read_text().strip()))
    (dest/'input.bin').write_bytes(b''.join(struct.pack('<q',j-1) for j in idx))
    check(digest(dest/'input.bin')==meta['input_sha256'],'data')
    obj=build(g,h,src,dest)
    audit(dest,obj)
    simulate(g,dest)
    got=results(dest,meta,bytes.fromhex(meta['gold_hex']))
    print(json.dumps(got,indent=2))
    expected=read(src/'result.json')
    if got['cycles']!=expected['cycles']:
        print('Different cycle samples. Check assembler, linker, gem5 and code layout.',file=sys.stderr)
