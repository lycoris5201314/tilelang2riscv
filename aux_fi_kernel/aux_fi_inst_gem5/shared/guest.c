#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "case.h"

extern const unsigned char input_data[];
extern size_t bench_write_bytes(const void *,size_t,FILE *);
extern long kernel(const void *, float *, long, long, long, long, long, int *);
static float guarded[OUTPUTS+32] __attribute__((aligned(64)));
static int scratch[SCRATCH] __attribute__((aligned(64)));

static unsigned long cycle(void) {
    unsigned long value;
    __asm__ volatile("fence rw,rw\nrdcycle %0" : "=r"(value) :: "memory");
    return value;
}
int main(int argc,char **argv) {
    if(argc!=2) return 8;
    float *out=guarded+16;
    unsigned long counters[REPS+2];
    volatile float *guards = guarded;
    for(int i=0;i<16;++i) {
        guards[i]=-333201.0f;
        guards[16+OUTPUTS+i]=-333201.0f;
    }
    for(int i=0;i<16;++i)
        if(guards[i]!=-333201.0f || guards[16+OUTPUTS+i]!=-333201.0f)
            return 10;
    for(int rep=0;rep<REPS;++rep) {
        for(long i=0;i<OUTPUTS;++i) out[i]=0.0f;
        unsigned long t0=cycle();
        long status=kernel(input_data,out,TOKENS,TOPK,EXPERTS,DENOM,ROUNDS,scratch);
        unsigned long t1=cycle();
        counters[rep]=t1-t0;
        if(status) return 30+(int)(status & 127);
        for(int i=0;i<16;++i)
            if(guards[i]!=-333201.0f || guards[16+OUTPUTS+i]!=-333201.0f) {
#ifdef GUARD_DIAG
                FILE *diag=fopen(argv[1],"w");
                if(diag) {
                    const unsigned char *raw=(const unsigned char *)guarded;
                    for(unsigned j=0;j<sizeof(guarded);++j) fputc(raw[j],diag);
                    fclose(diag);
                }
#endif
                return 11;
            }
    }
    counters[REPS]=OUTPUTS;
    counters[REPS+1]=0x414d4531;
    FILE *report=fopen(argv[1],"w");
    if (!report) return 12;
    const unsigned char *bytes=(const unsigned char *)counters;
    if(bench_write_bytes(bytes,sizeof(counters),report)!=sizeof(counters)) return 13;
    bytes=(const unsigned char *)out;
    if(bench_write_bytes(bytes,OUTPUTS*sizeof(float),report)!=OUTPUTS*sizeof(float)) return 14;
    int status=fclose(report)!=0;
#ifdef PROFILE_PATH
    FILE *prof=fopen(PROFILE_PATH,"w");
    if(!prof) return 15;
    const unsigned char *times=(const unsigned char *)scratch+4090*8;
    for(unsigned i=0;i<4*8;++i) if(fputc(times[i],prof)==EOF) return 16;
    status |= fclose(prof)!=0;
#endif
    return status;
}
