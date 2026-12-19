/* Call exactly the MLIR-generated C ABI. No histogram implementation in this file. */
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>
enum { N=7498, K=2, E=9, Q=1, REPS=3 };
extern void m5_reset_stats(uint64_t,uint64_t);
extern void m5_dump_stats(uint64_t,uint64_t);
extern size_t bench_write_bytes(const void *,size_t,FILE *);
extern const int64_t input_data[N*K];
typedef struct { const int64_t *allocated,*aligned; int64_t offset, sizes[2], strides[2]; } In2;
typedef struct { float *allocated,*aligned; int64_t offset, sizes[1], strides[1]; } Out1;
extern void _mlir_ciface_aux_fi_kernel(In2*, Out1*, int32_t);
static struct { uint32_t before[16]; float out[E]; uint32_t after[16]; } buf __attribute__((aligned(64)));
static int64_t copy[N*K] __attribute__((aligned(64)));
static uint64_t cycles[REPS];
static float outputs[REPS][E];
static inline uint64_t cycle(void) {
  uint64_t value;
  __asm__ volatile("fence rw,rw\nrdcycle %0" : "=r"(value) :: "memory");
  return value;
}
int main(int argc,char **argv) {
  if(argc!=2) return 1;
  for(int j=0;j<N*K;j++) copy[j]=input_data[j];
  for(int j=0;j<16;j++) buf.before[j]=buf.after[j]=0x5a5aa5a5u;
  for(int r=0;r<REPS;r++) {
    In2 in={input_data,input_data,0,{N,K},{K,1}};
    Out1 out={buf.out,buf.out,0,{E},{1}};
    for(int j=0;j<E;j++) buf.out[j]=0.0f;
    m5_reset_stats(0,0);
    uint64_t start=cycle();
    _mlir_ciface_aux_fi_kernel(&in,&out,Q);
    uint64_t end=cycle();
    m5_dump_stats(0,0);
    cycles[r]=end-start;
    for(int j=0;j<16;j++) if(buf.before[j]!=0x5a5aa5a5u || buf.after[j]!=0x5a5aa5a5u) return 10+r;
    for(int j=0;j<N*K;j++) if(((const volatile int64_t*)input_data)[j]!=copy[j]) return 20+r;
    for(int j=0;j<E;j++) outputs[r][j]=buf.out[j];
  }
  FILE *f=fopen(argv[1],"w");
  if(!f) return 30;
  if(bench_write_bytes(cycles,sizeof(cycles),f)!=sizeof(cycles)) return 31;
  if(bench_write_bytes(outputs,sizeof(outputs),f)!=sizeof(outputs)) return 32;
  return fclose(f)!=0;
}
