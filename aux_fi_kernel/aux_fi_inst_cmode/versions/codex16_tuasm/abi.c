
#include <stdint.h>
typedef struct { const int64_t *allocated,*aligned; int64_t offset, sizes[2], strides[2]; } In2;
typedef struct { float *allocated,*aligned; int64_t offset, sizes[1], strides[1]; } Out1;
extern int64_t kernel(const int64_t*,float*,int64_t,int64_t,int64_t,int64_t,int64_t,int32_t*);
// Contiguous descriptors, positive q, -1 or valid IDs. Scratch is initialized inside the call.
void _mlir_ciface_aux_fi_kernel(In2 *x, Out1 *y, int32_t q) {
  int64_t e=y->sizes[0], padded=(e+15)&~15L;
  int32_t *scratch=__builtin_alloca_with_align((padded*8+64)*sizeof(int32_t),512);
  kernel(x->aligned+x->offset,y->aligned+y->offset,x->sizes[0],x->sizes[1],e,q,0,scratch);
}
