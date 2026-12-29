// Index layout follows the GEMM descriptors. A padding row maps to (-1,-1).
__global__ void map_expert_rows(const ExpertRows* jobs,const int* tokens,const int* dst,
                                int2* map){
  const int j=int(blockIdx.x);
  const auto job=jobs[j];
  for(int r=int(threadIdx.x);r<job.padded;r+=int(blockDim.x)){
    if(r>=job.n){
      map[job.base+r]=make_int2(-1,-1);
      continue;
    }
    const auto src=job.begin+r;
    const int slot=dst[src];
    map[job.base+r]=make_int2(tokens[src],slot);
  }
}

template<bool Scatter>
__global__ void move_expert_rows(const __nv_bfloat162* src,__nv_bfloat162* dst,
                                 const int2* map,int rows,int cols){
  for(int r=int(blockIdx.x);r<rows;r+=int(gridDim.x)){
    const int2 m=map[r];
    if(Scatter&&m.y<0)continue;
    const auto to=std::size_t(Scatter?m.y:r)*cols;
    const auto from=std::size_t(Scatter?r:m.x)*cols;
    for(int c=int(threadIdx.x);c<cols;c+=int(blockDim.x))
      dst[to+c]=(!Scatter&&m.x<0)?__float2bfloat162_rn(0.f):src[from+c];
  }
}

__device__ __forceinline__ float gated_value(float g,float u){
  g=fminf(g,7.f);
  u=fminf(fmaxf(u,-7.f),7.f);
  return g*sig(1.702f*g)*(u+1.f);
}

__global__ void packed_swiglu7(const __nv_bfloat162* input,__nv_bfloat162* act,
                               const int2* map,int rows,int width){
  for(int r=int(blockIdx.x);r<rows;r+=int(gridDim.x)){
    const auto to=std::size_t(r)*width;
    const auto from=2*to;
    const bool padding=map[r].x<0;
    for(int c=int(threadIdx.x);c<width;c+=int(blockDim.x)){
      if(padding){
        act[to+c]=__float2bfloat162_rn(0.f);
        continue;
      }
      const float2 g=__bfloat1622float2(input[from+c]);
      const float2 u=__bfloat1622float2(input[from+width+c]);
      act[to+c]=__floats2bfloat162_rn(gated_value(g.x,u.x),gated_value(g.y,u.y));
    }
  }
}
