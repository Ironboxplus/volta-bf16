# volta-bf16

Fast BF16 training and inference on GPUs with FP16-only Tensor Cores (**NVIDIA Volta `sm_70` / Tesla V100** and **Turing `sm_75` / RTX 20xx, T4**) via exact dynamic power-of-two scaling, cuBLAS FP32-output Tensor Core GEMMs, CUTLASS 2.x fused epilogue GEMMs, scaled Memory-Efficient SDPA, and explicit automatic FP32 fallback.
