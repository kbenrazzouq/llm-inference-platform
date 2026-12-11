import torch
assert torch.cuda.is_available(), "CUDA indisponible"
p = torch.cuda.get_device_properties(0)
free, total = torch.cuda.mem_get_info()
print(f"GPU: {p.name}")
print(f"Compute capability: {p.major}.{p.minor}) (>= 8.0 => Marlin OK)")
print(f"Memoire totale: {total/2**30:.2f} GiB, libre: {free/2**30:.2f} GiB")
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}")
