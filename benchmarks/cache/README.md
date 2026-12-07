```cmd
Benchmark Arches and CUDA
python benchmarks/cache/run.py 32 render --backend both
python benchmarks/cache/run.py 32 denoise --backend both

Benchmark Arches only
python benchmarks/cache/run.py 448 render --backend arches
python benchmarks/cache/run.py 448 denoise --backend arches

Benchmark CUDA only
python benchmarks/cache/run.py 448 render --backend gpu
python benchmarks/cache/run.py 448 denoise --backend gpu

Benchmark A: fetch-on-write, cleaning disabled
python benchmarks/cache/run.py 448 denoise --backend arches --l2-lazy-fetch 0 --l2-dirty-threshold 0

Benchmark B: lazy fetching, cleaning disabled
python benchmarks/cache/run.py 448 denoise --backend arches --l2-lazy-fetch 1 --l2-dirty-threshold 0

Benchmark C: lazy fetching, 50% cleaning (default)
python benchmarks/cache/run.py 448 denoise --backend arches --l2-lazy-fetch 1 --l2-dirty-threshold 50
```
