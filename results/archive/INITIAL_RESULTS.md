# Existing preliminary result (legacy timing)

The first scaling experiment in `bench_moe_scaling.py` used `N = 2,048`, `d_model = 256`, `d_ff = 1,024`, `Top-K = 2`, and a wall-clock timer around 30 forwards with CUDA synchronization at the end of each repeat.

| Experts E | Latency (ms) | Relative to E=4 |
|---:|---:|---:|
| 4 | 1.5019 | 1.00× |
| 8 | 1.9864 | 1.32× |
| 16 | 3.2375 | 2.16× |
| 32 | 5.8508 | 3.90× |

These are useful preliminary measurements from the existing project, but they must **not** be mixed directly with the new CUDA-event measurements: the timing methods are different. The new benchmark harness records both CUDA-event elapsed time and host-observed wall time, so future PyTorch/Triton comparisons use one consistent protocol.
