
# GPU-Accelerated Numerical Integration for High-dimensional Gaussian and Student's t CDF

**High-dimensional Gaussian and Student's t CDF computations using parallel Monte Carlo integration in CUDA.**

Originally developed in 2013–2014,
this project adapts numerical probability integration algorithms for massively parallel GPU execution.
It achieved approximately 1-2 orders of magnitude
over a high-end CPU (MATLAB-based implementation)
in the original benchmark experiments.

## Overview

The project addresses the efficient numerical evaluation of high-dimensional multivariate probability distributions using GPU-accelerated Monte Carlo integration.

The original application was
calculation of high-dimensional Elliptical Copulas,
for aggregation of correlated financial risk factors.

The primary engineering objectives were:

- High-performance numerical integration in high-dimensional spaces.
- Massively parallel execution of Monte Carlo algorithms.
- Optimisation of computationally intensive mathematical functions.
- Custom implementation of `erfc()` and `erfcinv()` (error function 1-dim Gaussian) and (quasi-) random-number generator.
- Efficient GPU memory utilisation and parallel reduction using Tesla architecture thread scheduling, synchronisation barriers.
- Numerical accuracy, convergence and computational robustness.

## Mathematical Problem

Numerical evaluation of:

- Multivariate Gaussian (normal) cumulative distribution functions (CDFs).
- Multivariate Student's t cumulative distribution functions.
- Associated Gaussian and Student's t copulas.

Unlike univariate probability distributions,
these computations generally require multidimensional numerical integration,
accounting for dependencies between correlated random variables.

## Computational Challenge

High-dimensional probability integration presents several computational challenges:

- Increasing computational cost with dimensionality.
- Adaptive sampling: Large numbers of integration samples required for numerical accuracy.
- Dependencies between dimensions within individual integration samples.
- Evaluation of expensive mathematical functions (`erfcinv` , `erfc`) and skip-ahead random-number generation (not natively available on CUDA in 2014).
- Efficient distribution of computational workloads across GPU threads, local and global memory access locks, caches, bandwidths.
- Balancing numerical precision, convergence and execution time.

Although each individual integration sample involve sequential mathematical operations,
warped execusion,
and the sampling process provides substantial opportunities for parallel computation.

## Numerical Algorithm

The implementation is based on the numerical integration methodology developed by Alan Genz and extended by Genz and Bretz.

The principal engineering contribution is the adaptation of this methodology to massively parallel GPU execution using CUDA.

The implementation explores:

- Monte Carlo numerical integration.
- Adaptive sampling using Cholesky-like transformation.
- Hand-written `erfc()` and `erfcinv()` implementation.
- Parallel decomposition of the integration workload.
- Random sampling strategies.
- GPU-based evaluation of mathematical functions.
- Parallel accumulation and reduction of integration results.

## GPU Implementation & Optimisation

Alternative kernel architectures, memory layouts, random sampling strategies and parallel reduction methods were designed and evaluated.

The development process included:

- Custom CUDA kernel implementation.
- GPU-aware data representation, memory organisation, fine-tuning srided (skip-ahead) random number generartion, synchronisation.
- Optimisation of computationally intensive mathematical operations.
- Evaluation of alternative parallelisation strategies to explore the scheduling, memory locks, global-vs-local memory access locks, topology and bandwidthes, cache hierarchy of Tesla architecture.
- This required systematic performance profiling and measureing across different performance hypotheses on NVIDIA Tesla K40 (Kepler) hardware. Systematic investigation of performance, numerical precision and convergence trade-offs by correct design of experiments.
- Combine measurements correctly and in a systematic way to investigae how much effective utilisation of compute cores (as opposed to locks, syncs): Effective parallelisation. (This part needs to be done again since `20×` may be an under-estimation of the original speedup).
- Since AWS's GPU Instances did not provide GPU in 2022, it needs to be re-evaluated.

The original implementation used MATLAB's Parallel Computing Toolbox as the host environment,
with the computational kernels implemented in CUDA.

A subsequent version introduces a native CUDA/C++ host implementation, removing the dependency on MATLAB.

## Performance

### Original benchmark (2014)

| | CPU baseline | GPU implementation |
|---|---|---|
| Hardware | Intel Core i7-3930K | NVIDIA Tesla K40 |
| Implementation | MATLAB R2012a | Custom CUDA kernels |
| Architecture | x86-64 | NVIDIA Kepler |
| Relative execution performance | 1× | 20× (and probably more) |

The speedup was originally small using naïve parallelisation.
Ofter some performance optimisations,
The average speedup was approximatedly **20×** compared to the raw CPU (6-core) in the original benchmark experiments.
In some non-adaptive executions, speedup was up to 60× (this needs to be measured again).
There were further evaluations but the number should be measured again.

The benchmarks were 

This is a historical, application-level benchmark against the MATLAB's C-based CPU implementation (R2012a).
It us yet to be fully evaluated across different convergence (approximation) bounds.

### New benchmark (2026)
TBC.

## Repository Structure

- `src/` — CUDA and host-side source code.
- `build/` — Build-related files.
- `scripts/` — Scripts to stage on AWS.
- `practice/` — CUDA development and experimental code.

The repository preserves historical implementation work alongside subsequent efforts to modernise the build and execution environment.

## Development History

### 2013–2014 — Original implementation

- Developed CUDA Monte Carlo integration kernels.
- Used MATLAB's Parallel Computing Toolbox as the host environment to launch this kernel.
- Evaluated alternative computational and kernel architectures.
- Conducted performance profiling and numerical experiments on NVIDIA Tesla K40 hardware.
- Achieved approximately 30× acceleration against the MATLAB CPU implementation baseline (R2012a).

### 2015 — Source code publication

- Historical source code committed to GitHub on 8 May 2015.

### Subsequent development
Changes log:
* 2013-2014: Wrote MC kernel for CUDA using Matlab Parallel toolbox as driver
* Pushed code to github (8 May 2015 commit)
* Cleaned up the CUDA code.
* Set up a Docker-based NVIDIA CUDA compilation environment for AWS (2022).
* Attempted to use AWS GPU instances (failed because the AWS instance did not have the GPU in 2022).
* Investigated GPU execution environments on AWS and Google Cloud (failed to run attempted GCP instances).
* Developed a native CUDA/C++ host driver as an alternative to MATLAB.
* Change of default branch
* Expanded technical documentation (updated README; 2026).

## Next steps
* Reevaluate on Cloud (Digital Ocean, GCP, Paperspace, etc) using the modern Terraform.
* Systematic measurement to check if `20×` was an underestimation of speedup. To measure GPU utilisation.
* Measuring against newer GPUs.
* If it turned out that cores were not utilised effectively and efficiently, new directions for further performance optimisation.

## Technical Areas

Scientific computing · Numerical integration · Computational statistics · Monte Carlo methods · Elliptical copulas · GPU computing · CUDA kernel engineering · Parallel algorithms · HPC · Performance profiling · Synchronisation barriers · Numerical optimisation

## References

1. Genz, A. (1992). *Numerical Computation of Multivariate Normal Probabilities*. Journal of Computational and Graphical Statistics, 1(2), 141–149.
   https://doi.org/10.1080/10618600.1992.10477010

2. Genz, A. and Bretz, F. (1999). *Numerical Computation of Multivariate t-Probabilities with Application to Power Calculation of Multiple Contrasts*. Journal of Statistical Computation and Simulation, 63(4), 103–117.
   https://doi.org/10.1080/00949659908811962

## Author

Sohail Siadatnejad, PhD
