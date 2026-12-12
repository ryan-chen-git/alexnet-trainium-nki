# alexnet-trainium-nki
Hand-optimized AlexNet inference kernels for AWS Trainium2 in NKI: 2.49x faster than the baseline, with 17 kernel calls fused into 1.

## Results

| | Baseline | Final |
|---|---|---|
| Latency for one image | 2.82 ms | 1.15 ms |
| Kernel calls per image | 17 | 1 |
| Speedup | 1.00x | 2.49x |

The faster version returns the same scores as the baseline, to within a tolerance of 2e-5.

## Background

The model is an AlexNet classifier that takes one 224 by 224 RGB image and returns eleven scores. It runs on one Trainium2 core as a set of kernels written in NKI, the Neuron Kernel Interface from the AWS Neuron SDK.

A kernel on Trainium2 manages its own memory. Whole tensors sit in HBM, the large memory off the core. To work on them, a kernel loads tiles into SBUF, a small and fast memory on the core, and the Tensor Engine multiplies those tiles and adds up the results in PSUM. Each multiply has size limits (128 values deep, 128 columns on one side and 512 on the other), so the tile shapes decide how many multiplies and loads a layer needs.

Latency is the time for one image to go through the whole model, from the input already on the device to the eleven scores. It includes the time the host spends starting each kernel, which is why the number of kernel calls matters.

## What I did

- Sized the matrix multiplies to use the full width the Tensor Engine allows, which removed most of the multiplies in the conv and dense layers.
- Built the padded inputs in on-chip memory, so the separate pad calls and the extra loads from HBM went away.
- Fused the whole model into a single kernel call, because once the kernels were short the boundaries between calls cost more than the work inside them.

## Why the files are unreadable

The files contain material that is sensitive to UC Berkeley and AWS, so everything except this README is encrypted with [git-crypt](https://github.com/AGWA/git-crypt). The file names and the commit history are visible, but the contents are not.

## Layout

- `kernels/` holds the NKI kernels. `kernels/fused.py` is the final one-call version.
- `model.py` calls the kernels.
