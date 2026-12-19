# AI Core mainline integration

AI Core M1 adds model-agnostic algorithm contracts and a registry, CPU reference
training primitives (losses, SGD/AdamW, reverse-mode autodiff, mini-batching,
training loop and checkpoints), 3D spatial primitives (KD-tree, voxel
occupancy, SO(3)/SE(3) transforms), and audio DSP front ends (STFT and HTK Mel).

These components are algorithm foundations only. They do not constitute a
pretrained model, GPU training backend, full SLAM stack, ASR system, or
production multimodal runtime.
