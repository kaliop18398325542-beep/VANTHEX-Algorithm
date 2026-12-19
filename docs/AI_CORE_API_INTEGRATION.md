# AI Core integration notes

The original multimodal training package remains available under its existing
names. The compact autograd backend is exposed with explicit `AutogradTensor`
and `AutogradSGD` aliases to avoid shadowing the established tensor and
optimizer APIs. Its checkpoint and loop are isolated as `core_checkpoint`
and `core_loop`.

The original 3D KD-tree remains `KDTree3D`; the k-nearest index implementation
is exposed separately as `MultiNeighborKDTree3D`. Audio DSP exports are added
alongside the existing VAD and signal adapters.
