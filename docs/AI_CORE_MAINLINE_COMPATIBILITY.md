# AI Core mainline compatibility

The compact autograd training path is namespaced through `AutogradTensor`,
`AutogradSGD`, `core_loop`, and `core_checkpoint`. This keeps the existing
sequence model tensor, optimizers, checkpoints and Torch backend intact.

The spatial API keeps the established `KDTree3D` and adds the separate
k-nearest implementation as `MultiNeighborKDTree3D`. Audio DSP is exported
alongside the existing VAD interface.
