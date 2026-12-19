# VANTHEX 600 MB initialization checkpoint

This is the untrained causal sequence architecture (12 layers, 20 heads,
294,819,840 parameters). The FP16 payload is 589,639,680 bytes and the
complete Safetensors file is 589,862,480 bytes. It is not a pretrained
language model and does not include optimizer or multimodal encoder weights.

The repository tracks configuration and checksums. The binary and its model
index are intended to be published as GitHub Release assets under
`initialization-600mb-v1` by the initialization workflow, rather than as
ordinary Git blobs. Until that release succeeds, regenerate locally:

```sh
python -m pip install -e '.[weights]'
python -m pip install numpy==2.3.5
vanthex-generate-weights --profile 600mb --backend numpy --seed 20261219 \
  --shard-bytes 600000000 --chunk-values 262144 --output ./checkpoint
python tools/verify_initialization_600mb.py ./checkpoint
(cd checkpoint && sha256sum -c ../weights/initialization-600mb/SHA256SUMS)
```

The exact checksum is verified on Linux x86_64 with NumPy 2.3.5; should a
different platform or NumPy build produce a different digest, do not publish
that binary under the same immutable release identifier.
