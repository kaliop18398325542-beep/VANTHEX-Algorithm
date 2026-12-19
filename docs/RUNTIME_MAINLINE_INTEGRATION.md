# Mainline runtime integration

The runtime batch adds a lifecycle-managed assistant runtime, explicit memory
and task-planning primitives, semantic retrieval, graph pipeline registration,
model profiles, weight/config manifests, optional PyTorch training and
inference backends, incremental KV-cache support, tokenizer and teacher-data
tools.

The JSON files under `configs/` describe model architectures, tensor layouts
and initialization profiles. They are not a claim that a 700 MB pretrained
checkpoint or trained language capability is present in this repository.
