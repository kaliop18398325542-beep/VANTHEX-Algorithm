"""Independent format, model-layout and initialization check."""
import argparse
from pathlib import Path

import numpy as np
from safetensors import safe_open

from vanthex_algorithm.training.model_profile import sequence_parameter_layout
from vanthex_algorithm.training.parameter_layout import validate_safetensors_model_checkpoint
from vanthex_algorithm.training.profiles import get_model_profile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    dims = get_model_profile("600mb")
    summary = validate_safetensors_model_checkpoint(args.directory, dims)
    if summary["shard_count"] != 1:
        raise ValueError("expected a single shard")
    with safe_open(args.directory / "model-00001-of-00001.safetensors", framework="np") as f:
        specs = sequence_parameter_layout(dims)
        if set(f.keys()) != {spec.name for spec in specs} or f.metadata().get("trained") != "false":
            raise ValueError("invalid tensor names or initialization metadata")
        for spec in specs:
            array = f.get_tensor(spec.name)
            if array.shape != spec.shape or array.dtype != np.float16 or not np.isfinite(array).all():
                raise ValueError(f"invalid tensor {spec.name}")
            if spec.name.endswith(".gamma"):
                valid = np.all(array == 1)
            elif spec.name.endswith((".beta", ".bias")):
                valid = np.all(array == 0)
            else:
                valid = 0.001 < np.std(array, dtype=np.float64) < 0.04
            if not valid:
                raise ValueError(f"invalid initialization statistics: {spec.name}")
    print(summary)


if __name__ == "__main__":
    main()
