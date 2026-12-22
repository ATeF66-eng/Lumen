"""Build the TensorRT engines used by live detection. Run again after changing a live model.

Each engine takes about four to five minutes on a laptop GPU. Existing engines are kept.
Stop live detection first: the build needs the GPU.
"""

from __future__ import annotations

from time import perf_counter

from lumen.dashboard.usb_camera import _live_config, live_input_shapes, load_live_models
from lumen.perception.tensorrt import build_engine, engine_path


def main() -> None:
    config = _live_config().config
    models = load_live_models(config)
    for role, shape in live_input_shapes(config).items():
        backend = getattr(models, role)
        path = engine_path(backend, shape)
        if path is not None and path.is_file():
            print(f"{role}: ready ({path.name})", flush=True)
            continue
        print(f"{role}: building…", flush=True)
        started = perf_counter()
        path = build_engine(backend, shape)
        print(f"{role}: built {path.name} in {perf_counter() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
