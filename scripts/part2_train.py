"""Reuse the saved i3dgs driver with personal paths and reconstruction diagnostics."""
import json
from pathlib import Path
import sys
from time import perf_counter
from collections import Counter
import faulthandler
from io import BytesIO

root = Path(__file__).resolve().parents[1]
run = Path(sys.argv[sys.argv.index("-m") + 1])
source = (root / "baseline/teammate/smoke_driver.py").read_text()
source = source.replace("root = Path('/hpc/home/aiaa3201_001/aiaa3201_phase2')", f"root = Path({str(root)!r})")
source = source.replace("os.chdir(root / 'src/i3dgs')", "os.chdir(out_dir)")
source = source.replace("start = time.perf_counter()", "install_diagnostics(ReconstructionTask)\nstart = time.perf_counter()")
source = source.replace("'gpu':torch.cuda.get_device_name(0)", "'torch_peak_reserved_gib':torch.cuda.max_memory_reserved()/1024**3,\n          'gpu': torch.cuda.get_device_name(0)")
events = {"bootstrap": [], "incremental_outcomes": {}, "status": "failed"}
counts = Counter()
state = {}


def install_diagnostics(task):
    import torch

    original_jit_load = torch.jit.load

    def buffered_jit_load(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and str(file).startswith("models/cache/"):
            print(f"Reading model cache {file}", flush=True)
            file = BytesIO(Path(file).read_bytes())
        return original_jit_load(file, *args, **kwargs)

    torch.jit.load = buffered_jit_load
    torch.cuda.reset_peak_memory_stats()
    state["started"] = perf_counter()
    original_init = task.__init__
    original_bootstrap = task._process_bootstrap_frame
    original_incremental = task.incremental_recons

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        state["task"] = self

    def bootstrap(self, image, info, desc_kpts, vpr_feature, frameID, pbar):
        pending = self._recon_bootstrap_keyframe_dicts is not None
        result = original_bootstrap(self, image, info, desc_kpts, vpr_feature, frameID, pbar)
        if pending and self._recon_bootstrap_keyframe_dicts is None:
            events["bootstrap"].append({"input_index": frameID, "image": info["name"],
                                        "keyframes": len(self.scene_model.keyframes)})
        return result

    def incremental(self, *args, **kwargs):
        result = original_incremental(self, *args, **kwargs)
        counts["accepted" if result[0] else str(result[1])] += 1
        return result

    task.__init__ = init
    task._process_bootstrap_frame = bootstrap
    task.incremental_recons = incremental


try:
    faulthandler.dump_traceback_later(90, repeat=True)
    exec(compile(source, "personal_smoke_driver.py", "exec"),
         {"__name__": "__main__", "out_dir": run, "install_diagnostics": install_diagnostics})
    events["status"] = "completed"
except BaseException as exc:
    events["error"] = f"{type(exc).__name__}: {exc}"
    raise
finally:
    faulthandler.cancel_dump_traceback_later()
    if "started" in state:
        import torch

        events["attempt_seconds"] = perf_counter() - state["started"]
        events["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        events["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    if "task" in state:
        task = state["task"]
        events["input_images"] = len(task.dataset)
        events["registered_keyframes"] = len(task.scene_model.keyframes)
    events["incremental_outcomes"] = dict(counts)
    (run / "reconstruction_diagnostics.json").write_text(json.dumps(events, indent=2) + "\n")
