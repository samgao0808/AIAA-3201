"""Run the Re10k-1 budget diagnostic without interrupting native optimizer state."""
from collections import Counter
from io import BytesIO
import faulthandler
import json
from math import hypot
import os
from pathlib import Path
import random
import socket
import sys
import threading
from time import perf_counter

import numpy as np
import torch

from args import get_args
from scene.optimizers import SparseGaussianAdam
from scene.scene_model import SceneModel
from train import ReconstructionTask


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def rng_state(scene):
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state(),
        scene.gs_rng.get_state(),
    )


def assert_same_rng(before, after):
    assert before[0] == after[0]
    np.testing.assert_equal(before[1], after[1])
    assert all(torch.equal(a, b) for a, b in zip(before[2:], after[2:]))


def keyframe_names(scene):
    return [kf.info["name"] for kf in scene.keyframes]


def export_for_render(scene, path, updates):
    """Write the standard render format from live tensors without changing the cut."""
    path.mkdir()
    scene.hierarchy.save_ply(str(path / "hierarchy.ply"))
    assert (path / "hierarchy.ply").stat().st_size > 1000
    write_json(path / "metadata.json", {
        "num keyframes": len(scene.keyframes),
        "gaussian_updates": updates,
        "config": {
            "width": scene.width,
            "height": scene.height,
            "sh_degree": scene.max_sh_degree,
            "num_neighbors_for_hierarchy": scene.hierarchy.num_neighbors_for_hierarchy,
            "f": scene.f.item(),
        },
        "keyframes": [kf.to_json() for kf in scene.keyframes],
    })


class BudgetDiagnostic(ReconstructionTask):
    def __init__(self, args, arm, thread_errors, protocol):
        super().__init__(args)
        self.output = Path(args.model_path)
        self.arm = arm
        self.protocol = protocol
        self.thread_errors = thread_errors
        self.bootstrap = None
        self.events = []
        self.incremental = Counter()
        self.reconstruction_counts_by_input = {}

    def initialize_modules(self):
        super().initialize_modules()
        if self.arm == "C":
            self.min_displacement = self.args.min_displacement * hypot(self.width, self.height)
        original_bootstrap = self.pose_initializer.initialize_bootstrap

        def initialize_bootstrap(keypoints, candidates, ordered):
            result = original_bootstrap(keypoints, candidates, ordered)
            self.events.append({
                "event": "bootstrap_pose_attempt",
                "ordered": bool(ordered),
                "candidate_names": [frame["info"]["name"] for frame in candidates],
                "outcome": "accepted" if result[0] is not None else "disconnected",
            })
            return result

        self.pose_initializer.initialize_bootstrap = initialize_bootstrap

    def update_pbar(self, pbar, metrics, runtimes, shelf_dicts, kf_stats, frameID):
        scene = self.scene_model
        if scene.keyframes:
            self.reconstruction_counts_by_input[frameID] = (
                len(scene.keyframes), getattr(scene.gaussian_optimizer, "diagnostic_updates", 0)
            )
        return super().update_pbar(pbar, metrics, runtimes, shelf_dicts, kf_stats, frameID)

    def _process_bootstrap_frame(self, image, info, desc_kpts, vpr_feature, frameID, pbar):
        shelf_before = len(self._recon_bootstrap_keyframe_dicts)
        result = super()._process_bootstrap_frame(image, info, desc_kpts, vpr_feature, frameID, pbar)
        if self._recon_bootstrap_keyframe_dicts is None:
            self.bootstrap = {
                "input_index": frameID,
                "image": info["name"],
                "keyframes": keyframe_names(self.scene_model),
                "gaussian_updates": self.scene_model.gaussian_optimizer.diagnostic_updates,
            }
            outcome = "initialized"
        elif len(self._recon_bootstrap_keyframe_dicts) > shelf_before:
            outcome = "buffered"
        else:
            outcome = "displacement_redundant"
        self.events.append({"event": "bootstrap_input", "input_index": frameID,
                            "image": info["name"], "outcome": outcome})
        return result

    def _is_stationary_redundant(self, desc_kpts, info):
        result = super()._is_stationary_redundant(desc_kpts, info)
        if result:
            self.incremental["stationary_skip"] += 1
            self.events.append({"event": "stationary_skip", "image": info["name"]})
        return result

    def incremental_recons(self, image, info, *args, **kwargs):
        result = super().incremental_recons(image, info, *args, **kwargs)
        outcome = "accepted" if result[0] else str(result[1])
        self.incremental[outcome] += 1
        self.events.append({"event": "incremental_attempt", "image": info["name"], "outcome": outcome})
        return result

    def _process_incremental_frame(self, image, info, desc_kpts, vpr_feature, frameID, pbar):
        event_start = len(self.events)
        super()._process_incremental_frame(image, info, desc_kpts, vpr_feature, frameID, pbar)
        scene = self.scene_model
        name = info["name"]
        attempts = [event["outcome"] for event in self.events[event_start:]
                    if event["event"] == "incremental_attempt" and event["image"] == name]
        shelf = next((frame.get("reason") for frame in self._recon_shelf_dicts
                      if frame["info"]["name"] == name), None)
        outcome = attempts[-1] if attempts else shelf or "no_registration_attempt"
        self.events.append({
            "outcome": outcome, "event": "incremental_input", "image": info["name"], "input_index": frameID,
            "keyframes": len(scene.keyframes), "gaussian_updates": scene.gaussian_optimizer.diagnostic_updates,
        })

    def try_bootstrap_from_shelf(self, bootstrap_shelf, force=False):
        result = super().try_bootstrap_from_shelf(bootstrap_shelf, force)
        self.events.append({"event": "bootstrap_shelf_search", "shelf_size": len(bootstrap_shelf),
                            "force": force, "outcome": "candidate_set" if result is not None else "no_candidate_set"})
        return result

    def _finalize_reconstruction(self, reconstruction_time):
        scene = self.scene_model
        scene.join_optimization_thread()
        assert not self.thread_errors, self.thread_errors
        assert len(self.dataset) == self.protocol["input_count"] and self.bootstrap is not None
        assert [scene.width, scene.height] == self.protocol["input_image_size"]
        assert not any(kf.is_test for kf in scene.keyframes)
        opt = scene.gaussian_optimizer
        native = opt.diagnostic_updates
        native_calls = scene.diagnostic_calls
        assert 0 < native < 2000
        if self.arm == "B":
            assert native == 30
        native_peak_allocated = torch.cuda.max_memory_allocated() / 2**30
        native_peak_reserved = torch.cuda.max_memory_reserved() / 2**30
        native_draws = {kf.info["name"]: kf.num_steps for kf in scene.keyframes}
        assert sum(native_draws.values()) == native

        keyframes = keyframe_names(scene)
        before_poses = [kf.get_Rt().detach().clone() for kf in scene.keyframes]
        before_focals = [kf.f.item() for kf in scene.keyframes]
        hierarchy = scene.hierarchy
        node_counts = (hierarchy.cpu_nodes_count, hierarchy.active_gaussians_count)
        active_ids = hierarchy.id_in_hierarchy.clone()
        probabilities = scene.training_proba.clone()
        probabilities_before = probabilities.cpu().tolist()
        last_sample = scene.last_trained_id
        before_rng = rng_state(scene)
        export_for_render(scene, self.output / "native", native)
        assert_same_rng(before_rng, rng_state(scene))
        assert opt is scene.gaussian_optimizer and not scene.inference_mode
        assert torch.equal(probabilities, scene.training_proba) and scene.last_trained_id == last_sample

        pose_flags = [kf.optimize_pose for kf in scene.keyframes]
        keyframe_optimizers = [kf.optimizer for kf in scene.keyframes]
        torch.cuda.synchronize()
        print(f"{self.arm} continuing from {native} to 2000 optimizer updates", flush=True)
        start = perf_counter()
        scene.optimization_loop(2000 - native)
        torch.cuda.synchronize()
        continuation_seconds = perf_counter() - start
        print(f"{self.arm} finished continuation in {continuation_seconds:.2f} seconds", flush=True)
        assert opt is scene.gaussian_optimizer and opt.diagnostic_updates == 2000
        assert keyframe_names(scene) == keyframes
        assert node_counts == (hierarchy.cpu_nodes_count, hierarchy.active_gaussians_count)
        assert torch.equal(active_ids, hierarchy.id_in_hierarchy)
        assert torch.equal(probabilities, scene.training_proba)
        assert [kf.f.item() for kf in scene.keyframes] == before_focals
        assert [kf.optimize_pose for kf in scene.keyframes] == pose_flags
        assert all(kf.optimizer is saved for kf, saved in zip(scene.keyframes, keyframe_optimizers))
        pose_deltas = {kf.info["name"]: (kf.get_Rt().detach() - pose).abs().max().item()
                       for kf, pose in zip(scene.keyframes, before_poses)}
        assert torch.isfinite(scene.xyz).all()
        cumulative_draws = {kf.info["name"]: kf.num_steps for kf in scene.keyframes}
        assert sum(cumulative_draws.values()) == 2000
        export_for_render(scene, self.output / "continued", 2000)
        write_json(self.output / "diagnostic.json", {
            "arm": self.arm, "input_count": len(self.dataset), "min_displacement_px": self.min_displacement,
            "bootstrap": self.bootstrap, "incremental_outcomes": self.incremental,
            "remaining_shelf": {frame["info"]["name"]: frame.get("reason") for frame in self._recon_shelf_dicts},
            "keyframes": keyframes, "native_updates": native, "total_updates": opt.diagnostic_updates,
            "native_step_calls": native_calls, "total_step_calls": scene.diagnostic_calls,
            "empty_scene_early_returns": getattr(scene, "diagnostic_early_returns", 0),
            "same_optimizer": True, "snapshot_preserved_rng": True, "fixed_keyframes_and_topology": True,
            "native_pose_optimization_flags": dict(zip(keyframes, pose_flags)),
            "max_abs_w2c_change": pose_deltas,
            "native_sampling_weights": dict(zip(keyframes, probabilities_before)),
            "sampled_native": native_draws,
            "sampled_continuation": {name: cumulative_draws[name] - native_draws[name] for name in keyframes},
            "sampled_total": cumulative_draws, "cpu_nodes": node_counts[0], "active_gaussians": node_counts[1],
            "exported_nodes": node_counts[0] + int((active_ids == -1).sum()),
            "reconstruction_seconds": reconstruction_time, "continuation_seconds": continuation_seconds,
            "native_peak_allocated_gib": native_peak_allocated, "native_peak_reserved_gib": native_peak_reserved,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "gpu": torch.cuda.get_device_name(0), "events": self.events,
            "native_keyframes_and_updates_by_input": {
                i: {"keyframes": counts[0], "gaussian_updates": counts[1]}
                for i, counts in self.reconstruction_counts_by_input.items()
            },
        })


def main():
    arm = os.environ["RE10K_BUDGET_ARM"]
    assert arm in {"B", "C", "S"}
    args = get_args()
    assert args.test_hold == -1 and not args.use_colmap_poses and not args.eval_poses
    assert args.num_iterations == 30 and not args.save_at_finetune_epoch
    output = Path(args.model_path)
    prereg = json.loads((output.parent / "preregistration.json").read_text())
    project = Path(__file__).resolve().parents[1]
    if prereg["A"] is not None:
        baseline = json.loads((project / prereg["A"]["run"] / "arguments.json").read_text())
        assert {k: v for k, v in vars(args).items() if k != "model_path"} == {
            k: v for k, v in baseline.items() if k != "model_path"
        }
    else:
        assert arm == "S" and prereg["scene"] == "TnT-truck"
    write_json(output / "arguments.json", vars(args))
    os.chdir(output)
    socket.setdefaulttimeout(20)
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    torch.cuda.reset_peak_memory_stats()
    original_step = SparseGaussianAdam.step
    original_optimization_step = SceneModel.optimization_step
    original_load = torch.jit.load
    thread_errors = []
    original_thread_hook = threading.excepthook

    def count_step(self, visibility, count):
        original_step(self, visibility, count)
        self.diagnostic_updates = getattr(self, "diagnostic_updates", 0) + 1

    def count_optimization_step(self, *args, **kwargs):
        self.diagnostic_calls = getattr(self, "diagnostic_calls", 0) + 1
        if len(self.xyz) == 0:
            self.diagnostic_early_returns = getattr(self, "diagnostic_early_returns", 0) + 1
        return original_optimization_step(self, *args, **kwargs)

    def buffered_jit_load(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and str(file).startswith("models/cache/"):
            print(f"Reading model cache {file}", flush=True)
            file = BytesIO(Path(file).read_bytes())
        return original_load(file, *args, **kwargs)

    def record_thread_error(error):
        thread_errors.append(str(error.exc_value))
        original_thread_hook(error)

    SparseGaussianAdam.step = count_step
    SceneModel.optimization_step = count_optimization_step
    torch.jit.load = buffered_jit_load
    threading.excepthook = record_thread_error
    faulthandler.dump_traceback_later(120, repeat=True)
    start = perf_counter()
    task = BudgetDiagnostic(args, arm, thread_errors, prereg)
    frozen_split = json.loads((Path(args.source_path).parent / "split.json").read_text())
    images_key = "sparse" if arm == "S" else "train"
    assert task.dataset.image_name_list == frozen_split[images_key]
    task.run()
    write_json(output / "training_process.json", {"wall_seconds": perf_counter() - start})
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
