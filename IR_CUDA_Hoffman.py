#!/usr/bin/env python3
# new_bench.py — single-file CLI version with automatic benchmarking

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import os
import time
import statistics

sys.path.append('/home/goldan/Desktop/Soroush/Test_drjit_New_version/pypet')
# sys.path.append('/home/goldan/Desktop/share/IPT_recon/Python')

# -------------------------
# Imports
# -------------------------
import drjit as dr
from drjit.auto.ad import (
    Float, Array3f, TensorXf, Texture3f, ArrayXf, UInt32, Array2u, Float64, PCG32, Array1f
)

# from drjit.llvm.ad import Float, Array3f, TensorXf, Texture3f, ArrayXf, UInt64, Array2u, Float64

import pypet
from pypet.samplers import SobolSampler
from pypet.optimizers import LBFGS
from pypet.dda_gaussian_final import dda_gaussian
from pypet.morton import to_morton_layout

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import collections as mc
import matplotlib.patches as patches
from tqdm import tqdm

import h5py
from scipy.io import loadmat, savemat


# -------------------------
# CLI
# -------------------------
def parse_args(argv=None):
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Run the script with automatic benchmarking."
    )
    p.add_argument("--sinogram", type=Path, default=here / "Big_sinogram_filtered_pix_1_imgdim_200.mat",
                   help="Path to Big_sinogram_filtered_pix_1_imgdim_200.mat")
    p.add_argument("--saved-indices", type=Path, default=here / "saved_indices_pix_1_imgdim_200.mat",
                   help="Path to saved_indices_pix_1_imgdim_200.mat")
    p.add_argument("--norm-map", type=Path, default=here / "Norm_map_filtered_pix_1_imgdim_200.mat",
                   help="Path to Norm_map_filtered_pix_1_imgdim_200.mat")
    p.add_argument("--geom-file", type=Path, default=here / "D15_CrystalPos_Angle_16CrystalRing.mat",
                   help="Path to geometry .mat (crystal positions/angles)")

    p.add_argument("--pixel-size", type=str, default="0.5,0.5,0.5",
                   help="Pixel size in mm as 'z,y,x' (default: 0.5,0.5,0.5)")
    p.add_argument("--image-dim", type=str, default="400,56,400",
                   help="Image dimensions as 'z,y,x' (default: 400,56,400)")
    p.add_argument("--t-res", type=float, default=350e-12,
                   help="Timing resolution (s), default 350e-12")
    p.add_argument("--bin-num", type=int, default=11,
                   help="Number of TOF bins, default 11")
    p.add_argument("--bin-size", type=float, default=96e-12,
                   help="TOF bin size (s), default 96e-12")

    p.add_argument("--out-dir", type=Path, default=here / "outputs",
                   help="Output directory (default: ./outputs next to script)")
    p.add_argument("--run-name", type=str, default="run_test",
                   help="Subfolder name under out-dir (default: run_test)")

    p.add_argument("--iters", type=int, default=80,
                   help="Number of reconstruction iterations (default: 80)")
    p.add_argument("--save-every", type=int, default=10,
                   help="Save reconstructed image every N iterations (default: 10)")

    p.add_argument("--render-bench-repeats", type=int, default=5,
                   help="Number of isolated render() benchmark repeats after warmup (default: 5)")
    p.add_argument("--warmup-renders", type=int, default=1,
                   help="Number of warmup render() calls before isolated render benchmark (default: 1)")
    p.add_argument("--drjit-log-level", type=int, default=0,
                   help="Dr.Jit log level. Use 0 for clean benchmarking, 3 for verbose kernel logs (default: 0)")
    p.add_argument("--print-kernel-breakdown", action="store_true",
                   help="Print detailed kernel history summaries for sensitivity, render, and each iteration")

    return p.parse_args(argv)


# -------------------------
# Main
# -------------------------
def main(argv=None) -> int:
    program_t0 = time.perf_counter()
    args = parse_args(argv)
    here = Path(__file__).resolve().parent

    # Resolve to absolute paths
    sinogram_path = args.sinogram if args.sinogram.is_absolute() else (here / args.sinogram)
    saved_idx_path = args.saved_indices if args.saved_indices.is_absolute() else (here / args.saved_indices)
    norm_map_path  = args.norm_map if args.norm_map.is_absolute() else (here / args.norm_map)
    geom_path      = args.geom_file if args.geom_file.is_absolute() else (here / args.geom_file)

    # Parse comma-separated vectors
    def _parse_vec3(s: str, typ=float):
        z, y, x = (typ(v.strip()) for v in s.split(","))
        return [z, y, x]

    pixel_size = _parse_vec3(args.pixel_size, float)     # [z,y,x]
    image_dim  = _parse_vec3(args.image_dim, int)        # [z,y,x]

    # Keep Dr.Jit log level configurable.
    # For benchmarking, 0 is cleaner than 3.
    dr.set_log_level(args.drjit_log_level)

    # -------------------------
    # File loading benchmark
    # -------------------------
    load_t0 = time.perf_counter()

    N = h5py.File(sinogram_path, 'r')
    gt_map_orig = np.array(N['LOR_map_filtered'], dtype=np.float32)
    gt_map_orig = ArrayXf(gt_map_orig)
    N.close()

    N = h5py.File(saved_idx_path, 'r')
    subset = UInt32(N['saved_indices'][()].ravel())
    N.close()

    N = h5py.File(norm_map_path, 'r')
    norm_map_orig = np.array(N['Norm_map_filtered'], dtype=np.float32).ravel()
    norm_map_orig = Float(norm_map_orig)
    N.close()

    M = h5py.File(geom_path, 'r')
    p_c = Array3f(
        M['crystal_center_transy'][()].ravel(),
        M['crystal_center_transz'][()].ravel(),
        M['crystal_center_transx'][()].ravel()
    )
    p_a = Float(M['crystal_angle'][()].ravel())
    M.close()

    load_t1 = time.perf_counter()

    crystal_num = 640 * 16

    # Pixel position range in render function
    image_range_z = pixel_size[0] * image_dim[0]
    image_range_y = pixel_size[1] * image_dim[1]
    image_range_x = pixel_size[2] * image_dim[2]

    # ====================
    # Define parameters
    # ====================
    t_res = args.t_res               # seconds
    c = 3e11                         # mm/s
    bin_num = args.bin_num
    bin_size = args.bin_size
    t_std = (t_res * c) / (2 * dr.sqrt(2 * dr.log(2)))   # mm

    bin_size_dist = bin_size * c     # mm
    n_samples = 1

    bin_offset = (bin_num - 1) / 2 * bin_size_dist
    bin_spacing = -bin_size_dist

    print("Loaded:")
    print(f"  sinogram : {sinogram_path.name}")
    print(f"  indices  : {saved_idx_path.name}")
    print(f"  norm_map : {norm_map_path.name}")
    print(f"  geometry : {geom_path.name}")
    print("Settings:")
    print(f"  pixel_size [z,y,x]  = {pixel_size}")
    print(f"  image_dim  [z,y,x]  = {image_dim}")
    print(f"  ranges (mm) [z,y,x] = {[image_range_z, image_range_y, image_range_x]}")
    print(f"  TOF: t_res={t_res} s, bin_num={bin_num}, bin_size={bin_size} s")
    print(f"  t_std (mm)          = {float(t_std):.5f}")
    print(f"  bin_num             = {bin_num}")
    print(f"  n_samples           = {n_samples}")
    print(f"  load/setup wall     = {load_t1 - load_t0:.6f} s")

    # ===========================
    # --- Monte Carlo setup -----
    # ===========================
    crystal_id = dr.arange(UInt32, crystal_num)
    crystal_pairs = Array2u(dr.meshgrid(crystal_id, crystal_id))

    crystal_pairs_subset = dr.gather(Array2u, crystal_pairs, subset)

    p0_c = dr.gather(Array3f, p_c, crystal_pairs_subset[0])
    p0_a = dr.gather(Float,   p_a, crystal_pairs_subset[0])
    p1_c = dr.gather(Array3f, p_c, crystal_pairs_subset[1])
    p1_a = dr.gather(Float,   p_a, crystal_pairs_subset[1])

    def sensor_position_sample(p: Array3f, angle: Float, sampler) -> Array3f:
        rand_num_x = (sampler.next_float32() - 0.5) * 1.5
        rand_num_y = (sampler.next_float32() - 0.5) * 1.5
        rand_num_z = sampler.next_float32() * 0.1

        s, c0 = dr.sincos(angle)
        p = p + Array3f(
            dr.fma(rand_num_x, s,   rand_num_z * c0),
            rand_num_y,
            dr.fma(rand_num_x, c0, - rand_num_z * s)
        )
        return p

    grid_bounds = Array3f(image_range_z * .5, image_range_y * .5, image_range_x * .5)

    def render(state: TensorXf, seed: int) -> Float:
        # Convert tensor to Morton layout for better memory locality
        vol_shape = state.shape
        state_morton, _, _ = to_morton_layout(state)

        def body(i, accum, state_morton):
            sampler.reset(index=i, seed=seed)
            p0 = sensor_position_sample(p0_c, p0_a, sampler)
            p1 = sensor_position_sample(p1_c, p1_a, sampler)
            dda = dda_gaussian(t_std, bin_offset, bin_spacing, bin_num)
            accum += dda.integrate(
                ray_o=p1,
                ray_d=p0 - p1,
                ray_max=Float(1),
                grid_min=-grid_bounds,
                grid_max=grid_bounds,
                vol_morton=state_morton,
                vol_shape=vol_shape
            )
            return i + 1, accum, state_morton

        i = UInt32(0)
        accum = dr.zeros(dtype=ArrayXf, shape=(bin_num, len(subset)))
        if n_samples == 1:
            i, accum, state_morton = body(i, accum, state_morton)
        else:
            i, accum, state_morton = dr.while_loop(
                state=(i, accum, state_morton),
                cond=lambda i, accum, state_morton: i < n_samples,
                body=body,
                max_iterations=-1)

        result = accum * dr.rcp(norm_map_orig * n_samples)
        result = dr.select(dr.isnan(result) | dr.isinf(result), 0, result)
        return result

    def MLEM_Loss(state, seed, regularizer=0):
        val = render(state, seed)

        # Fixed gt_map -> gt_map_orig for consistency
        if regularizer == 1:
            return dr.sum(-val + gt_map_orig * dr.log(val + 1e-12)) - 2 * dr.sum(dr.abs(state), axis=None)
        elif regularizer == 2:
            return dr.sum(-val + gt_map_orig * dr.log(val + 1e-12)) - 4e-3 * dr.sum(state * state, axis=None)
        else:
            t = dr.log(val)
            t = dr.select(dr.isnan(t) | dr.isinf(t), 0, t)
            return dr.sum(-val + gt_map_orig * t, axis=0)

    def At_x(x, i=0):
        a = dr.ones(TensorXf, shape=tuple(image_dim))
        dr.enable_grad(a)
        y = render(a, i)
        y = dr.select(dr.isnan(y) | dr.isinf(y), 0, y)
        dr.backward_from(y * x)
        return a.grad

    def gaussian(x: float) -> float:
        sigma = sigma_pix
        return dr.exp(-0.5 * (x * dr.rcp(sigma)) ** 2)

    def At_x_PSF(i=0):
        a = dr.ones(TensorXf, shape=tuple(image_dim))
        dr.enable_grad(a)
        b = dr.convolve(a, filter=gaussian, filter_radius=3.5)
        y = render(b, i)
        dr.backward(y)
        return a.grad

    FWHM = 1.5
    sigma_pix = FWHM / (2 * dr.sqrt(2 * dr.log_two) * pixel_size[0])

    sampler = SobolSampler(scramble_mode=SobolSampler.ScrambleMode.NONE)

    # -------------------------
    # Benchmark helpers
    # -------------------------
    def _force_eval_and_sync(out):
        if isinstance(out, (tuple, list)):
            dr.eval(*out)
        else:
            dr.eval(out)
        dr.sync_thread()

    def _jit_events_only(hist):
        return [k for k in hist if str(k.get("type", "")).endswith("JIT")]

    def _kernel_stats(hist):
        jit = _jit_events_only(hist)
        exec_ms = sum(float(k.get("execution_time") or 0.0) for k in jit)
        codegen_ms = sum(float(k.get("codegen_time") or 0.0) for k in jit)
        backend_ms = sum(float(k.get("backend_time") or 0.0) for k in jit)
        return {
            "total_events": len(hist),
            "jit_kernels": len(jit),
            "exec_ms": exec_ms,
            "codegen_ms": codegen_ms,
            "backend_ms": backend_ms,
        }

    def _print_kernel_stats(label, stats):
        print(
            f"[{label}] events={stats['total_events']}, "
            f"jit_kernels={stats['jit_kernels']}, "
            f"device_exec={stats['exec_ms']:.3f} ms, "
            f"codegen={stats['codegen_ms']:.3f} ms, "
            f"backend_compile={stats['backend_ms']:.3f} ms"
        )

    def timed_wall_and_kernel_history(fn, label, print_breakdown=False):
        t0 = time.perf_counter()
        with dr.scoped_set_flag(dr.JitFlag.KernelHistory):
            out = fn()
            _force_eval_and_sync(out)
        wall_s = time.perf_counter() - t0
        hist = dr.kernel_history()   # returns and clears
        stats = _kernel_stats(hist)
        if print_breakdown:
            _print_kernel_stats(label, stats)
        print(f"[{label}] wall = {wall_s:.6f} s")
        return out, wall_s, hist, stats

    # -------------------------
    # Sensitivity benchmark
    # -------------------------
    sens_img, sens_wall_s, sens_hist, sens_stats = timed_wall_and_kernel_history(
        lambda: At_x_PSF(i=0),
        label="sensitivity_image",
        print_breakdown=args.print_kernel_breakdown
    )

    losses_mlem = []

    # For MLEM method, the initial guess cannot be 0
    state_val = dr.zeros(TensorXf, shape=tuple(image_dim)) + 1e-12
    compute_loss = True
    dr.make_opaque(state_val)

    # -------------------------
    # Warmup render benchmark
    # -------------------------
    warmup_wall_times = []
    warmup_device_ms = []

    for r in range(args.warmup_renders):
        _, wall_s, hist, stats = timed_wall_and_kernel_history(
            lambda: render(state_val, 1000 + r),
            label=f"warmup_render_{r+1}",
            print_breakdown=args.print_kernel_breakdown
        )
        warmup_wall_times.append(wall_s)
        warmup_device_ms.append(stats["exec_ms"])

    # -------------------------
    # Isolated render benchmark
    # -------------------------
    render_wall_times = []
    render_device_ms = []
    render_codegen_ms = []
    render_backend_ms = []

    for r in range(args.render_bench_repeats):
        _, wall_s, hist, stats = timed_wall_and_kernel_history(
            lambda: render(state_val, 2000 + r),
            label=f"render_bench_{r+1}",
            print_breakdown=args.print_kernel_breakdown
        )
        render_wall_times.append(wall_s)
        render_device_ms.append(stats["exec_ms"])
        render_codegen_ms.append(stats["codegen_ms"])
        render_backend_ms.append(stats["backend_ms"])

    n_lors = len(subset)
    n_lor_bins = n_lors * bin_num

    render_wall_median_s = statistics.median(render_wall_times)
    render_device_median_ms = statistics.median(render_device_ms)
    render_per_lor_us = (render_device_median_ms * 1000.0) / n_lors
    render_per_lor_bin_us = (render_device_median_ms * 1000.0) / n_lor_bins

    # -------------------------
    # Reconstruction loop benchmark
    # -------------------------
    image = []
    iter_wall_times = []
    iter_device_ms = []
    iter_codegen_ms = []
    iter_backend_ms = []

    recon_t0 = time.perf_counter()

    for opt_it in tqdm(range(1, args.iters + 1)):
        def one_iteration():
            nonlocal state_val

            dr.enable_grad(state_val)
            blurred_img = dr.convolve(state_val, filter=gaussian, filter_radius=3.5)
            dr.eval(blurred_img)

            loss = MLEM_Loss(blurred_img, opt_it, regularizer=0)

            if compute_loss:
                loss_sum = dr.sum(loss, mode='symbolic')
            else:
                loss_sum = None

            dr.backward(loss)
            dr.eval(loss_sum, state_val.grad)

            state_temp = state_val + (state_val * dr.rcp(sens_img)) * state_val.grad
            state_val = dr.detach(dr.select(dr.isinf(state_temp) | dr.isnan(state_temp), 0, state_temp))
            dr.eval(state_val)

            if loss_sum is not None:
                losses_mlem.append(loss_sum.item())

            if args.save_every > 0 and opt_it % args.save_every == 0:
                image.append(state_val)

            return state_val

        _, wall_s, hist, stats = timed_wall_and_kernel_history(
            one_iteration,
            label=f"iter_{opt_it}",
            print_breakdown=args.print_kernel_breakdown
        )
        iter_wall_times.append(wall_s)
        iter_device_ms.append(stats["exec_ms"])
        iter_codegen_ms.append(stats["codegen_ms"])
        iter_backend_ms.append(stats["backend_ms"])

    recon_wall_s = time.perf_counter() - recon_t0

    print(losses_mlem)

    # -------------------------
    # Save outputs
    # -------------------------
    save_t0 = time.perf_counter()
    save_path = args.out_dir if args.out_dir.is_absolute() else (here / args.out_dir)
    save_name = args.run_name
    os.makedirs(str(save_path / save_name), exist_ok=True)

    if len(image) == 0:
        image.append(state_val)

    savemat(str(save_path / save_name / "Reconstructed_image_SSS.mat"), {'img': image[-1]})
    savemat(str(save_path / save_name / "Sensitivity_image_SSS.mat"), {'img': sens_img})
    save_wall_s = time.perf_counter() - save_t0

    total_wall_s = time.perf_counter() - program_t0

    # -------------------------
    # Benchmark summary
    # -------------------------
    print("\n================ BENCHMARK SUMMARY ================")
    print(f"Load/setup wall time              : {load_t1 - load_t0:.6f} s")
    print(f"Sensitivity wall time             : {sens_wall_s:.6f} s")
    print(f"Sensitivity device exec time      : {sens_stats['exec_ms']:.3f} ms")
    print(f"Sensitivity JIT kernels           : {sens_stats['jit_kernels']}")
    if args.warmup_renders > 0:
        print(f"Warmup render median wall time    : {statistics.median(warmup_wall_times):.6f} s")
        print(f"Warmup render median device time  : {statistics.median(warmup_device_ms):.3f} ms")
    print(f"Render median wall time           : {render_wall_median_s:.6f} s")
    print(f"Render median device exec time    : {render_device_median_ms:.3f} ms")
    print(f"Render median codegen time        : {statistics.median(render_codegen_ms):.3f} ms")
    print(f"Render median backend compile time: {statistics.median(render_backend_ms):.3f} ms")
    print(f"Render LORs per call              : {n_lors}")
    print(f"Render LOR-bins per call          : {n_lor_bins}")
    print(f"Device time per LOR               : {render_per_lor_us:.6f} us")
    print(f"Device time per LOR-bin           : {render_per_lor_bin_us:.6f} us")
    print(f"Iteration 1 wall time             : {iter_wall_times[0]:.6f} s")
    if len(iter_wall_times) > 1:
        print(f"Steady-state iter median wall     : {statistics.median(iter_wall_times[1:]):.6f} s")
        print(f"Steady-state iter median device   : {statistics.median(iter_device_ms[1:]):.3f} ms")
    print(f"All-iter median wall time         : {statistics.median(iter_wall_times):.6f} s")
    print(f"All-iter median device exec time  : {statistics.median(iter_device_ms):.3f} ms")
    print(f"Reconstruction loop wall time     : {recon_wall_s:.6f} s")
    print(f"Save/output wall time             : {save_wall_s:.6f} s")
    print(f"Total script wall time            : {total_wall_s:.6f} s")
    print("==================================================\n")

    print(f"[DONE] Saved to: {save_path / save_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
