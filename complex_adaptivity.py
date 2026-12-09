"""Fixed/adaptive Euler on a stiff, heterogeneous, four-input heat system.

Run: OPENBLAS_NUM_THREADS=1 python complex_adaptivity.py
Requires report/requirements.txt. Results are saved under outputs/complex_adaptivity.
The reference is exact in time for the finite-dimensional FDM/BT models;
this experiment does not estimate the underlying PDE discretization error.
"""

import argparse
import csv
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import scipy.sparse as sp
from scipy.interpolate import interp1d
from scipy.linalg import eigh, qr
from threadpoolctl import threadpool_info, threadpool_limits

from helpers import balancing
from report.adaptive_time import WorkSolver


OUT = Path(__file__).resolve().parent / "outputs" / "complex_adaptivity"
TF = 40.
# Prescribed input jumps are supplied to BOTH integrators, not detected by
# consulting the reference. Every simulation starts with zero temperature.
PULSES = [(0.3, 0.305, [120., 0., 0., 0.]),
          (2., 2.025, [0., 80., 0., 0.]),
          (8., 8.15, [0., 0., 30., 0.]),
          (8.4, 8.41, [50., 0., 0., 80.]),
          (24., 24.4, [0., 0., -10., 20.])]


def heat_system(d):
    """Conservative centered differences for div(k grad T) - a(x,y) T + B u.

    Zero Dirichlet boundaries, k_x jumps by a factor of ten at x=0.5,
    k_y=0.008, positive heterogeneous reaction and four Gaussian sources.
    """
    h = 1 / (d+1)
    x = np.arange(1, d+1)*h
    X, Y = np.meshgrid(x, x)
    faces = (np.arange(d+1)+.5)*h
    kx = np.where(faces < .5, .005, .05)
    Tx = sp.diags([kx[1:-1]/h**2, -(kx[:-1]+kx[1:])/h**2,
                   kx[1:-1]/h**2], [-1, 0, 1], format="csc")
    Ty = .008/h**2 * sp.diags([np.ones(d-1), -2*np.ones(d), np.ones(d-1)],
                              [-1, 0, 1], format="csc")
    reaction = .015 + .08*np.exp(-((X-.6)**2+(Y-.6)**2)/.04)
    A = sp.kron(sp.eye(d), Tx) + sp.kron(Ty, sp.eye(d)) - sp.diags(reaction.ravel())
    locations = [(.23, .28, .04), (.72, .25, .065),
                 (.65, .72, .09), (.25, .72, .025)]
    B = np.column_stack([np.exp(-((X-cx)**2+(Y-cy)**2)/(2*width**2)).ravel()
                         for cx, cy, width in locations])
    return A.tocsc(), B, X, Y


def schedule():
    boundaries = sorted({0., TF, *[t for start, end, _ in PULSES for t in (start, end)]})
    segments = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        middle = (left+right)/2
        u = sum((np.array(value) for start, end, value in PULSES
                 if start < middle < end), np.zeros(4))
        segments.append((left, right, u))
    return segments


def validation_times(refinement=1):
    times = [np.linspace(0, TF, 2000*refinement+1)]
    for start, end, _ in PULSES:
        times.append(np.linspace(start, end, 40*refinement+1))
        times.append(end+np.geomspace(1e-6, min(5., TF-end), 80*refinement+1))
    return np.unique(np.concatenate(times))


def exact_reference(A, B, times, symmetric=False):
    """Analytic modal solution on each constant-input interval, no time steps."""
    if symmetric:
        values, vectors = eigh(A.toarray() if sp.issparse(A) else A)
        modal_B = vectors.T @ B
    else:
        values, vectors = np.linalg.eig(A)
        if np.linalg.cond(vectors) > 1e8:
            raise RuntimeError("Reduced eigensystem too ill-conditioned for this reference")
        modal_B = np.linalg.solve(vectors, B)
    assert np.max(values.real) < 0
    modes = np.empty((len(values), len(times)), dtype=np.result_type(values, vectors))
    state = np.zeros(len(values), dtype=modes.dtype)
    for left, right, u in schedule():
        force = modal_B @ u
        indices = np.flatnonzero((times >= left) & (times <= right))
        elapsed = times[indices]-left
        modes[:, indices] = (np.exp(values[:, None]*elapsed)*state[:, None]
                             + np.expm1(values[:, None]*elapsed)/values[:, None]*force[:, None])
        dt = right-left
        state = np.exp(values*dt)*state + np.expm1(values*dt)/values*force
    result = vectors @ modes
    if np.iscomplexobj(result):
        assert np.max(np.abs(result.imag)) < 1e-8 * max(1., np.max(np.abs(result.real)))
    return result.real, values


def integrate(A, B, *, dt=None, rtol=None, C=None, dyadic=False):
    """Same first-order backward Euler, fixed or controlled by step doubling.

    Common physical-field RMS control; for BT, ||C v||/sqrt(n) is computed
    using a precomputed QR factor to avoid reconstructing n field entries
    at every trial. The equivalent norm is used for full FDM.
    No step crosses a known input jump. No Richardson extrapolation.
    """
    adaptive = rtol is not None
    solver = WorkSolver(A)
    state = np.zeros(A.shape[0])
    times, states, attempts = [0.], [state.copy()], []
    if C is None:
        monitor = lambda v: np.linalg.norm(v)/np.sqrt(len(v))
    else:
        R = qr(C, mode="economic")[1]/np.sqrt(C.shape[0])
        monitor = lambda v: np.linalg.norm(R @ v)
    h = .01 if adaptive else dt
    accepted = rejected = 0
    for left, right, u in schedule():
        t = left
        force = B @ u
        while right-t > 1e-12:
            step = min(h, right-t)
            if adaptive:
                full = solver.solve(step, state+step*force)
                half = solver.solve(step/2, state+step/2*force)
                fine = solver.solve(step/2, half+step/2*force)
                scale = rtol*1e-3 + rtol*max(monitor(state), monitor(fine))
                eta = monitor(fine-full)/scale
                ok = bool(eta <= 1)
                attempts.append((t, step, eta, int(ok)))
                if ok:
                    times.extend([t+step/2, t+step])
                    states.extend([half.copy(), fine.copy()])
                    state = fine
                    t += step
                    accepted += 1
                else:
                    rejected += 1
                multiplier = 3. if eta == 0 else float(np.clip(.9/np.sqrt(eta), .2, 3.))
                h = step * (multiplier if ok else min(.9, multiplier))
                if dyadic:
                    # Restrict to .01 * 2**k so equal matrices recur and LU
                    # factors can be reused. Boundary-clipped steps remain
                    # exact; only the next proposed step is quantized.
                    h = .01 * 2.**np.floor(np.log2(h/.01))
            else:
                state = solver.solve(step, state+step*force)
                t += step
                times.append(t)
                states.append(state.copy())
                accepted += 1
            if solver.solves > 300000 or h < 1e-13:
                raise RuntimeError("Integration did not converge")
        # Snap the recorded endpoint to the prescribed jump (roundoff only).
        times[-1] = right
    return dict(times=np.array(times), states=np.array(states).T,
                attempts=np.array(attempts), accepted=accepted, rejected=rejected,
                solves=solver.solves, factorizations=solver.factors,
                solve_flops=solver.solve_flops, factor_flops=solver.factor_flops,
                input_evals=len(schedule()))


def evaluate(result, times, C):
    values = interp1d(result["times"], result["states"], axis=1,
                      bounds_error=True)(times)
    return values if C is None else C @ values


def measure(function, repeats):
    function()  # Warm-up.
    samples = []
    result = None
    for _ in range(repeats):
        start = perf_counter()
        result = function()
        samples.append(perf_counter()-start)
    return result, dict(median=float(np.median(samples)), q25=float(np.quantile(samples, .25)),
                        q75=float(np.quantile(samples, .75)), samples=samples)


def errors(values, reference, times, peak, energy):
    error = values-reference
    squared_rms = np.mean(error**2, axis=0)
    return dict(error_peak_rms=float(np.sqrt(squared_rms.max())/peak),
                error_energy=float(np.sqrt(np.trapz(squared_rms, times))/energy),
                error_max_absolute=float(np.max(np.abs(error))))


def write_csv(name, rows):
    with (OUT/name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plots(rows, histories, times, reference, X, Y, sigma, selected):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    colors = {"FDM": "#2166ac", "BT": "#b2182b"}
    labels = {"fixed": "fixed", "adaptive": "adaptive",
              "adaptive_dyadic": "adaptive + LU reuse"}
    for method in ("FDM", "BT"):
        for mode, marker, style in (("fixed", "o", "-"), ("adaptive", "s", "--"),
                                     ("adaptive_dyadic", "^", ":")):
            chosen = [r for r in rows if r["method"] == method and r["mode"] == mode]
            for ax, error_key in zip(axes[0], ("error_peak_rms", "error_energy")):
                ax.loglog([r["seconds"] for r in chosen], [r[error_key] for r in chosen],
                          marker+style, color=colors[method], label=f"{method}, {labels[mode]}")
    axes[0, 0].set(title="Total error to time-exact FDM", xlabel="Seconds incl. common field output",
                   ylabel="Relative maximum spatial RMS error")
    axes[0, 1].set(title="Time-integrated error to exact FDM", xlabel="Seconds incl. common field output",
                   ylabel="Relative space-time L2 error")
    for ax in axes[0]:
        ax.legend(fontsize=9)
        ax.grid(which="both", alpha=.2)
    for channel in range(4):
        t, value = [0.], [0.]
        for left, right, u in schedule():
            t.extend([left, right])
            value.extend([u[channel], u[channel]])
        axes[1, 0].plot(t, value, label=f"Input {channel+1}")
    axes[1, 0].set(xlabel="Time", ylabel="Source amplitude", title="Prescribed short heating/cooling pulses")
    axes[1, 0].legend(fontsize=9)
    for method, result in histories.items():
        attempts = result["attempts"]
        ok = attempts[:, 3].astype(bool)
        axes[1, 1].semilogy(attempts[ok, 0], attempts[ok, 1], "o", ms=3 if method == "BT" else 1,
                            markerfacecolor="none" if method == "BT" else colors[method],
                            color=colors[method], label=f"{method} accepted")
        axes[1, 1].semilogy(attempts[~ok, 0], attempts[~ok, 1], "x", ms=3,
                            color=colors[method], alpha=.7)
    axes[1, 1].set(xlabel="Time", ylabel="Macro step size",
                   title="Steps with LU reuse, rtol=0.001 (crosses: rejected)")
    axes[1, 1].legend(fontsize=9)
    for name in ("work_precision.png", "work_precision.pdf"):
        fig.savefig(OUT/name, dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    peak_index = np.argmax(np.mean(reference**2, axis=0))
    field = reference[:, peak_index].reshape(X.shape)
    image = axes[0].pcolormesh(X, Y, field, shading="nearest", cmap="inferno")
    fig.colorbar(image, ax=axes[0], label="Temperature")
    axes[0].set(title=f"Reference at t={times[peak_index]:.4g}", xlabel="x", ylabel="y", aspect="equal")
    axes[1].semilogy(np.arange(1, len(sigma)+1), sigma, color="#2166ac")
    axes[1].axvline(selected, color="#b2182b", linestyle="--", label=f"Selected r={selected}")
    axes[1].set(xlabel="Index", ylabel="Hankel singular value", title="Reduction complexity")
    axes[1].legend()
    bt = [r for r in rows if r["method"] == "BT"]
    fixed = min((r for r in bt if r["mode"] == "fixed"), key=lambda r:abs(np.log(r["time_error_peak_rms"]/.01)))
    adaptive = min((r for r in bt if r["mode"] == "adaptive"), key=lambda r:abs(np.log(r["time_error_peak_rms"]/.01)))
    cached = min((r for r in bt if r["mode"] == "adaptive_dyadic"), key=lambda r:abs(np.log(r["time_error_peak_rms"]/.01)))
    x = np.arange(3)
    axes[2].bar(x-.18, [r["solves"] for r in (fixed, adaptive, cached)], .36, label="Linear solves")
    axes[2].bar(x+.18, [r["factorizations"] for r in (fixed, adaptive, cached)], .36, label="LU factorizations")
    axes[2].set(xticks=x, xticklabels=["Fixed BT", "Adaptive BT", "Adaptive BT\n+ LU reuse"], ylabel="Count",
                title="Work near 1% time error")
    axes[2].legend(fontsize=9)
    for name in ("system_and_work.png", "system_and_work.pdf"):
        fig.savefig(OUT/name, dpi=180)
    plt.close(fig)


def curvature_plot(A, B, times, reference, histories):
    # Away from prescribed jumps, u is constant and x'' = A (A x + B u).
    forcing = np.zeros_like(reference)
    for left, right, u in schedule():
        indices = np.flatnonzero((times >= left) & (times < right))
        forcing[:, indices] = (B @ u)[:, None]
    curvature = np.sqrt(np.mean((A @ (A @ reference + forcing))**2, axis=0))
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), layout="constrained")
    for ax, limits in zip(axes, ((0, TF), (.295, .37))):
        ax.semilogy(times, np.where(curvature > 1e-12, curvature, np.nan),
                     color="#b2182b", label="RMS of x''(t)")
        ax.set(xlim=limits, xlabel="Time", ylabel="Temporal curvature (RMS)")
        other = ax.twinx()
        attempts = histories["BT"]["attempts"]
        ok = attempts[:, 3].astype(bool)
        other.semilogy(attempts[ok, 0], attempts[ok, 1], ".", ms=3,
                        color="#2166ac", label="Accepted BT macro step")
        other.set_ylabel("Step size", color="#2166ac")
        other.spines["right"].set_visible(True)
        ax.legend(loc="upper left", fontsize=9)
        other.legend(loc="upper right", fontsize=9)
    axes[0].set_title("Temporal curvature and adaptive steps; known input jumps are respected")
    axes[1].set_title("Zoom into the shortest heating pulse")
    for name in ("curvature_and_steps.png", "curvature_and_steps.pdf"):
        fig.savefig(OUT/name, dpi=180)
    plt.close(fig)


def comparison_maps(times, reference, selected, X, Y):
    errors_by_method = {name: values-reference for name, values in selected.items()}
    rms = {name: np.sqrt(np.mean(error**2, axis=0)) for name, error in errors_by_method.items()}
    index = int(np.argmax(np.max(np.array(list(rms.values())), axis=0)))
    vmax = max(np.max(np.abs(error[:, index])) for error in errors_by_method.values())
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    axes = axes.ravel()
    image = axes[0].pcolormesh(X, Y, reference[:, index].reshape(X.shape),
                              shading="nearest", cmap="inferno")
    axes[0].set_title(f"Reference, t={times[index]:.5g}")
    fig.colorbar(image, ax=axes[0], label="Temperature")
    for ax, (name, error) in zip(axes[1:5], errors_by_method.items()):
        image = ax.pcolormesh(X, Y, np.abs(error[:, index]).reshape(X.shape),
                              shading="nearest", cmap="magma", vmin=0, vmax=vmax)
        ax.set_title(name)
        fig.colorbar(image, ax=ax, label="Absolute error (shared scale)")
    for ax in axes[:5]:
        ax.set(xlabel="x", ylabel="y", aspect="equal")
    peak = np.sqrt(np.mean(reference**2, axis=0)).max()
    for name, error in rms.items():
        axes[5].semilogy(times, np.maximum(error/peak, 1e-8), label=name)
    axes[5].set(xlabel="Time", ylabel="Relative spatial RMS error",
                title="Same models near 1% peak RMS error")
    axes[5].legend(fontsize=8)
    for name in ("error_maps.png", "error_maps.pdf"):
        fig.savefig(OUT/name, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=int, default=31)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--extend-dyadic", action="store_true",
                        help="Keep saved baseline timings; measure only the cached-step variant")
    args = parser.parse_args()
    if args.d < 3 or args.repeats < 1:
        parser.error("--d must be at least 3 and --repeats must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        A, B, X, Y = heat_system(args.d)
        times = validation_times()
        print(f"Building time-exact reference for n={A.shape[0]}", flush=True)
        reference, eigenvalues = exact_reference(A, B, times, symmetric=True)
        peak = float(np.sqrt(np.mean(reference**2, axis=0)).max())
        energy = float(np.sqrt(np.trapz(np.mean(reference**2, axis=0), times)))
        print("Balancing four-input full-field model", flush=True)
        start = perf_counter()
        Ab, Bb, Cb, sigma = balancing(A, B, np.eye(A.shape[0]), 1e-14)
        build_seconds = perf_counter()-start
        input_energy = float(np.sqrt(sum((end-start)*np.dot(value, value)
                                         for start, end, value in PULSES)))
        bounds = 2*np.array([np.sum(sigma[r:]) for r in range(1, len(sigma)+1)])/(args.d+1)*input_energy
        eligible = np.flatnonzero(bounds <= 1e-3)
        r = int(eligible[0])+1
        Ar, Br, Cr = Ab[:r, :r], Bb[:r], Cb[:, :r]
        reduced_states, _ = exact_reference(Ar, Br, times)
        reduced_reference = Cr @ reduced_states
        reduction_error = errors(reduced_reference, reference, times, peak, energy)
        print(f"BT r={r}, build={build_seconds:.3f}s, reduction peak RMS error="
              f"{reduction_error['error_peak_rms']:.3%}", flush=True)
        metadata = dict(date="2026-12-08", python=sys.version, numpy=np.__version__,
                        scipy=scipy.__version__, platform=platform.platform(), threads=threadpool_info(),
                        n=A.shape[0], nnz=A.nnz, inputs=4, horizon=TF, pulses=PULSES,
                        eigenvalue_range=[float(eigenvalues.min()), float(eigenvalues.max())],
                        stiffness_ratio=float(eigenvalues.min()/eigenvalues.max()), bt_rank=r,
                        bt_build_seconds=build_seconds, bt_energy_bound=float(bounds[r-1]),
                        bt_build_timing_repeats=1,
                        bt_selection_target=1e-3, reduction_error=reduction_error,
                        reference_peak_rms=peak, reference_energy=energy,
                        timing_repeats=args.repeats, validation_times=len(times),
                        timing_includes="integration, state storage, interpolation and full common field output",
                        timing_excludes="PDE assembly, reference generation, BT build, plotting and error calculation",
                        error_norm="max_t RMS_x(error) / max_t RMS_x(exact full FDM field)",
                        control="RMS_x(fine-full) / (rtol*0.001 + rtol*max(RMS_x(old), RMS_x(fine)))",
                        arithmetic="LU structure proxy only; excludes control, output, memory, Python overhead")
        rows, raw, histories = [], {}, {}
        if args.extend_dyadic:
            previous = json.loads((OUT/"measurements.json").read_text())
            if (previous["metadata"]["n"] != A.shape[0]
                    or previous["metadata"]["horizon"] != TF
                    or previous["metadata"]["pulses"] != json.loads(json.dumps(PULSES))):
                raise ValueError("Saved baseline has a different grid, horizon or input")
            raw = previous["raw"]
            with (OUT/"results.csv").open() as stream:
                for row in csv.DictReader(stream):
                    rows.append({key: value if key in ("method", "mode") else float(value)
                                 for key, value in row.items()})
            rows = [row for row in rows if row["mode"] != "adaptive_dyadic"]
        selected_fields = {}
        for method, mat, bmat, output, own_reference in (
                ("BT", Ar, Br, Cr, reduced_reference),
                ("FDM", A, B, None, reference)):
            fixed_steps = [.2, .05, .01, .002, .0005] if method == "BT" else [.05, .01, .002]
            tolerances = [.03, .01, .003, .001, .0003] if method == "BT" else [.01, .003, .001]
            settings = [("fixed", dt) for dt in fixed_steps]+[("adaptive", tol) for tol in tolerances]
            settings += [("adaptive_dyadic", tol) for tol in tolerances]
            if args.extend_dyadic:
                settings = [(mode, value) for mode, value in settings if mode == "adaptive_dyadic"]
            for mode, setting in settings:
                def run():
                    result = integrate(mat, bmat, C=output,
                                       **({"dt": setting} if mode == "fixed" else
                                          {"rtol": setting, "dyadic": mode == "adaptive_dyadic"}))
                    result["values"] = evaluate(result, times, output)
                    return result
                result, timing = measure(run, args.repeats)
                total_error = errors(result["values"], reference, times, peak, energy)
                time_error = errors(result["values"], own_reference, times, peak, energy)
                row = dict(method=method, mode=mode, setting=setting, states=mat.shape[0],
                           seconds=timing["median"], q25=timing["q25"], q75=timing["q75"],
                           **total_error, time_error_peak_rms=time_error["error_peak_rms"],
                           time_error_energy=time_error["error_energy"],
                           accepted=result["accepted"], rejected=result["rejected"],
                           solves=result["solves"], factorizations=result["factorizations"],
                           input_evals=result["input_evals"], solve_flops=result["solve_flops"],
                           factor_flops=result["factor_flops"])
                rows.append(row)
                key = f"{method}_{mode}_{setting:g}"
                raw[key] = timing
                print(f"{key:22s} {row['seconds']:.4f}s  error={row['error_peak_rms']:.3%}  "
                      f"time error={row['time_error_peak_rms']:.3%}  solves={row['solves']}  "
                      f"LU={row['factorizations']}  A/R={row['accepted']}/{row['rejected']}", flush=True)
                if mode == "adaptive_dyadic" and setting == .001:
                    histories[method] = {key: result[key] for key in ("times", "attempts")}
                if mode in ("fixed", "adaptive_dyadic") and setting == .01:
                    selected_fields[f"{method}, {'fixed' if mode == 'fixed' else 'adaptive + LU reuse'}"] = result["values"]
                write_csv("results.csv", rows)
                (OUT/"measurements.json").write_text(json.dumps(dict(metadata=metadata, raw=raw), indent=2))
        plots(rows, histories, times, reference, X, Y, sigma, r)
        curvature_plot(A, B, times, reference, histories)
        if len(selected_fields) == 4:
            comparison_maps(times, reference, selected_fields, X, Y)
        np.savez_compressed(OUT/"references.npz", times=times, full=reference,
                            reduced=reduced_reference, sigma=sigma, X=X, Y=Y)
        np.savez_compressed(OUT/"models.npz", Ar=Ar, Br=Br, Cr=Cr,
                            eigenvalues=eigenvalues, X=X, Y=Y, B=B)
        np.savez_compressed(OUT/"histories.npz", **{f"{method}_{key}": value
                            for method, result in histories.items() for key, value in result.items()})
        print(f"Saved results to {OUT}", flush=True)


if __name__ == "__main__":
    main()
