"""Export a trained PuckEnv actor (rsl_rl checkpoint) to policy.h / policy.cpp for the ESP32."""
import argparse, pathlib, time
import numpy as np
from .play import find_latest_model

QUANT = {"float": ("float", 24), "int16": ("int16_t", 16), "int8": ("int8_t", 8)}
FEEDBACK = {"actions"}  # obs entries the firmware fills from its own previous output
NORM_EPS = 1e-2         # rsl_rl EmpiricalNormalization eps
BIG = 3.0e38            # stand-in for +/-inf in C

def fl(v):
    s = f"{float(v):.9g}"
    return s + ("" if any(c in s for c in ".en") else ".0") + "f"

def arr(ctype, name, a, per=16):
    a = np.asarray(a).ravel()
    f = fl if a.dtype.kind == "f" else lambda v: str(int(v))
    rows = ",\n    ".join(",".join(f(v) for v in a[i:i + per]) for i in range(0, a.size, per))
    return f"static const {ctype} {name}[{a.size}] = {{\n    {rows}\n}};\n"

def quantize(W, bits):
    """Per-output-row symmetric quantization -> (q, row_scale). bits=32 keeps floats."""
    if bits == 32:
        return W.astype(np.float32), np.ones(W.shape[0], np.float32)
    qmax = 2 ** (bits - 1) - 1
    sc = np.abs(W).max(axis=1) / qmax
    sc[sc == 0] = 1.0
    q = np.clip(np.round(W / sc[:, None]), -qmax, qmax).astype(np.int16 if bits == 16 else np.int8)
    return q, sc.astype(np.float32)

def forward(layers, x):
    for l, (W, b) in enumerate(layers):
        x = x @ W.T + b
        if l < len(layers) - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))  # ELU
    return x

def entry_params(e):
    s = np.unique(np.asarray(e["scale"], float))
    if s.size != 1:
        raise SystemExit(f"obs entry '{e['name']}' has a per-element scale; not supported")
    lo, hi = e.get("clip") or (-BIG, BIG)
    return float(s[0]), max(lo, -BIG), min(hi, BIG)

def action_block(env, order):
    """C constants for each action manager: output slice, scale/offset/clip, and actuator gains."""
    gains = {}
    for am in env.managers["actuator"]:
        d = am.get_deployment_values()
        for i, j in enumerate(d["joint_names"]):
            gains[j] = {k: v[i] for k, v in d["values"].items()}
    txt = []
    for m, (s, e) in zip(env.managers["action"], env.action_ranges):
        try:
            dc = m.get_deployment_config(); c = dc.config; joints = list(m.dofs)
        except Exception as ex:
            print(f"  ! {type(m).__name__} [{s},{e}): no deployment config ({ex}) -- hardcode it in firmware")
            continue
        P = f"ACT_{dc.deploy_type.upper()}"
        col = lambda k, d: [d if v is None else v for v in c.get(k, [d] * len(joints))]
        g = lambda k: [gains.get(j, {}).get(k, 0.0) for j in joints]
        cols = {"SCALE": col("scale", 1.0), "OFFSET": col("offset", 0.0),
                "CLIP_LO": col("clip_low", -BIG), "CLIP_HI": col("clip_high", BIG),
                "KP": g("kp"), "KV": g("kv"), "FMAX": g("force_max")}
        names = ", ".join('"%s"' % j for j in joints)
        drive = [order.index(j) for j in joints]
        txt += [f"// action manager '{dc.deploy_type}': outputs [{s},{e}); target = a*SCALE + OFFSET, clipped",
                f"constexpr int {P}_START = {s}, {P}_COUNT = {e - s};",
                f"static const char* const {P}_JOINTS[] = {{{names}}};",
                f"static const uint8_t {P}_DRIVE[] = {{{', '.join(map(str, drive))}}};  // index into firmware drive order"]
        print(f"  {dc.deploy_type}: outputs [{s},{e}) {joints}")
        for k, v in cols.items():
            txt.append(f"static const float {P}_{k}[] = {{{', '.join(fl(x) for x in v)}}};")
            print(f"    {k:<8}{[round(float(x), 3) for x in v]}")
    return "\n".join(txt)

def command_block(env, CommandManager):
    txt = []
    for attr, m in vars(env).items():
        if isinstance(m, CommandManager):
            r = m.range if isinstance(m.range, dict) else {"": m.range}
            txt.append(f"// {attr}: obs columns [{', '.join(r) or 'value'}]")
            for k, (lo, hi) in r.items():
                txt.append(f"static const float CMD_{attr}{'_' + k if k else ''}[2] = {{{fl(lo)}, {fl(hi)}}};")
    return "\n".join(txt)

CPP = r"""
typedef @CTYPE@ wt_t;
struct Layer { const wt_t* W; const float* sc; const float* b; int in, out; };
static const Layer LY[] = { @LAYERS@ };
static constexpr int NL = @NL@, N_TESTS = @NTESTS@;
static float bufA[@WIDTH@], bufB[@WIDTH@], xin[POLICY_IN];
static float hist[POLICY_HISTORY][POLICY_FRAME], last_action[POLICY_OUT];

static void put(float* d, const float* s, int n, float k, float lo, float hi) {
    for (int i = 0; i < n; i++) d[i] = fminf(fmaxf(s[i], lo), hi) * k;   // clip, then scale
}

void policy_forward(const float* obs, float* out) {
    for (int i = 0; i < POLICY_IN; i++) xin[i] = (obs[i] - OBS_MEAN[i]) * OBS_INV_STD[i];
    const float* x = xin; float* y = bufA;
    for (int l = 0; l < NL; l++) {
        const Layer& L = LY[l];
        for (int o = 0; o < L.out; o++) {
            const wt_t* w = L.W + o * L.in;
            float s = 0.f;
            for (int i = 0; i < L.in; i++) s += (float)w[i] * x[i];
            s = s * L.sc[o] + L.b[o];
            y[o] = (l < NL - 1 && s < 0.f) ? expm1f(s) : s;   // ELU
        }
        x = y; y = (y == bufA) ? bufB : bufA;
    }
    memcpy(out, x, sizeof(float) * POLICY_OUT);
}

void policy_reset() { memset(hist, 0, sizeof hist); memset(last_action, 0, sizeof last_action); }

void policy_step(const PolicyObs& o, float* out) {
    memmove(hist[1], hist[0], sizeof(float) * POLICY_FRAME * (POLICY_HISTORY - 1));  // newest first
    float* f = hist[0];
@PUTS@
    policy_forward(&hist[0][0], out);
    memcpy(last_action, out, sizeof last_action);
}

bool policy_selftest(float* max_err) {
    float o[POLICY_OUT], m = 0;
    for (int t = 0; t < N_TESTS; t++) {
        policy_forward(T_IN + t * POLICY_IN, o);
        for (int j = 0; j < POLICY_OUT; j++) m = fmaxf(m, fabsf(o[j] - T_OUT[t * POLICY_OUT + j]));
    }
    *max_err = m; return m < 1e-3f;
}
"""

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=pathlib.Path, nargs="?")
    ap.add_argument("--dtype", choices=QUANT, default="int8", help="weight storage type")
    ap.add_argument("--out", type=pathlib.Path, help="output dir (default: <checkpoint dir>/deploy)")
    ap.add_argument("--tests", type=int, default=4, help="self-test vectors to embed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drive-order", default="flexor_l,flexor_r,hip_l,hip_r,knee_l,knee_r,wheel_l,wheel_r",
                    help="firmware drive order (JointTargets.values); emits <ACT>_DRIVE index tables")
    args = ap.parse_args()

    args.checkpoint = args.checkpoint or find_latest_model()
    if not args.checkpoint or not args.checkpoint.is_file():
        ap.error(f"Checkpoint does not exist: {args.checkpoint}")
    print(f"Using checkpoint: {args.checkpoint}")
    out = args.out or args.checkpoint.parent / "deploy"
    ctype, bits = QUANT[args.dtype]
    print(f"checkpoint={args.checkpoint} dtype={args.dtype} ({bits}-bit weights) out={out} tests={args.tests} seed={args.seed}")

    T = time.perf_counter
    t = T(); print("importing torch...", end=" ", flush=True)
    import torch
    torch.set_default_device("cpu")
    print(f"{T() - t:.2f}s")
    t = T(); print("importing genesis + puck.env...", end=" ", flush=True)
    import genesis as gs, genesis_forge.managers as gf_mgrs
    from puck.env import PuckEnv
    print(f"{T() - t:.2f}s")

    # --- actor weights ---------------------------------------------------------------
    sd = {k: v.numpy().astype(np.float64)
          for k, v in torch.load(args.checkpoint, map_location="cpu")["actor_state_dict"].items()}
    mean, std = sd["obs_normalizer._mean"].ravel(), sd["obs_normalizer._std"].ravel()
    inv = 1.0 / (std + NORM_EPS)
    Ws, bs, i = [], [], 0
    while f"mlp.{i}.weight" in sd:  # Linear, ELU, Linear, ELU, ..., Linear
        Ws.append(sd[f"mlp.{i}.weight"]); bs.append(sd[f"mlp.{i}.bias"]); i += 2
    n_in, n_out = Ws[0].shape[1], Ws[-1].shape[0]
    print(f"actor: {n_in} -> " + " -> ".join(str(W.shape[0]) for W in Ws) + f"  ({sum(W.size + b.size for W, b in zip(Ws, bs))} params)")

    # --- introspect the environment ----------------------------------------------------
    t = T(); print("building PuckEnv (1 env, cpu)...", end=" ", flush=True)
    gs.init(backend=gs.cpu, seed=args.seed, logging_level="warning")
    env = PuckEnv(num_envs=1, headless=True)
    env.build(); env.reset()
    print(f"{T() - t:.2f}s")
    pm = next(m for m in env.managers["observation"] if m.name == "policy")
    lay = pm.get_deployment_layout()
    entries, H = lay["entries"], lay["history_length"]
    frame = sum(e["size"] for e in entries)
    print(f"policy obs: {len(entries)} entries, frame={frame} x history={H} = {frame * H}")
    for e in entries:
        print(f"  {e['name']:<20}{e['size']:>3}  scale={e['scale']}  clip={e.get('clip')}"
              + ("  (fed back from last output)" if e["name"] in FEEDBACK else ""))
    if frame * H != n_in:
        raise SystemExit(f"obs size {frame * H} != actor input {n_in}: checkpoint doesn't match the current env.py")
    if any(e["size"] != n_out for e in entries if e["name"] in FEEDBACK):
        raise SystemExit(f"feedback entry size != policy output size ({n_out})")
    print("action managers:")
    actions = action_block(env, args.drive_order.split(",")) + "\n" + command_block(env, gf_mgrs.CommandManager)

    # --- quantize + verify -------------------------------------------------------------
    qs = [quantize(W, bits) for W in Ws]
    deq = [(q.astype(np.float64) * sc[:, None], b) for (q, sc), b in zip(qs, bs)]
    rng = np.random.default_rng(args.seed)
    sample = lambda n: mean + std * rng.normal(size=(n, n_in))  # plausible raw stacked obs
    norm = lambda x: (x - mean) * inv
    for l, ((q, sc), W) in enumerate(zip(qs, Ws)):
        print(f"  layer {l}: {W.shape} |w|max={np.abs(W).max():.3f} row-scale {sc.min():.2e}..{sc.max():.2e}")
    xs = sample(2000)
    err = np.abs(forward(deq, norm(xs)) - forward(list(zip(Ws, bs)), norm(xs)))
    print(f"{args.dtype} vs fp32 actions over 2000 random obs: max err {err.max():.4f}, mean {err.mean():.5f}")
    tin = sample(args.tests)
    tout = forward(deq, norm(tin))  # expected output = the *quantized* model, what the C++ computes

    # --- emit --------------------------------------------------------------------------
    fields, puts, off = [], [], 0
    for e in entries:
        n = e["size"]
        if e["name"] in FEEDBACK:
            puts.append(f"    memcpy(f + {off}, last_action, sizeof last_action);  // {e['name']}")
        else:
            k, lo, hi = entry_params(e)
            fields.append(f"  float {e['name']}[{n}];")
            puts.append(f"    put(f + {off}, o.{e['name']}, {n}, {fl(k)}, {fl(lo)}, {fl(hi)});")
        off += n
    name = args.checkpoint.parent.name + "/" + args.checkpoint.name
    hdr = (f"#pragma once\n#include <stdint.h>\n// generated by deploy.py from {name} ({args.dtype}) -- do not edit\n"
           f"constexpr float POLICY_DT = {fl(env.dt)};\nconstexpr int POLICY_PERIOD_MS = {round(env.dt * 1000)};\n"
           f"constexpr int POLICY_IN = {n_in}, POLICY_OUT = {n_out}, POLICY_FRAME = {frame}, POLICY_HISTORY = {H};\n"
           "struct PolicyObs {  // raw (unscaled) sensor/command values for one tick\n" + "\n".join(fields) + "\n};\n"
           "void policy_reset();                                         // zero history + last action\n"
           "void policy_step(const PolicyObs& obs, float* actions_out);  // clip/scale, stack history, run net\n"
           "void policy_forward(const float* stacked_obs, float* out);   // normalize + MLP only\n"
           "bool policy_selftest(float* max_err);\n\n" + actions + "\n")
    cpp = ['#include "policy.h"', "#include <math.h>", "#include <string.h>", "#include <stdint.h>"]
    cpp += ['', '// auto-generated from ' + name, '']
    for l, ((q, sc), b) in enumerate(zip(qs, bs)):
        cpp += [arr(ctype, f"W{l}", q, 64), arr("float", f"S{l}", sc), arr("float", f"B{l}", b.astype(np.float32))]
    cpp += [arr("float", "OBS_MEAN", mean.astype(np.float32)), arr("float", "OBS_INV_STD", inv.astype(np.float32)),
            arr("float", "T_IN", tin.astype(np.float32)), arr("float", "T_OUT", tout.astype(np.float32))]
    body = CPP
    for k, v in {"CTYPE": ctype, "NL": len(qs), "NTESTS": args.tests, "WIDTH": max(W.shape[0] for W in Ws),
                 "LAYERS": ", ".join(f"{{W{l},S{l},B{l},{W.shape[1]},{W.shape[0]}}}" for l, W in enumerate(Ws)),
                 "PUTS": "\n".join(puts)}.items():
        body = body.replace(f"@{k}@", str(v))
    out.mkdir(parents=True, exist_ok=True)
    (out / "policy.h").write_text(hdr)
    (out / "policy.cpp").write_text("\n".join(cpp) + body)

    rodata = sum(q.nbytes + sc.nbytes + b.size * 4 for (q, sc), b in zip(qs, bs)) + (mean.size * 2 + tin.size + tout.size) * 4
    print(f"wrote {out}/policy.h ({(out / 'policy.h').stat().st_size / 1024:.1f} KB), "
          f"policy.cpp ({(out / 'policy.cpp').stat().st_size / 1024:.1f} KB source)")
    print(f"weights: {sum(q.nbytes for q, _ in qs) / 1024:.1f} KB {args.dtype}; flash rodata total ~{rodata / 1024:.1f} KB")

if __name__ == "__main__":
    main()
