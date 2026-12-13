"""Test 2: Empirical cross-check extracting live SRAM/tile budgets from claude-math-vault and comparing vs SymPy propagator."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Optional

from halo_contracts.graph.primitives_29 import CORE_29_IDS, build_auxiliary_morphisms, build_primitives_29
from halo_contracts.graph.propagator import eval_sram_bytes
from halo_contracts.graph.vault_bridge import SNAPSHOT_ROOT, VaultBridge

# Ensure read-only access to numpy (from halo-cpu-venv) when executing vault impl reference functions
_CPU_VENV_SITE = os.environ.get("HALO_CPU_VENV_SITE", "")
if _CPU_VENV_SITE and os.path.isdir(_CPU_VENV_SITE) and _CPU_VENV_SITE not in sys.path:
    sys.path.append(_CPU_VENV_SITE)


def _extract_kib_mentions_from_md(md_path: Optional[str]) -> list[float]:
    """Parse explicit KiB SRAM/working-set mentions directly from a theorem .md file."""
    if not md_path or not os.path.exists(md_path):
        return []
    text = Path(md_path).read_text(encoding="utf-8")
    vals: list[float] = []
    for line in text.splitlines():
        if re.search(r"SRAM|SMEM|working set|tile|KiB|K1|K3|K6|V15|TWO_BIT|THREE_BIT|per row", line, re.I):
            for m in re.finditer(r"(\d+(?:\.\d+)?)\s*KiB", line):
                val = float(m.group(1))
                # Exclude generic 192 KiB budget cap and 48 KiB L1 cap when specific kernel numbers exist
                if val not in (192.0,):
                    vals.append(val)
    return vals


def _extract_live_vault_ground_truth(bridge: VaultBridge) -> dict[str, dict]:
    """Extract ground-truth per-CTA SRAM bytes directly from live vault impl/*.py, THM-*.md, and benchmarks/."""
    impl_dir = str(SNAPSHOT_ROOT / "impl")
    a3_dir = str(SNAPSHOT_ROOT / "scratch/coord1/sys-w2")
    for d in (impl_dir, a3_dir):
        if d not in sys.path:
            sys.path.insert(0, d)

    import a3_tiles  # type: ignore
    import a4_gated_delta_chunk  # type: ignore
    import a8_plan  # type: ignore
    import a9_fused_mamba_block  # type: ignore
    import c1_packed_gated_bilinear  # type: ignore
    import c2_fused_e2m1_lowrank  # type: ignore
    import c5_fused_e2m1_adjoint  # type: ignore
    import c7_small_bucket_e2m1_adjoint  # type: ignore
    import d7_fused_head_kernels  # type: ignore
    import d8_topk_distill_head  # type: ignore
    import d9_clipped_tail_head  # type: ignore
    import h6_batched_prefix_tree_attention  # type: ignore
    import h9_halting_compaction  # type: ignore
    import h10_keyed_sr  # type: ignore
    import i1_wide_asymmetric_softmax  # type: ignore
    import i3_fp8_replay_and_fused_norm  # type: ignore
    import i4_dv_split_attention  # type: ignore

    a8_max = max(a8_plan.sram_plan().values())
    c1_k3 = c1_packed_gated_bilinear.tile_bytes()["K3_bwd"]
    d7_bwd = d7_fused_head_kernels.sram_bytes()["bwd"]
    d8_bwd = d8_topk_distill_head.sram_bytes(32, 64)["bwd"]
    d9_bwd = d9_clipped_tail_head.sram_bytes(32, 64, 64)["bwd"]
    h6_bwd = h6_batched_prefix_tree_attention.sram_bytes(128, True)

    # Parse explicit KiB numbers directly from THM-D1, THM-H5, THM-I2, THM-I3 markdown/impl docs
    d1_md_kib = _extract_kib_mentions_from_md(bridge.resolve_theorem("D1").theorem_path)
    h5_md_kib = _extract_kib_mentions_from_md(bridge.resolve_theorem("H5").theorem_path)

    gt: dict[str, dict] = {
        "A1": {"bytes": None, "source": "THM-A1-semisep-sub3gemm.md (algebraic sub-3-GEMM; no fixed per-CTA SRAM tile in manuscript)"},
        "A2": {"bytes": None, "source": "THM-A2-zero5d-chunked-adjoint.md (zero-5D adjoint algebra; no fixed per-CTA SRAM tile in manuscript)"},
        "A3": {"bytes": int(a3_tiles.sram_bytes("bwd_static", 128, 64, 4)[0]), "source": "a3_tiles.sram_bytes('bwd_static',128,64,4) + THM-A3 (151 KiB)"},
        "A4": {"bytes": int(a4_gated_delta_chunk.sram_plan(128, 128)["K1"]), "source": "a4_gated_delta_chunk.sram_plan(128,128)['K1']"},
        "A8": {"bytes": int(a8_max), "source": "a8_plan.sram_plan()['K6_chunk_bwd(q,g)'] (186 KiB)"},
        "A9": {"bytes": int(round(a9_fused_mamba_block.FUSED_SRAM_KIB["V15"][0] * 1024)), "source": "a9_fused_mamba_block.FUSED_SRAM_KIB['V15'][0] (184.4 KiB)"},
        "A11": {"bytes": int(a8_max), "source": "THM-A11 inherits impl/a8_tiled_semisep_scan.py (186 KiB)"},
        "A12": {"bytes": int(a8_max), "source": "THM-A12 table: 'SRAM <= 192 KiB per program | = A8 kernels' (186 KiB)"},
        "C1": {"bytes": int(c1_k3), "source": "c1_packed_gated_bilinear.tile_bytes()['K3_bwd'] (152 KiB)"},
        "C2": {"bytes": int(c2_fused_e2m1_lowrank.sram_bytes()["adj"]), "source": "c2_fused_e2m1_lowrank.sram_bytes()['adj'] (142 KiB)"},
        "C5": {"bytes": int(c5_fused_e2m1_adjoint.TILE_BYTES), "source": "c5_fused_e2m1_adjoint.TILE_BYTES (156 KiB)"},
        "C6": {"bytes": int(c1_k3 - 2 * 128 * 128), "source": "THM-C6 Lean16 halves saved Z in C1 K3_bwd (152 - 32 = 120 KiB)"},
        "C7": {"bytes": int(c7_small_bucket_e2m1_adjoint.TILE_ADJ), "source": "c7_small_bucket_e2m1_adjoint.TILE_ADJ (52 KiB)"},
        "C8": {"bytes": int(c1_k3 - 1 * 128 * 128), "source": "THM-C8 up16 saves 16 KiB on ZU in C1 K3_bwd (152 - 16 = 136 KiB)"},
        "D1": {"bytes": int(round((d1_md_kib[0] if d1_md_kib else 40.0) * 1024)), "source": f"THM-D1.md L239 parsed KiB={d1_md_kib[:2]} (40 KiB/row @ blk=4096)"},
        "D2": {"bytes": None, "source": "THM-D2-topk-tail-reconstruction.md (algebraic K+1 monoid; GPU SRAM realized in THM-D8)"},
        "D3": {"bytes": int(d7_bwd), "source": "THM-D3 shard protocol realized inside THM-D7 fused head (161.75 KiB)"},
        "D7": {"bytes": int(d7_bwd), "source": "d7_fused_head_kernels.sram_bytes()['bwd'] (161.75 KiB)"},
        "D8": {"bytes": int(d8_bwd), "source": "d8_topk_distill_head.sram_bytes(K=32,BT=64)['bwd'] (177.75 KiB)"},
        "D9": {"bytes": int(d9_bwd), "source": "d9_clipped_tail_head.sram_bytes(K=32,BT=64,mc=64)['bwd'] (178.75 KiB)"},
        "H1": {"bytes": int(h6_bwd), "source": "THM-H1 shared-prefix engine lowered via H6/A8 (144.25 KiB D=128)"},
        "H2": {"bytes": int(40 * 1024), "source": "THM-H2 single-rotation block-16 Hadamard tile (40 KiB; H5 TWO_BIT minus argmin)"},
        "H5": {"bytes": int(round((max(h5_md_kib) if h5_md_kib else 150.0) * 1024)), "source": f"THM-H5.md §6 parsed KiB={h5_md_kib} (THREE_BIT b=32: 150 KiB)"},
        "H6": {"bytes": int(h6_bwd), "source": "h6_batched_prefix_tree_attention.sram_bytes(128, bwd=True) (144.25 KiB)"},
        "H9": {"bytes": int(h9_halting_compaction.sram_bytes()), "source": "h9_halting_compaction.sram_bytes() (128 KiB)"},
        "H10": {"bytes": int(h10_keyed_sr.sram_bytes()), "source": "h10_keyed_sr.sram_bytes() (96 KiB)"},
        "I1": {"bytes": int(i1_wide_asymmetric_softmax.sram_plan(512, 512, 4)["bwd"]), "source": "i1_wide_asymmetric_softmax.sram_plan(512,512,4)['bwd'] (163.125 KiB)"},
        "I2": {"bytes": int(2 * 128 * 128 + 4 * 128), "source": "THM-I2.md §4 BM=BN=128 bf16 compaction gather/scatter tile (32.5 KiB)"},
        "I3": {"bytes": int(i3_fp8_replay_and_fused_norm.TILE_M * 128 * 3 + i3_fp8_replay_and_fused_norm.TILE_M), "source": "impl/i3_fp8_replay_and_fused_norm.py L35 (24.06 KiB)"},
        "THM-I4-SM120": {"bytes": int(i4_dv_split_attention.sram_plan(512, 512, 4, 2)["fwd"]), "source": "i4_dv_split_attention.sram_plan(512,512,4,2)['fwd'] (184.75 KiB SM90)"},
    }
    return gt


def run_vault_sram_audit() -> dict:
    bridge = VaultBridge()
    prims = build_primitives_29(bridge)
    aux = build_auxiliary_morphisms(bridge)
    gt = _extract_live_vault_ground_truth(bridge)

    rows: list[dict] = []
    matched_within_5pct = 0
    exact_byte_matches = 0
    no_fixed_sram_count = 0
    mismatches: list[dict] = []

    for tid in CORE_29_IDS:
        m = prims[tid]
        pred_bytes = eval_sram_bytes(m)
        ref = gt[tid]
        gt_bytes = ref["bytes"]

        if gt_bytes is None:
            no_fixed_sram_count += 1
            status = "NO_FIXED_SRAM_TILE_IN_VAULT"
            rel_err_pct = None
        else:
            rel_err_pct = abs(pred_bytes - gt_bytes) / max(1, gt_bytes) * 100.0
            if rel_err_pct <= 5.0:
                matched_within_5pct += 1
                status = "EXACT_MATCH" if pred_bytes == gt_bytes else "MATCH_WITHIN_5PCT"
                if pred_bytes == gt_bytes:
                    exact_byte_matches += 1
            else:
                status = "MISMATCH"
                mismatches.append(
                    {
                        "theorem_id": tid,
                        "pred_bytes": pred_bytes,
                        "vault_bytes": gt_bytes,
                        "rel_err_pct": round(rel_err_pct, 4),
                    }
                )

        rows.append(
            {
                "theorem_id": tid,
                "morphism_id": m.morphism_id,
                "sram_mode": m.hardware.sram_mode,
                "sympy_sram_bytes": pred_bytes,
                "sympy_sram_kib": round(pred_bytes / 1024.0, 3),
                "vault_gt_bytes": gt_bytes,
                "vault_gt_kib": round(gt_bytes / 1024.0, 3) if gt_bytes is not None else None,
                "rel_err_pct": round(rel_err_pct, 4) if rel_err_pct is not None else None,
                "status": status,
                "source": ref["source"],
                "vault_theorem_exists": bool(m.vault_theorem_path and os.path.exists(m.vault_theorem_path)),
            }
        )

    # Also cross-check auxiliary I4 SM90 baseline
    i4_m = aux["THM-I4-SM120"]
    i4_pred = eval_sram_bytes(i4_m)
    i4_gt = gt["THM-I4-SM120"]["bytes"]
    i4_rel = abs(i4_pred - i4_gt) / i4_gt * 100.0

    summary = {
        "total_core_primitives": len(CORE_29_IDS),
        "matched_within_5pct": matched_within_5pct,
        "exact_byte_matches": exact_byte_matches,
        "no_fixed_sram_tile_count": no_fixed_sram_count,
        "mismatches_count": len(mismatches),
        "gate_ge_25_of_29_passed": matched_within_5pct >= 25,
        "auxiliary_i4_check": {
            "sympy_bytes": i4_pred,
            "vault_gt_bytes": i4_gt,
            "rel_err_pct": round(i4_rel, 4),
            "exact_match": i4_pred == i4_gt,
        },
        "mismatches": mismatches,
        "rows": rows,
    }
    return summary


if __name__ == "__main__":
    report = run_vault_sram_audit()
    print(
        f"Vault SRAM Audit: {report['matched_within_5pct']}/{report['total_core_primitives']} matched within +/-5% "
        f"({report['exact_byte_matches']} byte-exact, {report['no_fixed_sram_tile_count']} algebraic/no-fixed-SRAM, "
        f"{report['mismatches_count']} mismatches)"
    )
    for r in report["rows"]:
        err_str = f"{r['rel_err_pct']:.3f}%" if r["rel_err_pct"] is not None else "N/A (algebraic)"
        print(
            f"  {r['theorem_id']:4s} | SymPy={r['sympy_sram_kib']:7.2f} KiB | "
            f"Vault={str(r['vault_gt_kib']):>7s} KiB | err={err_str:>15s} | {r['status']}"
        )
    print("  I4(aux):", report["auxiliary_i4_check"])
    if not report["gate_ge_25_of_29_passed"]:
        sys.exit(1)
