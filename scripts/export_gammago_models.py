#!/usr/bin/env python3
"""Export GammaGo PyTorch checkpoints (.pt) into compact static web assets for SimpleGoBoard.

Each checkpoint produces:
  - models/<id>.bin  : little-endian Float32 tensor blob (exact parity with PyTorch)
  - models/<id>.json : architecture config & tensor byte/element offsets
and updates models/manifest.json.

Usage:
  /path/to/GammaGo/.venv/bin/python scripts/export_gammago_models.py \
      --gammago-dir /home/antigravity/marcobarreno/GammaGo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


CURATED_MODELS: List[Dict[str, Any]] = [
    {
        "id": "v5_az_res24x2_boot",
        "file": "experiments/checkpoints/v5_az_res24x2_boot.pt",
        "name": "v5 AlphaZero ResNet 24x2",
        "shortName": "v5 AZ Res24x2",
        "family": "v5",
        "eloRaw": 1759,
        "eloM32": 1904,
        "eloM64": 1958,
        "archLabel": "MiniResNet 24ch x 2 (Bootstrapped AlphaZero MCTS, GP+Aux)",
        "description": "Best all-around opponent vs human & non-neural play — bootstrapped AlphaZero fine-tune that beat GNU Go L1 (10-2) and GNU Go L10 (7-5) at MCTS-32.",
        "defaultSims": 32,
    },
    {
        "id": "v5_ppo_res24x2_33k",
        "file": "experiments/checkpoints/v5_ppo_res24x2_33k.pt",
        "name": "v5 ResNet 24x2 (PPO 33k)",
        "shortName": "v5 Res24x2",
        "family": "v5",
        "eloRaw": 1848,
        "eloM32": 1944,
        "eloM64": 2004,
        "archLabel": "MiniResNet 24ch x 2 (9x9 RF, ReLU, KataGo GP+Aux)",
        "description": "#1 neural tournament champion overall (2004 Elo w/ MCTS-64, 176-52). Beat v4 ResNet+M64 and v5 AlphaZero+M64 8-4 head-to-head.",
        "defaultSims": 32,
    },
    {
        "id": "v5_ppo_cnn32x3_silu_33k",
        "file": "experiments/checkpoints/v5_ppo_cnn32x3_silu_33k.pt",
        "name": "v5 ConvNet 32x3 SiLU (PPO 33k)",
        "shortName": "v5 CNN32 SiLU",
        "family": "v5",
        "eloRaw": 1896,
        "eloM32": 1958,
        "eloM64": 1990,
        "archLabel": "ConvNet 32ch x 3 (SiLU, KataGo GP+Aux, 2.8% sat)",
        "description": "#1 raw 0-ply champion (1896 Elo, +150 over v4 raw) — beat v4 ResNet+M64 7-5 without any search! Smooth SiLU with ultra-low 2.8% saturation.",
        "defaultSims": 32,
    },
    {
        "id": "v5_td_res16_33k",
        "file": "experiments/checkpoints/v5_td_res16_33k.pt",
        "name": "v5 ResNet 16x1 (TD-Lambda 33k)",
        "shortName": "v5 TD Res16",
        "family": "v5",
        "eloRaw": 1561,
        "eloM32": None,
        "eloM64": None,
        "archLabel": "MiniResNet 16ch x 1 (8.1k params, 1-ply Afterstate TD)",
        "description": "All-time strongest pure TD(lambda) value learner (+86 Elo over v4 TD, 11-1 vs AB4). Evaluates every legal move 1-ply ahead.",
        "defaultSims": 0,
    },
    {
        "id": "v4_ppo_res24x2_20k",
        "file": "experiments/checkpoints/v4_ppo_res24x2_20k.pt",
        "name": "v4 ResNet 24x2 (PPO)",
        "shortName": "v4 Res24x2",
        "family": "v4",
        "eloRaw": 1828,
        "eloM32": 1929,
        "eloM64": 1993,
        "archLabel": "MiniResNet 24ch x 2 (9x9 RF, ReLU, KataGo GP+Aux)",
        "description": "Strongest overall v4 champion. Full 9x9 receptive field with KataGo global pooling and 81-point territory head.",
        "defaultSims": 32,
    },
    {
        "id": "v4_ppo_cnn32x3_silu_20k",
        "file": "experiments/checkpoints/v4_ppo_cnn32x3_silu_20k.pt",
        "name": "v4 ConvNet 32x3 SiLU (PPO)",
        "shortName": "v4 CNN32 SiLU",
        "family": "v4",
        "eloRaw": 1776,
        "eloM32": 1960,
        "eloM64": 1995,
        "archLabel": "ConvNet 32ch x 3 (SiLU, KataGo GP+Aux)",
        "description": "Winner of the 50-round cross-play league (69.2% WR). Smooth SiLU activations amplify strongly with MCTS.",
        "defaultSims": 32,
    },
    {
        "id": "v4_ppo_cnn32x3_relu_20k",
        "file": "experiments/checkpoints/v4_ppo_cnn32x3_relu_20k.pt",
        "name": "v4 ConvNet 32x3 ReLU (PPO)",
        "shortName": "v4 CNN32 ReLU",
        "family": "v4",
        "eloRaw": 1736,
        "eloM32": 1880,
        "eloM64": 1920,
        "archLabel": "ConvNet 32ch x 3 (ReLU, KataGo GP+Aux)",
        "description": "Swept AB1, AB2, AB3, and AB4 16-0 in the v4 championship tournament.",
        "defaultSims": 0,
    },
    {
        "id": "v4_ppo_cnn16_20k",
        "file": "experiments/checkpoints/v4_ppo_cnn16_20k.pt",
        "name": "v4 ConvNet 16x2 Compact (PPO)",
        "shortName": "v4 CNN16",
        "family": "v4",
        "eloRaw": 1623,
        "eloM32": 1760,
        "eloM64": 1810,
        "archLabel": "ConvNet 16ch x 2 (5.8k params, KataGo GP+Aux)",
        "description": "Ultra-compact 5.8k-parameter network — instant moves even with 8-symmetry averaging.",
        "defaultSims": 0,
    },
    {
        "id": "v4_td_res16_20k",
        "file": "experiments/checkpoints/v4_td_res16_20k.pt",
        "name": "v4 ResNet 16x1 (TD-Lambda)",
        "shortName": "v4 TD Res16",
        "family": "v4",
        "eloRaw": 1539,
        "eloM32": None,
        "eloM64": None,
        "archLabel": "MiniResNet 16ch x 1 (8.1k params, 1-ply Afterstate TD)",
        "description": "Pure value-network learner trained with TD(lambda) and KataGo ownership supervision; evaluates every legal move 1-ply ahead.",
        "defaultSims": 0,
    },
    {
        "id": "v3_ppo_cnn_13k",
        "file": "experiments/checkpoints/v3_ppo_cnn_13k.pt",
        "name": "v3 ConvNet 16x2 (Classic PPO)",
        "shortName": "v3 CNN16",
        "family": "v3",
        "eloRaw": 1473,
        "eloM32": 1650,
        "eloM64": 1700,
        "archLabel": "ConvNet 16ch x 2 (9.4k params, v3 Champion)",
        "description": "Previous-generation v3 champion (13k games, no global pooling or aux heads). Fun benchmark against v4 nets!",
        "defaultSims": 0,
    },
]


def export_checkpoint(ckpt_path: Path, out_dir: Path, entry: Dict[str, Any]) -> Dict[str, Any]:
    from gammago.models.registry import count_parameters, load_checkpoint

    model, feature_cfg, payload = load_checkpoint(ckpt_path, device="cpu")
    model.eval()
    sd = model.state_dict()
    model_cfg = dict(payload.get("model_cfg", {}))
    algo = str(payload.get("algorithm", "td")).lower()
    dual_head = bool(getattr(model, "dual_head", algo in ("ppo", "ac", "actor_critic", "az", "alphazero")))

    tensors_meta: Dict[str, Dict[str, Any]] = {}
    chunks: List[np.ndarray] = []
    offset = 0
    for key, tensor in sd.items():
        arr = tensor.detach().cpu().contiguous().numpy().astype("<f4")
        flat = arr.reshape(-1)
        tensors_meta[key] = {
            "offset": offset,
            "length": int(flat.size),
            "shape": [int(d) for d in arr.shape],
        }
        chunks.append(flat)
        offset += int(flat.size)

    blob = np.concatenate(chunks) if chunks else np.zeros((0,), dtype="<f4")
    bin_name = f"{entry['id']}.bin"
    json_name = f"{entry['id']}.json"
    (out_dir / bin_name).write_bytes(blob.tobytes())

    meta = {
        "id": entry["id"],
        "name": entry["name"],
        "shortName": entry["shortName"],
        "algorithm": algo,
        "dualHead": dual_head,
        "inChannels": int(feature_cfg.num_planes),
        "useGoPlanes": bool(feature_cfg.use_go_planes),
        "params": int(count_parameters(model)),
        "modelCfg": model_cfg,
        "weightsFile": bin_name,
        "totalFloats": int(blob.size),
        "tensors": tensors_meta,
    }
    (out_dir / json_name).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return {
        "id": entry["id"],
        "name": entry["name"],
        "shortName": entry["shortName"],
        "family": entry["family"],
        "algorithm": algo,
        "dualHead": dual_head,
        "supportsMcts": dual_head,
        "supportsOwnership": bool(model_cfg.get("aux_heads", False)),
        "params": int(count_parameters(model)),
        "eloRaw": entry["eloRaw"],
        "eloM32": entry["eloM32"],
        "eloM64": entry["eloM64"],
        "defaultSims": entry["defaultSims"],
        "archLabel": entry["archLabel"],
        "description": entry["description"],
        "metaFile": f"models/{json_name}",
        "weightsFile": f"models/{bin_name}",
        "bytes": int(blob.nbytes),
    }


def generate_parity_fixture(gammago_dir: Path, out_path: Path) -> None:
    from gammago.engine.board import Board, gtp_to_move
    from gammago.engine.features import (
        _SYM_ACTION_FWD,
        FeatureConfig,
        apply_symmetry_planes,
        encode_board,
    )
    from gammago.models.registry import load_checkpoint

    # Build 4 diverse test boards: empty, opening, ko/capture sequence, crowded midgame
    sequences = [
        ("empty", []),
        ("opening", ["E5", "C3", "G7", "G3", "C7", "E3"]),
        (
            "ko_capture",
            ["E5", "F5", "D4", "G4", "D6", "G6", "C5", "H5", "F4", "E4", "F6", "E6", "G5", "D5"],
        ),
        (
            "midgame_fight",
            [
                "E5", "C3", "G7", "G3", "C7", "E3", "E7", "C5", "G5", "F4",
                "F5", "D4", "D5", "F6", "E6", "D6", "E4", "F3", "G4", "F2",
                "H3", "H2", "G2", "G1", "H4", "C6", "B6", "C4", "B4", "B5",
            ],
        ),
    ]

    boards = []
    for label, gtp_moves in sequences:
        b = Board.empty(komi=5.5)
        applied = []
        for gm in gtp_moves:
            mv = gtp_to_move(gm)
            if b.is_legal(mv):
                b.play_in_place(mv)
                applied.append(gm)
        boards.append((label, applied, b))

    fc = FeatureConfig(use_go_planes=True)
    board_cases = []
    for label, applied, b in boards:
        feats = encode_board(b, fc, use_c=False)
        board_cases.append(
            {
                "label": label,
                "moves": applied,
                "grid": [int(x) for x in b.grid],
                "toPlay": int(b.to_play),
                "koPoint": int(b.ko_point),
                "lastMove": int(b.last_move),
                "capturesBlack": int(b.captures_black),
                "capturesWhite": int(b.captures_white),
                "legalMoves": [int(m) for m in b.legal_moves(include_pass=True, avoid_self_eye_fill=False)],
                "legalMovesNoEye": [int(m) for m in b.legal_moves(include_pass=True, avoid_self_eye_fill=True)],
                "ttScore": float(b.tromp_taylor_score_py()),
                "ttOwnership": [float(x) for x in b.tromp_taylor_ownership().reshape(-1)],
                "features": [float(x) for x in feats.reshape(-1)],
            }
        )

    model_cases = []
    for entry in CURATED_MODELS:
        ckpt_path = gammago_dir / entry["file"]
        model, feat_cfg, payload = load_checkpoint(ckpt_path, device="cpu")
        model.eval()
        evals = []
        with torch.no_grad():
            for label, _, b in boards:
                state = encode_board(b, feat_cfg, use_c=False)
                x = torch.from_numpy(state[None, ...])
                if hasattr(model, "forward_with_aux"):
                    logits, value, own, score = model.forward_with_aux(x)
                else:
                    out = model(x)
                    logits, value = out if isinstance(out, tuple) else (None, out)
                    own, score = None, None

                # Also compute 8-symmetry average
                batch = np.stack([apply_symmetry_planes(state, s) for s in range(8)], axis=0)
                xb = torch.from_numpy(batch)
                if hasattr(model, "forward_with_aux"):
                    lb, vb, ob, sb = model.forward_with_aux(xb)
                else:
                    outb = model(xb)
                    lb, vb = outb if isinstance(outb, tuple) else (None, outb)
                    ob, sb = None, None

                sym8_logits = None
                if lb is not None:
                    lnp = lb.numpy().astype(np.float64)
                    acc = np.zeros(82, dtype=np.float64)
                    for sid in range(8):
                        acc += lnp[sid, _SYM_ACTION_FWD[sid]]
                    sym8_logits = [float(v) for v in (acc / 8.0)]

                evals.append(
                    {
                        "label": label,
                        "value": float(value[0].item()),
                        "logits": [float(v) for v in logits[0].numpy()] if logits is not None else None,
                        "ownership": [float(v) for v in own[0].numpy().reshape(-1)] if own is not None else None,
                        "score": float(score[0].item()) if score is not None else None,
                        "sym8Value": float(vb.mean().item()),
                        "sym8Logits": sym8_logits,
                    }
                )
        model_cases.append({"id": entry["id"], "evals": evals})

    out_path.write_text(
        json.dumps({"boards": board_cases, "models": model_cases}),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GammaGo checkpoints for SimpleGoBoard.")
    parser.add_argument(
        "--gammago-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "GammaGo",
        help="Path to the GammaGo repository.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models",
        help="Output models directory.",
    )
    parser.add_argument(
        "--verify-out",
        type=Path,
        default=None,
        help="Optional path to write PyTorch ground-truth parity fixture JSON.",
    )
    args = parser.parse_args()

    sys.path.insert(0, str(args.gammago_dir))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest_models: List[Dict[str, Any]] = []
    for entry in CURATED_MODELS:
        ckpt_path = args.gammago_dir / entry["file"]
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        info = export_checkpoint(ckpt_path, args.out_dir, entry)
        manifest_models.append(info)
        print(
            f"Exported {info['id']:<26s} | {info['params']:>6,d} params | "
            f"{info['bytes'] / 1024:>6.1f} KB | raw Elo {info['eloRaw']}"
        )

    manifest = {
        "schemaVersion": 1,
        "boardSize": 9,
        "defaultKomi": 5.5,
        "models": manifest_models,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {args.out_dir / 'manifest.json'} ({len(manifest_models)} models)")

    if args.verify_out is not None:
        generate_parity_fixture(args.gammago_dir, args.verify_out)
        print(f"Wrote PyTorch parity fixture to {args.verify_out}")


if __name__ == "__main__":
    main()
