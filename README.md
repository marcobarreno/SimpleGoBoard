# SimpleGoBoard

A lightweight, zero-backend **9×9 Go** board that runs trained **GammaGo** neural networks (PPO, TD(λ), and PUCT Monte Carlo Tree Search) **100% client-side in your browser** via Float32Array Web Worker inference.

**Play live on GitHub Pages:** https://marcobarreno.github.io/SimpleGoBoard/

## Features

- **Play vs AI:** Challenge 6 trained GammaGo neural nets (from compact 1473 Elo v3 ConvNets up to the **1993 Elo** v4 MiniResNet + 64-sim PUCT MCTS) or built-in classic bots (`Alpha-Beta 2-ply`, `Greedy Capture`, `Random`).
- **Watch AI vs AI:** Pit any two neural networks or search budgets against each other with Play/Pause, Step, Speed control, and optional varied openings.
- **2-Player Local:** Pass-and-play on one screen with optional live neural network evaluation.
- **Live KataGo-style Analysis Overlays:**
  - **Policy Heatmap:** Top candidate moves and probabilities / MCTS visit shares.
  - **AI Territory:** Live 81-intersection ownership map predicted by v4 auxiliary heads.
  - **Exact Area:** Live Tromp-Taylor area scoring breakdown (stones + enclosed territory + 5.5 komi).
- **Game Review & Export:** Interactive win-probability curve, move history scrubber (`←` / `→` arrow keys), **"Play from Here"** branching, Undo, Hint, synthesized wood-and-slate audio, and **SGF export**.

## Included GammaGo Models (`models/`)

All 6 models are exported as lossless Float32 binaries (verified to `< 1e-5` numerical parity with PyTorch) totaling only **425 KB**:

| Model | Architecture | Params | Size | Raw Elo | +MCTS32 | +MCTS64 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `v4_ppo_res24x2_20k` | MiniResNet 24ch×2 (9×9 RF, ReLU, GP+Aux) | 28,445 | 111 KB | **1828** | **1929** | **1993** |
| `v4_ppo_cnn32x3_silu_20k` | ConvNet 32ch×3 (SiLU, GP+Aux) | 28,549 | 112 KB | **1776** | **1960** | ~1995 |
| `v4_ppo_cnn32x3_relu_20k` | ConvNet 32ch×3 (ReLU, GP+Aux) | 28,549 | 112 KB | **1736** | ~1880 | ~1920 |
| `v4_ppo_cnn16_20k` | ConvNet 16ch×2 (Compact, GP+Aux) | 5,797 | 23 KB | **1623** | ~1760 | ~1810 |
| `v4_td_res16_20k` | MiniResNet 16ch×1 (1-ply TD(λ), GP+Aux) | 8,099 | 32 KB | **1539** | — | — |
| `v3_ppo_cnn_13k` | ConvNet 16ch×2 (Classic v3 PPO) | 9,415 | 37 KB | **1473** | ~1650 | ~1700 |

## Running Locally

Because ES modules and Web Workers load assets via `fetch()`, serve the directory with any static HTTP server:

```bash
python3 -m http.server 8000
# Open http://localhost:8000
```

## Exporting New GammaGo Checkpoints

```bash
/path/to/GammaGo/.venv/bin/python scripts/export_gammago_models.py \
  --gammago-dir /path/to/GammaGo \
  --verify-out /tmp/parity_fixture.json

node scripts/verify_parity.mjs /tmp/parity_fixture.json
```
