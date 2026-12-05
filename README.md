# SimpleGoBoard

A lightweight, zero-backend **9×9 Go** board that runs trained **GammaGo** neural networks (AlphaZero, PPO, TD(λ), and PUCT Monte Carlo Tree Search) **100% client-side in your browser** via Float32Array Web Worker inference.

**Play live on GitHub Pages:** https://marcobarreno.github.io/SimpleGoBoard/

## Features

- **Play vs AI:** Challenge 10 trained GammaGo neural nets — led by the **GammaGo v5 Champions** including our bootstrapped **v5 AlphaZero ResNet** (10–2 vs GNU Go L1 and 7–5 vs full-strength GNU Go L10 at MCTS-32!), the **2004 Elo** v5 PPO ResNet+M64, and the **1896 Elo** raw 0-ply v5 SiLU ConvNet — plus v4/v3 checkpoints and built-in classic bots (`Alpha-Beta 2-ply`, `Greedy Capture`, `Random`).
- **Watch AI vs AI:** Pit any two neural networks or search budgets against each other (defaults to **v5 AlphaZero vs v5 PPO ResNet**) with Play/Pause, Step, Speed control, and optional varied openings.
- **2-Player Local:** Pass-and-play on one screen with optional live neural network evaluation.
- **Live KataGo-style Analysis Overlays:**
  - **Policy Heatmap:** Top candidate moves and probabilities / MCTS visit shares.
  - **AI Territory:** Live 81-intersection ownership map predicted by v4/v5 auxiliary heads.
  - **Exact Area:** Live Tromp-Taylor area scoring breakdown (stones + enclosed territory + 5.5 komi).
- **End-of-Game Dead-Stone Scoring:** Automatically detects dead groups using 8-symmetry ownership-head consensus when both players pass, and lets you click any stone chain to toggle dead/alive manually before finalizing the score.
- **Game Review & Export:** Interactive win-probability curve, move history scrubber (`←` / `→` arrow keys), **"Play from Here"** branching, Undo, Hint, synthesized wood-and-slate audio, and **SGF export**.

## Included GammaGo Models (`models/`)

All 10 models are exported as lossless Float32 binaries (verified to `< 1e-5` numerical parity with PyTorch) totaling **790 KB**:

| Model | Architecture | Params | Size | Raw Elo | +MCTS32 | +MCTS64 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `v5_az_res24x2_boot` | MiniResNet 24ch×2 (Bootstrapped AlphaZero, GP+Aux) | 28,445 | 111 KB | **1759** | **1904** *(7-5 L10!)* | **1958** |
| `v5_ppo_res24x2_33k` | MiniResNet 24ch×2 (PPO 33k, 9×9 RF, GP+Aux) | 28,445 | 111 KB | **1848** | **1944** | **2004** |
| `v5_ppo_cnn32x3_silu_33k` | ConvNet 32ch×3 (PPO 33k, SiLU, GP+Aux) | 28,549 | 112 KB | **1896** | **1958** | ~1990 |
| `v5_td_res16_33k` | MiniResNet 16ch×1 (TD(λ) 33k, 1-ply, GP+Aux) | 8,099 | 32 KB | **1561** | — | — |
| `v4_ppo_res24x2_20k` | MiniResNet 24ch×2 (PPO 20k, 9×9 RF, GP+Aux) | 28,445 | 111 KB | 1828 | 1929 | 1993 |
| `v4_ppo_cnn32x3_silu_20k` | ConvNet 32ch×3 (PPO 20k, SiLU, GP+Aux) | 28,549 | 112 KB | 1776 | 1960 | ~1995 |
| `v4_ppo_cnn32x3_relu_20k` | ConvNet 32ch×3 (PPO 20k, ReLU, GP+Aux) | 28,549 | 112 KB | 1736 | ~1880 | ~1920 |
| `v4_ppo_cnn16_20k` | ConvNet 16ch×2 (Compact, GP+Aux) | 5,797 | 23 KB | 1623 | ~1760 | ~1810 |
| `v4_td_res16_20k` | MiniResNet 16ch×1 (1-ply TD(λ), GP+Aux) | 8,099 | 32 KB | 1539 | — | — |
| `v3_ppo_cnn_13k` | ConvNet 16ch×2 (Classic v3 PPO) | 9,415 | 37 KB | 1473 | ~1650 | ~1700 |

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
