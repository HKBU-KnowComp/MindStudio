## MindStudio

MindStudio learns and evaluates lightweight world models for Atari-style games. This repository contains the core agent code, game wrappers, data collection scripts, generated world-model runs, and paper reproduction utilities. 

📘 arXiv: https://arxiv.org/abs/2606.16070

<img width="3858" height="2601" alt="Picture2" src="https://github.com/user-attachments/assets/abd1d781-36c7-44f3-be36-6f1f0907a3b1" />


## Repository Layout

```text
mindstudio2/
├── mindstudio/              # Core package and MindStudio agent implementation
├── scripts/                 # Entry points for data collection, WM generation, and evaluation
├── games/                   # Game environments, datasets, action lists, and bundled OC_Atari
├── experiments/mindstudio/  # Generated world-model runs and evaluation reports
├── planning_exec_logs/      # Planning execution logs used by the paper reports
├── requirements.txt         # Minimal reproduction dependencies
├── requirements-poeworld.txt
└── paper_wm_manifest.json   # Manifest of selected paper world models
```

## Setup

Use Python 3.10. The project expects to be run from the `mindstudio2` directory.

```bash
cd <mindstudio2-root>
conda create -n mindstudio2 python=3.10 -y
conda activate mindstudio2

pip install -r requirements.txt
pip install -r requirements-poeworld.txt

cd games/OC_Atari
python setup.py develop
cd ../..

export DEEPINFRA_API_KEY=your_key_here
```

`DEEPINFRA_API_KEY` is required for scripts that call hosted LLMs. Keep it in your shell environment or a local secret manager; do not commit real API keys.

## Generate A World Model

Run one game with the MindStudio agent and a predefined session:

```bash
python scripts/run_mindstudio_skiing.py --agent --data-source predefined --level default --version v6
python scripts/run_mindstudio_alien.py --agent --data-source predefined --level default --version v6
python scripts/run_mindstudio_assault.py --agent --data-source predefined --level default --version v6
python scripts/run_mindstudio_montezumarevenge.py --agent --data-source predefined --level default --version v6
```

Outputs are written under:

```text
experiments/mindstudio/<game>_<version>_<data_source>/runs/<run_id>/
```

The selected generated world model is usually available at:

```text
artifacts/wm/selected.py
```

## Benchmark Pipeline

The main benchmark driver is:

```bash
bash scripts/run_all_games_benchmark.sh [VERSION] [STEP]
```

Example:

```bash
bash scripts/run_all_games_benchmark.sh v6 1a
bash scripts/run_all_games_benchmark.sh v6 1b
bash scripts/run_all_games_benchmark.sh v6 2a
bash scripts/run_all_games_benchmark.sh v6 3
```

Supported steps:

```text
1a   Collect random 1000-step holdout sessions for all games.
1b   Collect predefined sessions for all games.
2    Same as 2a.
2a   Generate WMs from predefined sessions with compact experience format.
2b   Generate WMs from random sessions with compact experience format.
2c   Generate WMs from predefined sessions with full state/action/next_state experience.
3    Generate single-step WM evaluation reports.
4    Precompute real-environment branch lookahead caches.
5    Evaluate MindStudio WM offline planning NSP.
6    Evaluate PoE World offline planning NSP from existing checkpoints.
8    Evaluate LLM-as-WM offline planning NSP.
all  Run the full pipeline.
```

By default, `scripts/run_all_games_benchmark.sh` runs all four games:

```text
alien, assault, skiing, montezumarevenge
```

The model list is configured inside `scripts/run_all_games_benchmark.sh`. For Step 2 only, `scripts/run_wm_step2.sh` also accepts model overrides through environment variables:

```bash
STEP2_MODELS=$'deepseek-ai/DeepSeek-V4-Flash\nQwen/Qwen3-Coder-480B-A35B-Instruct-Turbo\nQwen/Qwen3-Max-Thinking' \
  bash scripts/run_wm_step2.sh 2a v6
```

## Evaluation Outputs

Single-step WM reports from Step 3 are saved to:

```text
experiments/mindstudio/<game>_<version>_predefined/wm_eval_reports/
```

MindStudio offline planning NSP reports from Step 5 are saved to:

```text
experiments/mindstudio/<game>_<version>_predefined/offline_planning_nsp_reports/
```

## PoE World Checkpoints

PoE World baselines are not trained inside `mindstudio2`. Train or reproduce them from the PoE World repository first, for example:

```bash
cd <poe-world-root>
# Run the PoE World training/reproduction commands there.
```

After training, keep the checkpoint folders under the PoE World repository root, or point MindStudio to that root with `POE_WORLD_ROOT`:

```bash
export POE_WORLD_ROOT=<poe-world-root>
bash scripts/run_all_games_benchmark.sh v6 6
```

Step 6 expects these checkpoint directories under `POE_WORLD_ROOT`:

```text
saved_checkpoints_Alien_basic2
saved_checkpoints_Assault_basic2
saved_checkpoints_Skiing_basic2
saved_checkpoints_MontezumaRevenge_basic17_player_skull
```

For example, the Alien checkpoint should be:

```text
<poe-world-root>/saved_checkpoints_Alien_basic2
```

For per-game online comparison scripts, pass the checkpoint folder directly with `POE_CK_DIR` and, if needed, the repository root with `POE_ROOT`:

```bash
POE_ROOT=<poe-world-root> \
POE_CK_DIR=<poe-world-root>/saved_checkpoints_Alien_basic2 \
  bash scripts/run_alien_wm_comparison.sh
```

PoE World reports from Step 6 are saved to:

```text
experiments/mindstudio/poeworld_<version>/offline_planning_nsp_reports/
```

LLM-as-WM reports from Step 8 are saved to:

```text
experiments/mindstudio/llmasawm_<version>/offline_planning_nsp_reports/
```



## Notes

- Generated runs, logs, frames, datasets, and checkpoints can be large and are ignored by `.gitignore`.
- PoE World evaluation reads checkpoints from `POE_WORLD_ROOT`; set it to the root of a local PoE World checkout before running Step 6.
- Atari ROM support comes from `gymnasium[atari,accept-rom-license]` and the local `games/OC_Atari` checkout.
