# TouchdownRL

A from-scratch PyTorch PPO implementation for Gymnasium's `LunarLander-v3`.
It uses synchronous vectorized environments, generalized advantage estimation
(GAE), clipped policy and value losses, entropy regularization, TensorBoard,
and resumable checkpoints. Training defaults to CPU and eight environments;
four environments can be selected with `--num-envs 4` (and a compatible
`total_timesteps`).

## 1. Folder tree

```text
TouchdownRL/
├── ppo/
│   ├── __init__.py
│   ├── buffer.py          # Rollout storage and GAE
│   ├── config.py          # Typed YAML configuration and validation
│   ├── networks.py        # Actor-critic MLPs
│   ├── ppo.py             # Clipped PPO optimization
│   └── utils.py           # Seeding, envs, RNG, and checkpoints
├── tests/
│   ├── test_buffer.py
│   ├── test_config.py
│   ├── test_networks.py
│   ├── test_ppo.py
│   └── test_utils.py
├── evaluate.py            # Deterministic 100-episode evaluation
├── train.py               # Vectorized training, resume, and TensorBoard
├── config.yaml            # All training and evaluation hyperparameters
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
└── README.md
```

## 2. macOS arm64 setup (Python 3.11, including Box2D)

From this directory, install Homebrew's Python 3.11 and SWIG. The pinned
Gymnasium 1.1.1 release provides `LunarLander-v3`; SWIG is needed when
`gymnasium[box2d]` builds the `box2d-py` bindings from source.

```bash
cd /Users/test/Desktop/TouchdownRL
brew install python@3.11 swig
# Homebrew on Apple Silicon installs under /opt/homebrew.
export PATH="/opt/homebrew/bin:/opt/homebrew/opt/python@3.11/bin:$PATH"
which swig

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

Verify that Box2D and the exact environment can be constructed:

```bash
python -c "import gymnasium as gym; e = gym.make('LunarLander-v3'); print(e.observation_space, e.action_space); e.close()"
```

If an older `box2d-py` wheel is unavailable for arm64, force its source build
after installing SWIG, then reinstall the requirements:

```bash
python -m pip install --no-cache-dir --no-binary box2d-py box2d-py==2.3.5
python -m pip install -r requirements.txt
```

For the unit tests, install the development requirements:

```bash
python -m pip install -r requirements-dev.txt
pytest -q
```

## 3. Configuration

`config.yaml` contains the environment, network, PPO, logging, checkpoint, and
evaluation settings. The default rollout has `8 * 128 = 1024` transitions;
`total_timesteps` must be divisible by that batch size, and the rollout batch
must be divisible by `minibatch_size`. The supplied values satisfy both
constraints. Training requests Gymnasium's `SAME_STEP` vector autoreset mode
so final observations are available for correct truncation bootstrapping.
Keep `device: cpu` for the intended M2 setup, or use `auto` to select CUDA when
available.

## 4–5. Train, resume, and inspect

```bash
source .venv/bin/activate
python train.py --config config.yaml
```

Checkpoints are written every `checkpoint_interval` iterations and at the end
of training to `runs/lunar_lander/checkpoints/`. `latest.pt` is updated
atomically. TensorBoard logs are in `runs/lunar_lander/tensorboard/`:

```bash
tensorboard --logdir runs/lunar_lander/tensorboard
```

Resume model, optimizer, iteration, RNG, and episode-statistic state with:

```bash
python train.py --config config.yaml --resume runs/lunar_lander/checkpoints/latest.pt
# Or automatically select latest.pt in the configured run:
python train.py --config config.yaml --resume auto
```

The vector environments are reset when a checkpoint is loaded; model and
optimizer state resume at the next iteration. Only load checkpoints from
trusted sources.

## 6. Evaluate

Evaluation uses the configuration stored in the checkpoint and runs exactly
100 episodes by default. The policy is deterministic (`argmax`) unless
`deterministic: false` is set in the checkpoint configuration.

```bash
python evaluate.py --checkpoint runs/lunar_lander/checkpoints/latest.pt --episodes 100
```

The command prints mean return, standard deviation, and the fraction of
episodes with return at least 200, and writes `evaluation.json` beside the run.
The target is an average return of 200+; the script reports whether that target
was met rather than assuming it from training loss.

## Verified training result

The separate-network PPO checkpoint at
`runs/lunar_lander_16m_annealed/checkpoints/latest.pt` achieved a mean return of
**209.57 +/- 91.71** over 100 deterministic evaluation episodes, with **78%**
of episodes reaching at least 200. The successful schedule used an 8M-step
annealed run followed by an 8M-step annealed continuation; its saved configuration
and full evaluation are in `runs/lunar_lander_16m_annealed/`.

Re-evaluate that checkpoint with:

```bash
python evaluate.py \
  --checkpoint runs/lunar_lander_16m_annealed/checkpoints/latest.pt \
  --episodes 100
```

The earlier experiment directories are preserved for comparison; they are not
needed to use the verified checkpoint.
