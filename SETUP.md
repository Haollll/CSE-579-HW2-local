# CSE 579 HW2 - Policy Gradient and Actor Critic

## Setup

```bash
conda env create -f environment.yml
conda activate cse542a1
```

## Run

### Policy Gradient
```bash
python main.py --task pg --env pendulum
python main.py --task pg --env pendulum --no_baseline
python main.py --task pg --env pendulum --no_normalize
```

### Actor Critic
```bash
# Normal (with target network)
python main.py --task actor_critic --env pendulum

# Ablation (without target network)
python main.py --task actor_critic --env pendulum --no_target
```

### SAC
```bash
python main.py --task sac --env pendulum
```

### Ant Environment (100k steps)
```bash
python main.py --task actor_critic --env ant
python main.py --task sac --env ant
```

## Output
Training reward plots are saved automatically as `.png` files after each run.
