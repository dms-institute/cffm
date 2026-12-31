# Start here: CFFM

CFFM (Cognitive Flow Field Model) tests whether reasoning can come from flow over a structured world model, with Formal English Language (FEL) types as constraints, instead of from a language model.

## Read in

1. [README.md](README.md): the idea, what was tested, and what lost to simple baselines.
2. [v0.1 report](docs/CFFM_v0.1_REPORT.md): the full write-up.
3. [Experiment log](docs/EXPERIMENTS_LOG.md): the raw notes behind each stage.
4. `src/fel_field.py`, then `src/fel.py`: the field and the FEL checker.

## Setup

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python3 chat.py
```

It runs on a CPU. The older 3D-grid and sheaf experiments also need PyTorch.

## Good first tasks

1. Reproduce one result in `results/` and report any difference.
2. Add a stronger baseline to the 80-puzzle benchmark.
3. Look into why ARC-Challenge scores below chance.

Report results that go against the model as plainly as ones that support it.

## How to contribute

1. Create a branch from `main` and keep the change small.
2. Open a pull request against `main` on [DMSI Git](https://git.dmsinstitute.org/DMSI/cffm).

## Who to ask

David (DMSI). Ask in your pull request, or email contact@dmsinstitute.org.
