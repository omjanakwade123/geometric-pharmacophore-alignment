# Geometric Pharmacophore Alignment

This repository implements the `geometric-pharmacophore-alignment` task from the Andela assessment.

The solver:

- parses the provided `targets.json`
- generates 3D conformers from each SMILES with RDKit
- annotates ligand atoms with donor, acceptor, hydrophobe, and aromatic features
- aligns conformers to the pharmacophore sites using rigid transforms from feature-point assignments
- refines promising poses with local optimization against the task scoring function
- rejects poses that clash with excluded-volume spheres
- writes the best surviving pose for each target to a single SDF file

## Project layout

- `src/geometric_pharmacophore_alignment/`: docking engine and CLI
- `tests/`: focused scoring, clash, and end-to-end tests
- `data/targets.json`: local copy of the provided input for reproducible testing

## Local usage

Create the environment and install dependencies:

```bash
uv sync --dev
```

Run the solver against the bundled sample targets:

```bash
uv run python -m geometric_pharmacophore_alignment.cli --input data/targets.json --output results/docked_poses.sdf
```

Run tests:

```bash
uv run pytest
```

## Docker usage

Build:

```bash
docker build -t geometric-pharmacophore-alignment .
```

Run with task-compatible paths:

```bash
docker run --rm ^
  -v "%cd%\\data:/root/data" ^
  -v "%cd%\\results:/root/results" ^
  geometric-pharmacophore-alignment
```

The container defaults to:

- input: `/root/data/targets.json`
- output: `/root/results/docked_poses.sdf`
