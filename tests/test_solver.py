from __future__ import annotations

from pathlib import Path

import numpy as np
from rdkit import Chem

from geometric_pharmacophore_alignment.docking import (
    ExcludedVolume,
    InteractionSite,
    clash_penalty,
    dock_targets,
    has_steric_clash,
    load_targets,
    score_pose,
    write_sdf,
)


def test_score_pose_rewards_exact_feature_match() -> None:
    coords = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=float)
    lookup = {
        "Acceptor": coords[:1],
        "Donor": np.empty((0, 3), dtype=float),
        "Hydrophobe": np.empty((0, 3), dtype=float),
        "Aromatic": np.empty((0, 3), dtype=float),
    }
    sites = (
        InteractionSite(family="Acceptor", position=np.array([0.0, 0.0, 0.0]), weight=1.4),
    )
    assert score_pose(coords, lookup, sites) == 1.4


def test_clash_penalty_detects_overlap() -> None:
    coords = np.array([[0.0, 0.0, 0.0]], dtype=float)
    spheres = (ExcludedVolume(center=np.array([0.5, 0.0, 0.0]), radius=1.2),)
    assert clash_penalty(coords, spheres) > 0.0
    assert has_steric_clash(coords, spheres)


def test_solver_runs_all_sample_targets(tmp_path: Path) -> None:
    targets = load_targets(Path(__file__).resolve().parents[1] / "data" / "targets.json")
    results = dock_targets(targets, num_conformers=24, refine_top_n=3)

    assert len(results) == 5
    assert [result.target_name for result in results] == [target.name for target in targets]

    for target, result in zip(targets, results, strict=True):
        assert result.score > 0.0
        assert result.score_ratio > 0.15
        coords = np.array(result.molecule.GetConformer().GetPositions(), dtype=float)
        assert not has_steric_clash(coords, target.excluded_volumes)
        assert result.molecule.GetNumAtoms() == Chem.MolFromSmiles(target.smiles).GetNumAtoms()

    output_path = tmp_path / "docked_poses.sdf"
    write_sdf(results, output_path)
    assert output_path.exists()

    supplier = Chem.SDMolSupplier(str(output_path), removeHs=False)
    molecules = [molecule for molecule in supplier if molecule is not None]
    assert len(molecules) == 5
