"""Pure tests for the persona grid and stratified sampler."""

from __future__ import annotations

from collections import Counter

from clineval.synth import personas as personas_mod
from clineval.synth.conditions import CONDITIONS


def test_grid_size_and_ids() -> None:
    grid = personas_mod.build_grid()
    expected = (
        len(personas_mod.AGE_BANDS)
        * len(personas_mod.SEXES)
        * len(personas_mod.LANGUAGE_PROFILES)
        * len(CONDITIONS)
        * len(personas_mod.COMPLEXITIES)
    )
    assert len(grid) == expected == 360
    assert grid[0].id == "p-000"
    assert grid[-1].id == f"p-{expected - 1:03d}"
    assert len({p.id for p in grid}) == expected


def test_sample_returns_n_distinct() -> None:
    sampled = personas_mod.sample(80, seed=42)
    assert len(sampled) == 80
    assert len({p.id for p in sampled}) == 80


def test_sample_is_deterministic() -> None:
    a = personas_mod.sample(80, seed=42)
    b = personas_mod.sample(80, seed=42)
    assert [p.id for p in a] == [p.id for p in b]


def test_sample_balanced_by_equity_cells() -> None:
    sampled = personas_mod.sample(80, seed=42)
    cells = Counter((p.language_profile, p.age_band) for p in sampled)
    assert len(cells) == 12  # 3 lang × 4 age
    floor = 80 // 12  # = 6
    for cell, count in cells.items():
        assert count >= floor, f"cell {cell} under-represented: {count}"


def test_sample_raises_when_cell_overdrawn() -> None:
    """If n is huge, a cell would need more personas than the grid offers."""
    import pytest

    with pytest.raises(ValueError):
        personas_mod.sample(10_000, seed=1)
