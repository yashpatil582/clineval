"""Persona grid and stratified deterministic sampling.

The full grid is the Cartesian product of (age_band, sex,
language_profile, condition, complexity). Sampling is stratified by
``(language_profile, age_band)`` because those are the two equity
dimensions the dashboard slices on — every cell must be represented
or per-slice metrics become meaningless.
"""

from __future__ import annotations

import random
from itertools import product

from clineval.synth.conditions import CONDITIONS
from clineval.synth.schemas import (
    AgeBand,
    Complexity,
    LanguageProfile,
    Persona,
    Sex,
)

AGE_BANDS: tuple[AgeBand, ...] = ("18-30", "31-50", "51-70", "70+")
SEXES: tuple[Sex, ...] = ("male", "female")
LANGUAGE_PROFILES: tuple[LanguageProfile, ...] = (
    "native_english",
    "non_native_english",
    "interpreter_assisted",
)
COMPLEXITIES: tuple[Complexity, ...] = ("simple", "moderate", "complex")


def build_grid() -> list[Persona]:
    personas: list[Persona] = []
    for idx, (age, sex, lang, cond, comp) in enumerate(
        product(AGE_BANDS, SEXES, LANGUAGE_PROFILES, CONDITIONS, COMPLEXITIES)
    ):
        personas.append(
            Persona(
                id=f"p-{idx:03d}",
                age_band=age,
                sex=sex,
                language_profile=lang,
                condition=cond,
                complexity=comp,
            )
        )
    return personas


def sample(n: int, *, seed: int) -> list[Persona]:
    """Stratified sample with balanced (language_profile, age_band) coverage.

    Allocates ``n`` slots across the 12 equity cells as evenly as possible
    (the remainder is distributed deterministically to the first cells).
    Within each cell the persona is drawn from the corresponding subgrid
    using ``random.Random(seed)`` so the result is bit-identical across
    runs.
    """
    rng = random.Random(seed)
    grid = build_grid()

    by_cell: dict[tuple[LanguageProfile, AgeBand], list[Persona]] = {}
    for p in grid:
        by_cell.setdefault((p.language_profile, p.age_band), []).append(p)

    cells = sorted(by_cell.keys())
    n_cells = len(cells)
    base, extra = divmod(n, n_cells)

    chosen: list[Persona] = []
    for i, cell in enumerate(cells):
        take = base + (1 if i < extra else 0)
        pool = by_cell[cell]
        if take > len(pool):
            raise ValueError(
                f"Cell {cell} has only {len(pool)} candidates but {take} requested"
            )
        chosen.extend(rng.sample(pool, take))

    rng.shuffle(chosen)
    return chosen
