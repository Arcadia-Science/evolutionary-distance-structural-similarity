"""Pydantic config models, validation, and stable hashing (spec §4).

No magic numbers in code: everything the science depends on is a field here, so a run is
reproducible from ``(config.yaml, git_sha)`` alone.

Deviations from spec §4, each with a reason:

* ``beta`` rejects values ``< -2`` and treats ``beta <= -2 + eps`` as the caterpillar
  limit. At beta = -2 exactly, Aldous' weights involve ``gammaln(0) = +inf`` at both
  ends of the split, so ``logw - logw.max()`` is ``inf - inf`` and the weights come out
  NaN. The spec's own ``config/mvp.yaml`` leads with ``beta: -2.0``, which would kill
  the sweep on cell 0.
* ``height_model`` is exposed rather than hard-coded, per spec §6.1's ``assign_node_ages``.
* ``h_max_epsilon`` is a field because it *is* the censoring ceiling (see
  :mod:`.observables`): d-hat diverges as ``q -> q_floor``, so the epsilon sets how deep
  the deepest representable pair is. Leaving it hard-coded would bury a modelling choice.
* ``sigma_max`` caps ``sigma_of_d``. Without it, the structural noise sd exceeds the whole
  structural signal past d ~ 10, so the deep end flattens from y-noise swamping and clip
  bias as well as from the errors-in-variables effect the study exists to measure.
* Mediating bands are reliability-based, not raw-identity-based. The identity floor is
  ``p_inv + (1 - p_inv) * sum(pi^2)``, so an absolute ``q < 0.10`` "midnight" band is
  unreachable for ``p_inv > 0.043`` and ``midnight_frac`` would be identically zero.
"""

import hashlib
import json
import math
import warnings
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .regimes import ALL_SCENARIOS, ToleranceSpec

# beta = -2 is the caterpillar limit; anything at or below this is handled analytically.
BETA_CATERPILLAR_EPS = 1e-9


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TreeAxes(_Base):
    n_taxa: list[int] = Field(min_length=1)
    # Axis A. Target MEAN PAIRWISE distance (subs/site), NOT root-to-tip: normalising on
    # mean pairwise distance is what disentangles depth (A) from shape (B). See spec §6.1.
    mean_pw_distance: list[float] = Field(min_length=1)
    # Aldous beta-splitting: -2 -> comb, -1.5 -> PDA, 0 -> Yule, +inf -> balanced.
    beta: list[float] = Field(min_length=1)
    clock_cv: list[float] = Field(min_length=1)
    height_model: Literal["coalescent", "uniform"] = "coalescent"

    @field_validator("beta")
    @classmethod
    def _beta_in_range(cls, v: list[float]) -> list[float]:
        bad = [b for b in v if b < -2.0]
        if bad:
            raise ValueError(
                f"beta must be >= -2 (Aldous' support); got {bad}. "
                "beta = -2 is the caterpillar limit and is handled analytically."
            )
        return v

    @field_validator("n_taxa")
    @classmethod
    def _n_taxa_sane(cls, v: list[int]) -> list[int]:
        if any(n < 4 for n in v):
            raise ValueError(f"n_taxa must be >= 4 to form clade blocks; got {v}")
        return v

    @field_validator("mean_pw_distance", "clock_cv")
    @classmethod
    def _non_negative(cls, v: list[float]) -> list[float]:
        if any(x < 0 for x in v):
            raise ValueError(f"must be non-negative; got {v}")
        return v


class SubstitutionModel(_Base):
    matrix: Literal["LG", "WAG", "JTT"] = "WAG"
    gamma_alpha: list[float] = Field(default=[1.0], min_length=1)
    p_inv: list[float] = Field(default=[0.0], min_length=1)
    seq_length: list[int] = Field(default=[300], min_length=1)

    @field_validator("gamma_alpha")
    @classmethod
    def _alpha_positive(cls, v: list[float]) -> list[float]:
        if any(a <= 0 for a in v):
            raise ValueError(f"gamma_alpha must be > 0; got {v}")
        return v

    @field_validator("p_inv")
    @classmethod
    def _p_inv_unit(cls, v: list[float]) -> list[float]:
        if any(not 0.0 <= p < 1.0 for p in v):
            raise ValueError(f"p_inv must be in [0, 1); got {v}")
        return v


class RelationshipSpec(_Base):
    name: Literal["linear", "chothia_lesk", "ou_saturating", "sigmoid", "two_compartment"]
    # Which quantity the form is NATIVE in. Fitting is always done in H-space (spec §6.6a);
    # d-native forms convert via substitution.distance_from_identity.
    x_variable: Literal["d", "H"]
    params: dict[str, list[float]]

    @field_validator("params")
    @classmethod
    def _params_non_empty(cls, v: dict[str, list[float]]) -> dict[str, list[float]]:
        if not v or any(len(g) == 0 for g in v.values()):
            raise ValueError("every parameter needs at least one grid value")
        return v


class NoiseModel(_Base):
    sigma0: list[float] = Field(default=[0.02], min_length=1)
    sigma1: list[float] = Field(default=[0.0], min_length=1)
    # Cap on sigma_of_d. Beyond d ~ 10 an uncapped sigma1 = 0.05 makes the noise sd exceed
    # the entire structural signal, adding y-noise swamping and [0,1]-clip bias on top of
    # the errors-in-variables attenuation, which then cannot be attributed cleanly.
    sigma_max: float = 0.25


class MediatingBands(_Base):
    """Bands for the mediating summaries (spec §6.8), defined on reliability.

    Reliability is the spec §6.4 quantity and is comparable across ``p_inv`` and ``alpha``;
    raw identity bands are not, because the identity floor moves with ``p_inv``.
    ``twilight``/``midnight`` are retained as secondary columns but are defined on
    *floor-relative* identity ``(q - q_floor) / (1 - q_floor)`` for the same reason.
    """

    reliability_cuts: list[float] = Field(default=[0.5, 0.1])
    twilight_rel_identity: tuple[float, float] = (0.10, 0.30)
    midnight_rel_identity: float = 0.10

    @model_validator(mode="after")
    def _consistent_bands(self):
        lo, hi = self.twilight_rel_identity
        cuts = [lo, hi, self.midnight_rel_identity, *self.reliability_cuts]
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in cuts):
            raise ValueError("Band thresholds must be finite and within [0, 1]")
        if not lo < hi:
            raise ValueError("Twilight bounds must be strictly increasing")
        if self.midnight_rel_identity != lo:
            raise ValueError("Midnight upper bound must equal twilight lower bound")
        return self


class Inference(_Base):
    # `identity_inverse` inverts the exact expected-identity curve: the constrained
    # binomial MLE for the match count, NOT the full amino-acid ML distance (which also
    # uses which residues matched and carries strictly more information). The old name
    # `exact_ml` overstated it and is accepted as a deprecated alias.
    distance_estimator: Literal["identity_inverse", "exact_ml", "kimura", "identity_raw"] = (
        "identity_inverse"
    )
    candidate_forms: list[str] = Field(min_length=1)
    bootstrap: int = 500
    # Aim for ~this many clade blocks. A fixed height cut (the spec's earlier
    # block_cut_fraction) yields only ~3 blocks, so the bootstrap resamples a ~10-point
    # discrete distribution and the percentile CIs are meaningless.
    block_target_count: int = 16
    # Dirichlet weighting avoids the self-pairs that index-resampling creates when a block
    # is drawn twice (tip vs its own clone at d = 0 against the undefined S diagonal).
    bootstrap_scheme: Literal["dirichlet", "index"] = "dirichlet"
    # The censoring ceiling: H is clamped to (1 - q_floor - h_max_epsilon) before being
    # converted to a distance, so the converted d-hat stays finite.
    h_max_epsilon: float = 1e-3
    # `censor` keeps saturated pairs at the ceiling. `drop` removes them, which deletes the
    # many-to-one smear that *is* the outer horizon -- keep it as a sensitivity only.
    saturation_policy: Literal["censor", "drop"] = "censor"

    @field_validator("distance_estimator")
    @classmethod
    def _canonicalise_estimator(cls, v: str) -> str:
        return "identity_inverse" if v == "exact_ml" else v

    @field_validator("bootstrap")
    @classmethod
    def _bootstrap_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"bootstrap must be >= 0 (0 disables); got {v}")
        return v

    @field_validator("block_target_count")
    @classmethod
    def _blocks_enough(cls, v: int) -> int:
        if v < 5:
            raise ValueError(
                f"block_target_count must be >= 5; got {v}. Below ~5 blocks the "
                "percentile bootstrap is unreliable -- prefer the GLS/mixed-model CI."
            )
        return v


class Scoring(_Base):
    param_rel_tol: float = 0.25
    ci_level: float = 0.95
    # Kept only so historical legacy configuration hashes remain reproducible.
    require_ci_coverage: bool = Field(default=True, deprecated=True)

    @model_validator(mode="before")
    @classmethod
    def _deprecated_coverage(cls, values):
        if isinstance(values, dict) and "require_ci_coverage" in values:
            warnings.warn(
                "require_ci_coverage is deprecated and has no scoring effect; "
                "retain it only for historical configuration hash replay.",
                DeprecationWarning,
                stacklevel=2,
            )
        return values

    # Iso-power threshold used to place the inner/outer horizons.
    power_threshold: float = 0.8

    @field_validator("ci_level", "power_threshold")
    @classmethod
    def _unit_interval(cls, v: float) -> float:
        if not 0.0 < v < 1.0:
            raise ValueError(f"must be in (0, 1); got {v}")
        return v


class Runtime(_Base):
    replicates: int = 300
    simulator: Literal["native", "aliSim"] = "native"
    n_jobs: int = -1
    seed: int = 20260101
    results_dir: str = "results/mvp"
    dump_pairs: bool = False
    # Legacy is retained for exact replay of previously saved configurations.
    # New studies use scientific_v1 by default.
    seed_policy: Literal["legacy", "scientific_v1"] = "scientific_v1"


class SweepConfig(_Base):
    name: str
    tree_axes: TreeAxes
    substitution: SubstitutionModel
    relationships: list[RelationshipSpec] = Field(min_length=1)
    noise: NoiseModel
    inference: Inference
    scoring: Scoring
    runtime: Runtime
    mediating: MediatingBands = Field(default_factory=MediatingBands)
    # Score all declared resolutions on the same replicate, never as new simulations.
    # Defaults name all three explicitly in the resolved config; each individual
    # ToleranceSpec still requires delta_rel.
    resolution_scenarios: list[ToleranceSpec] = Field(
        default_factory=lambda: list(ALL_SCENARIOS), min_length=1
    )

    @field_validator("resolution_scenarios")
    @classmethod
    def _unique_resolutions(cls, scenarios):
        import re

        labels = [s.named().label for s in scenarios]
        if len(set(labels)) != len(labels):
            raise ValueError("resolution scenario labels must be unique")
        if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", label) for label in labels):
            raise ValueError(
                "resolution labels must use letters, numbers, dots, hyphens or underscores"
            )
        return [s.named() for s in scenarios]

    @model_validator(mode="after")
    def _reject_unidentifiable_generating_forms(self) -> "SweepConfig":
        """``two_compartment``'s four parameters enter through only three combinations.

        ``S(d) = clip[A(1 - exp(-k_core d)) + B d, 0, 1]`` with ``A = w * S_core_inf`` and
        ``B = (1 - w) * s_periph``, so e.g. ``(w, S_core_inf, s_periph) = (0.5, 0.6, 0.1)``
        and ``(0.6, 0.5, 0.125)`` give identical curves at every distance. No amount of
        data separates them, so four-parameter recovery scoring would be measuring nothing
        and ordinary regular-model AIC does not apply. Fit ``(A, B, k_core)`` or fix one
        original parameter externally before using this form as a generating relationship.
        """
        for rel in self.relationships:
            if rel.name == "two_compartment":
                raise ValueError(
                    "two_compartment is structurally unidentifiable as parameterised: "
                    "w, S_core_inf and s_periph enter only via A = w*S_core_inf and "
                    "B = (1-w)*s_periph, so parameter-recovery scoring on all four is "
                    "meaningless. Reparameterise to (A, B, k_core) or fix one parameter "
                    "before generating or fitting it."
                )
        return self

    @model_validator(mode="after")
    def _candidates_include_truth(self) -> "SweepConfig":
        known = set(RelationshipSpec.model_fields["name"].annotation.__args__)  # type: ignore[attr-defined]
        if "two_compartment" in self.inference.candidate_forms:
            raise ValueError(
                "two_compartment candidate is structurally unidentifiable; reparameterise first"
            )
        if self.runtime.simulator != "native":
            raise ValueError("Only the native simulator is implemented; aliSim is not available")
        unknown = set(self.inference.candidate_forms) - known
        if unknown:
            raise ValueError(f"unknown candidate_forms: {sorted(unknown)}")
        for rel in self.relationships:
            if rel.name not in self.inference.candidate_forms:
                raise ValueError(
                    f"generating form {rel.name!r} is not in candidate_forms "
                    f"{self.inference.candidate_forms}; parameter recovery would be "
                    "unscoreable because the true form is never fit."
                )
        return self

    @property
    def config_hash(self) -> str:
        """First 12 hex chars of the sha256 of the canonicalised, *validated* config.

        Hashing after validation and defaulting means two YAML files that differ only in
        whether they spell out a default hash identically -- which is what you want, since
        they describe the same run.
        """
        payload = self.model_dump(mode="json")
        if self.runtime.seed_policy == "legacy":
            payload["runtime"].pop("seed_policy")
        else:
            payload["scoring"].pop("require_ci_coverage")
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    @property
    def seed_hash(self) -> str:
        """Scientific stream identity; operational and analysis settings do not reseed.

        Grid/cell ordering remains part of the simulation protocol. Legacy mode
        preserves all saved stream identities, including its operational sensitivity.
        """
        if self.runtime.seed_policy == "legacy":
            return self.config_hash
        payload = {
            "version": "scientific_v1",
            "tree_axes": self.tree_axes.model_dump(mode="json"),
            "substitution": self.substitution.model_dump(mode="json"),
            "relationships": [r.model_dump(mode="json") for r in self.relationships],
            "noise": self.noise.model_dump(mode="json"),
            "seed": self.runtime.seed,
            "simulator": self.runtime.simulator,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def load_config(path: str | Path) -> SweepConfig:
    """Load, validate, and return a SweepConfig. ``cfg.config_hash`` is stable."""
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    return SweepConfig.model_validate(raw)


def axis_a_reach(cfg: SweepConfig) -> dict:
    """Report how far the axis-A grid pushes pairs past the reliability horizon.

    A grid whose deepest cell leaves every pair at high reliability cannot show an outer
    boundary, so power vs depth is a ramp rather than a band and the M1 acceptance test
    fails for a configuration reason. This is advisory rather than a hard validator,
    because the honest answer depends on the realised distance *distribution*, not just
    its mean -- but the mean is a cheap and telling first look.

    Imported lazily to keep :mod:`.config` free of numeric dependencies at import time.
    """
    from .relationships import distance_reliability

    deepest = max(cfg.tree_axes.mean_pw_distance)
    alpha = min(cfg.substitution.gamma_alpha)
    p_inv = min(cfg.substitution.p_inv)
    rel_at_mean = float(
        distance_reliability([deepest], matrix=cfg.substitution.matrix, alpha=alpha, p_inv=p_inv)[0]
    )
    return {
        "deepest_mean_pw_distance": deepest,
        "reliability_at_deepest_mean": rel_at_mean,
        "reaches_outer_horizon": rel_at_mean < 0.5,
    }
