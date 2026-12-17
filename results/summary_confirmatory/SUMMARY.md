# Confirmatory experiment: public summary

Pre-specified experiment, frozen on 2026-12-12 and run once with no deviation from the frozen design: no optional stopping, reruns, exclusions beyond the pre-specified rule, or changes to any test or α allocation. This file releases aggregate results only. The per-trajectory output, frozen inputs, scene metadata and configuration are kept private until the project is final; their SHA-256 hashes are listed at the end so they can be verified when released.

`summary.json` holds the same aggregates in machine-readable form, copied from the frozen analysis output (proportions and metres). The collision rates, mean paths, paired differences and exact-zero counts were also recomputed independently from the per-trajectory and per-scene records and match. `docs/figures/confirm_contrasts.png` shows the intervals below; the per-method intervals in `docs/figures/confirm_methods.png` were computed separately for that figure (descriptive).

## Design

| | |
|---|---|
| Scene pool | 10,000 generated scenes, seeds 40,000-49,999 |
| Selection rule (metadata only, before planning) | first 4,000 eligible mirror scenes and first 200 mirror-free scenes, in seed order |
| Pre-specified exclusion | 150 mirror scenes whose goal lies inside the true mirror footprint |
| Detector | SegFormer-B0, fine-tuned, seed 0; temperature T = 0.811 (fitted on validation) |
| Corruption | additive Gaussian image noise, std 0.05 |
| Planner | VP-SDE, analytic Gaussian-mixture prior, 500 Euler-Maruyama steps, 16 paths per scene |
| Guidance strength | nominal λ = 1 for every guided method |
| Methods | B1, M2A@0.5, B3A@0.5, M2D@0.05, B3D@0.05 (same sampler seed per scene) |
| Runs | 4,200 scenes × 5 methods = 21,000; 0 failed |

## Decisions

One-sided exact e-tests for bounded means; p = min(1, 1/E), rounded below to two significant figures; graphical multiplicity procedure (Bretz et al., 2009) at one-sided FWER 0.025. Each row names the improvement tested; the null hypothesis is that it does not hold, and "rejected" refers to that null hypothesis.

| Hypothesis (alternative) | log E | valid p | initial level | final level | null rejected |
|---|---|---|---|---|---|
| A: collision, M2A@0.5 < B3A@0.5 | 22.37 | ≈ 1.9 × 10⁻¹⁰ | 0.020 | 0.020 | yes |
| B: clipped (±5 m) path length, M2A@0.5 < B3A@0.5 | 17.51 | ≈ 2.5 × 10⁻⁸ | 0.005 | 0.005 | yes |
| H2: collision, M2D@0.05 < B3D@0.05 | 61.19 | ≈ 2.7 × 10⁻²⁷ | 0 | 0.025 | yes |
| H3: interaction I > 0 | 21.42 | ≈ 5.0 × 10⁻¹⁰ | 0 | 0.025 | yes |

The null hypotheses of A and B were rejected at their initial levels; their weight then passed to H2, and from H2 to H3, whose null hypotheses were also rejected.

## Collision rate and path length (4,000 mirror scenes)

Per-path collision indicators are averaged within a scene, then over scenes.

| Method | Collision rate | Mean path (m) |
|---|---|---|
| B1 (no guidance) | 32.73% | 4.522 |
| M2A@0.5 (probability-weighted) | 10.90% | 4.726 |
| B3A@0.5 (binary) | 11.90% | 4.759 |
| M2D@0.05 (probability-weighted, decoupled) | 10.57% | 4.726 |
| B3D@0.05 (binary, decoupled) | 13.43% | 4.758 |

## Paired contrasts

95% whole-scene bootstrap intervals (10,000 resamples), descriptive and not multiplicity-adjusted.

| Contrast | Absolute difference | 95% CI | Relative |
|---|---|---|---|
| A: M2A − B3A, collision | −0.995 pp | −1.27 to −0.74 pp | −8.4% |
| B: M2A − B3A, clipped path | −3.35 cm | −3.95 to −2.79 cm | about −0.7% |
| H2: M2D − B3D, collision | −2.86 pp | −3.37 to −2.37 pp | −21.3% |
| H3: interaction (A effect − H2 effect) | +1.86 pp | +1.42 to +2.31 pp | |
| M2D − M2A, collision (descriptive) | −0.33 pp | −0.48 to −0.19 pp | |
| B3D − B3A, collision (descriptive) | +1.53 pp | +1.08 to +1.98 pp | |

The last two rows suggest the H3 interaction mostly reflects binary guidance worsening under the D configuration rather than probability weighting improving.

No per-scene path difference exceeded 5 m (largest 2.37 m), so the clipped and ordinary mean differences coincide in this sample. The confirmatory claim concerns the clipped estimand only.

Exact-zero differences: in 731 of 4,000 scenes (18.275%) the M2A − B3A per-scene path difference is exactly zero at full precision (M2D − B3D: 491, 12.275%). An export that rounds path lengths to six decimals shows 1,162 (29.05%) and 853 apparently identical scenes; the difference is rounding only. All guided methods take 20-24 cm longer paths than unguided B1.

## Strata (descriptive, not pre-specified)

| Stratum | n | B1 | M2A | B3A | M2D | B3D |
|---|---|---|---|---|---|---|
| Floor-contact mirror | 2,432 | 32.9% | 6.87% | 8.13% | 6.69% | 10.09% |
| Raised mirror | 1,568 | 32.5% | 17.16% | 17.75% | 16.60% | 18.61% |

## Mirror-free controls (200 scenes)

Collisions are evaluated only against the true mirror, so these scenes cannot register a collision (0% for every method by construction). False guidance activation in 3 of 200 scenes (A methods) and 5 of 200 (D methods); mean path minus B1 = 0.000 m for every method.

## Sensitivity (pre-specified, not decisive)

Complete-case and favourable-imputation analyses are identical (no failed runs). Sign-flip p ≈ 1 × 10⁻⁵ for A (resolution floor); paired t = −7.45 (A collision), −11.4 (A unclipped path), −11.1 (H2 collision). Tipping points (scenes whose reversal would undo each local test): A 12, B 8, H2 41, H3 13.

## Limitations

One detector checkpoint; one corruption at one nominal guidance strength (which does not equalize effective strength between map types and is not a validation-selected operating point); synthetic simulated scenes only; small practical effects; the path claim concerns a clipped estimand.

## Integrity (SHA-256 of private artifacts)

| Artifact | SHA-256 |
|---|---|
| frozen design | `9fa86f69d2cfac57843ccf8152c14822b8d0bc0445006e55815c5f59de59c710` |
| frozen inputs | `e894143fe3ed7df504807cc6d6739a3f68862785845575c303e635000f89e359` |
| frozen logits | `6df6ee73c0ba29f161132dd73cc23d6af6e9c4a079986fbf7be9300cf6d1a81f` |
| scene selection | `8bff572c1ab63289c79245e57ebe3268402e23fbbca69ba27fc4c32843d601c4` |
| planning audit | `54c0a2db5b2beb54beb3252b3f5309d36825712feeeb008b9b4b24b4d932631f` |
| analysis output | `e24ce3441b24ccd079fb01a215718aa4a0a277198db17f14f5dffdfd179547c8` |
| per-trajectory output | `c52c1a7a2cbfce2967837c0dcffb93581f53fb2bdf4a2310291b143bc58ebc04` |
| confirmatory configuration | `58fc6b6a8ad51e0cf096352d665889598e4785059fb81bce2de3cc1f8e01727a` |
| confirmatory scene metadata | `8911af11993d2fa36f614fb12a9cc0de2d2fd444ea053af6ee7b3865faf3f26f` |
| confirmatory split file | `8d61cdde39a98bcc9c1ea18b9dfd517b0054b3adc1010ecb7a50490b47fe015a` |

All hashes were re-verified against the local files on 2026-12-17.
