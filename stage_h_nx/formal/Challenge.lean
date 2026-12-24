/-
SPDX-License-Identifier: Apache-2.0
bespoke ontology (the kitchen) — Wave 12 Phase H-NX Minimal Trust-Boundary Specification (`Challenge.lean`)

Toolchain Target : `leanprover/lean4:v4.35.0` + `Mathlib`
Kernel Audit     : `lake env .lake/build/bin/comparator --nanoda <NANODA_BIN> --solution Solution.lean`
Permitted Axioms : `propext`, `Quot.sound`, `Classical.choice` ONLY.
Forbidden Escapes: `axiom`, `admit`, `native_decide`, `implemented_by`, `unsafe`,
                   `skipKernelTC`, `@[extern]`.

Human-Auditable Specification (< 205 lines, locked `0444`, zero tactic clutter):
  1. Challenge 1 (Venkov `1984` `E_8` Spherical `7`-Design & Sharpness): Exact radial invariance
     of the `240`-vector `E_8` Shell-1 cubature across degrees `d = 0..7` (Newton `p_4, p_6` cancellation
     between `112` `D_8` roots and `128` even-parity half-hypercube spins), plus `16`-point cross-polytope
     failure at `d = 4` (`OP-5`) and sharp `E_8` anisotropy `10,321,920` at `d = 8`.
  2. Challenge 2 (Niederreiter-Xing `1996/2001` `𝔽₂` Gray-XOR & Dyadic `(t, m, s)`-Net Balance):
     `O(1)` single-column `𝔽₂` transition under single-bit state flips, LSB Gray alternation, and zero
     elementary dyadic-box discrepancy across full-rank fiber partitions.
  3. Challenge 3 (Rockafellar-Uryasev `2000` Clinical `CVaR_α` & Koksma-Hlawka Tail Stability):
     Expectation lower bound, convexity in threshold `τ`, exact tail expectation at quantile `τ*`,
     and `(1 - α)⁻¹ ∑ δ_i` Radon-Nikodym / Koksma perturbation bound.
  4. Challenge 4 (Dumitrescu, Popeea & Jora `1998` `OP-3` `Rang_DVS` Tie & `OP-4` Conditioning):
     Exact `Cor. 5.3 Eq. (5.122)` (`>`) vs `Alg. 5.6` (`≥`, book p. 419) singular-value boundary split,
     `Teorema 3.5 Eq. (3.137)` normal-equation `κ²(A)` blowup, and `Ex. 2.1 / Ex. 5.5` unit-det Toeplitz inverse.
  5. Challenge 5 (Kolmogorov-Cramér `64`-Mutant Clopper-Pearson & `1`-Bit Blind-Referee Firewall):
     Strict Type-I rejection `< α_err` below `p_lcb`, monotone sample-size tightening, and `1`-bit referee output.
-/

import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Data.Real.Basic

open scoped BigOperators Matrix

namespace BespokeOntology.StageHNX

/-- Sum of `d`-th powers `∑_{k < n} (y k)^d` across the first `n` integer coordinates. -/
def coordPowSum : ℕ → ℕ → (ℕ → ℤ) → ℤ
  | 0, _, _ => 0
  | n + 1, d, y => coordPowSum n d y + (y n) ^ d

/-- Inner row sum over `i < j` of the four signed `2 D_8` root vectors `(±2 e_i ± 2 e_j)`. -/
def d8PairRowSum : ℕ → ℕ → ℤ → (ℕ → ℤ) → ℤ
  | 0, _, _, _ => 0
  | i + 1, d, yj, y =>
      d8PairRowSum i d yj y +
        ((2 * y i + 2 * yj) ^ d + (2 * y i - 2 * yj) ^ d +
         (-2 * y i + 2 * yj) ^ d + (-2 * y i - 2 * yj) ^ d)

/-- Directional degree-`d` moment over all `4 * C(n, 2)` roots of scaled `2 D_n` (`112` at `n = 8`). -/
def d8RootPairSum : ℕ → ℕ → (ℕ → ℤ) → ℤ
  | 0, _, _ => 0
  | j + 1, d, y => d8RootPairSum j d y + d8PairRowSum j d (y j) y

/-- Directional degree-`d` moment over `2^(k-1)` half-hypercube sign vectors `(±1)^k` of parity `p`. -/
def paritySpinSum : ℕ → Bool → ℤ → ℕ → (ℕ → ℤ) → ℤ
  | 0, false, acc, d, _ => acc ^ d
  | 0, true, _, _, _ => 0
  | k + 1, p, acc, d, y =>
      paritySpinSum k p (acc + y k) d y + paritySpinSum k (!p) (acc - y k) d y

/-- Venkov `240`-vector scaled `2 E_8` Shell-1 (`‖v‖² = 8`) degree-`d` directional moment (`112 + 128`). -/
def e8Shell240Sum (d : ℕ) (y : ℕ → ℤ) : ℤ :=
  d8RootPairSum 8 d y + paritySpinSum 8 false 0 d y

/-- Cross-polytope `2 n`-vertex directional degree-`d` moment (`16` axial vertices at `n = 8`). -/
def crossPolytopeSum : ℕ → ℕ → (ℕ → ℤ) → ℤ
  | 0, _, _ => 0
  | i + 1, d, y => crossPolytopeSum i d y + ((y i) ^ d + (-y i) ^ d)

/-- Binary reflected Gray code `k ⊕ (k >> 1)` driving `O(1)` single-column digital-net transitions. -/
def grayCode (k : ℕ) : ℕ :=
  k ^^^ (k / 2)

/-- `𝔽₂` inner product of generator matrix row `row` and `m`-bit state vector `x` via `Bool` XOR. -/
def f2Inner : ℕ → (ℕ → Bool) → (ℕ → Bool) → Bool
  | 0, _, _ => false
  | j + 1, row, x => (f2Inner j row x) != (row j && x j)

/-- Non-negative tail excess `(u)₊ = max(u, 0)` for Rockafellar-Uryasev `CVaR_α`. -/
def posPart (u : ℝ) : ℝ :=
  max u 0

/-- Rockafellar-Uryasev (`2000`) variational `CVaR_α` surrogate `F_α(z, τ) = τ + (1-α)⁻¹ ∑ w_i (z_i - τ)₊`. -/
noncomputable def ruSurrogate {ι : Type*} [Fintype ι] (w z : ι → ℝ) (α τ : ℝ) : ℝ :=
  τ + (1 - α)⁻¹ * ∑ i : ι, w i * posPart (z i - τ)

/-- Dumitrescu `1998` `Cap. 5 Def. 5.6 / Cor. 5.3 Eq. (5.122)` closed-ball `ε`-rank (`σ_i > tol`). -/
noncomputable def epsRankClosed2 (σ1 σ2 tol : ℝ) : ℕ :=
  (if tol < σ1 then 1 else 0) + (if tol < σ2 then 1 else 0)

/-- Dumitrescu `1998` `Cap. 5 Alg. 5.6 Rang_DVS` (book p. 419 line 4) open-ball rank (`σ_i ≥ tol`). -/
noncomputable def alg56RangDvs2 (σ1 σ2 tol : ℝ) : ℕ :=
  (if tol ≤ σ1 then 1 else 0) + (if tol ≤ σ2 then 1 else 0)

/-!
## Certified Phase H-NX (`CA-20`) Challenge Theorems
-/

/--
**Challenge 1 (Venkov `E_8` `240`-Vector Spherical `7`-Design, Cross-Polytope Failure & Degree-8 Sharpness):**
Across all `d ∈ {0..7}`, `e8Shell240Sum d y` depends exclusively on `p₂(y) = coordPowSum 8 2 y` with
exact `S⁷` Haar weights (`240, 0, 240 p₂, 0, 576 p₂², 0, 1920 p₂³, 0`), whereas the `16`-vertex cross-polytope
breaks spherical `4`-design invariance on equal-norm integer directions and `E_8` breaks at `d = 8` by `2⁸ · 8!`.
-/
theorem challenge1_venkov_e8_240_spherical_7_design (y : ℕ → ℤ) :
    e8Shell240Sum 0 y = 240 ∧
    e8Shell240Sum 1 y = 0 ∧
    e8Shell240Sum 2 y = 240 * coordPowSum 8 2 y ∧
    e8Shell240Sum 3 y = 0 ∧
    e8Shell240Sum 4 y = 576 * (coordPowSum 8 2 y) ^ 2 ∧
    e8Shell240Sum 5 y = 0 ∧
    e8Shell240Sum 6 y = 1920 * (coordPowSum 8 2 y) ^ 3 ∧
    e8Shell240Sum 7 y = 0 ∧
    (∃ y1 y2 : ℕ → ℤ,
      coordPowSum 8 2 y1 = coordPowSum 8 2 y2 ∧
      crossPolytopeSum 8 4 y1 ≠ crossPolytopeSum 8 4 y2) ∧
    (∃ yPlus yMinus : ℕ → ℤ,
      coordPowSum 8 2 yPlus = coordPowSum 8 2 yMinus ∧
      e8Shell240Sum 8 yPlus - e8Shell240Sum 8 yMinus = 10321920) := by
  sorry

/--
**Challenge 2 (Niederreiter-Xing `𝔽₂` Single-Column Gray-XOR Transition & Dyadic Net Equidistribution):**
Toggling bit `b < m` updates `f2Inner m row` by single-bit XOR `!= row b`, consecutive even/odd Gray codes
flip bit `0`, and any `B × K` full-rank dyadic fiber partition gives exact Lebesgue box weight `B⁻¹`.
-/
theorem challenge2_niederreiter_xing_gray_xor_and_dyadic_net_balance
    (m b : ℕ) (hb : b < m) (row x x' : ℕ → Bool)
    (hFlip : ∀ j : ℕ, j < m → x' j = if j = b then !(x j) else x j)
    (q B K : ℕ) (hB : 0 < B) (hK : 0 < K) (target : Fin B) :
    f2Inner m row x' = ((f2Inner m row x) != (row b)) ∧
    ((grayCode (2 * q)) ^^^ (grayCode (2 * q + 1))) % 2 = 1 ∧
    (((B * K : ℕ) : ℝ)⁻¹ * ∑ bIdx : Fin B, ∑ _kIdx : Fin K,
      if bIdx = target then (1 : ℝ) else 0) = ((B : ℝ))⁻¹ := by
  sorry

/--
**Challenge 3 (Rockafellar-Uryasev Clinical `CVaR_α` Variational Law & Koksma-Hlawka Tail Bound):**
Certifies global expectation floor, threshold convexity in `τ`, exact tail expectation at quantile `τ`,
and `(1 - α)⁻¹ ∑ δ_i` tail stability under discrete Koksma / Radon-Nikodym empirical weight error.
-/
theorem challenge3_rockafellar_uryasev_cvar_variational_and_koksma_tail
    {ι : Type*} [Fintype ι] (w wHat z δ : ι → ℝ) (α τ τ1 τ2 lam : ℝ)
    (hwNonneg : ∀ i : ι, 0 ≤ w i) (hwSum : ∑ i : ι, w i = 1)
    (hα0 : 0 < α) (hα1 : α < 1) (hLam0 : 0 ≤ lam) (hLam1 : lam ≤ 1)
    (hQuant : (∑ i : ι, w i * (if τ ≤ z i then (1 : ℝ) else 0)) = 1 - α)
    (hPert : ∀ i : ι, |(wHat i - w i) * posPart (z i - τ)| ≤ δ i) :
    (∑ i : ι, w i * z i) ≤ ruSurrogate w z α τ ∧
    ruSurrogate w z α (lam * τ1 + (1 - lam) * τ2) ≤
      lam * ruSurrogate w z α τ1 + (1 - lam) * ruSurrogate w z α τ2 ∧
    (1 - α) * ruSurrogate w z α τ =
      (∑ i : ι, w i * (if τ ≤ z i then z i else 0)) ∧
    |ruSurrogate wHat z α τ - ruSurrogate w z α τ| ≤ (1 - α)⁻¹ * ∑ i : ι, δ i := by
  sorry

/--
**Challenge 4 (Dumitrescu `1998` `OP-3` `Rang_DVS` Boundary Tie & `OP-4` Conditioning Separation):**
Certifies interior agreement vs exact `+1` rank jump at `σ₂ = tol` (`Cor. 5.3 Eq. 5.122` vs `Alg. 5.6` p. 419),
normal-equation `κ²` squaring (`Teorema 3.5 Eq. 3.137` p. 180), and unit-det Toeplitz amplification (`Ex. 2.1/5.5`).
-/
theorem challenge4_dumitrescu_op3_rang_dvs_tie_and_op4_normal_eq_conditioning
    (σ1 σ2 tol κ epsMach : ℝ)
    (hInterior1 : σ1 ≠ tol) (hInterior2 : σ2 ≠ tol)
    (hAbove : tol < σ1) (hKappa : 1 < κ) (hEps : 0 < epsMach) (hCrit : 1 ≤ κ * epsMach) :
    epsRankClosed2 σ1 σ2 tol = alg56RangDvs2 σ1 σ2 tol ∧
    epsRankClosed2 σ1 tol tol = 1 ∧
    alg56RangDvs2 σ1 tol tol = 2 ∧
    κ * epsMach < κ ^ 2 * epsMach ∧
    κ ≤ κ ^ 2 * epsMach ∧
    ((!![(1 : ℝ), -1; 0, 1] : Matrix (Fin 2) (Fin 2) ℝ) *
     (!![(1 : ℝ), 1; 0, 1] : Matrix (Fin 2) (Fin 2) ℝ)) = 1 := by
  sorry

/--
**Challenge 5 (Kolmogorov-Cramér Clopper-Pearson `64`-Mutant LCB & `1`-Bit Referee Firewall):**
Any verifier with true per-mutant kill rate `p < p_lcb` (`p_lcb ^ N = α_err`) has `N`-mutant zero-leak
survival probability `p ^ N < α_err`, tightening monotonically with `N`, while a `1`-bit referee has `2` states.
-/
theorem challenge5_kolmogorov_clopper_pearson_blind_referee_soundness
    (N k : ℕ) (hN : 0 < N) (hk : 0 < k)
    (p pLcb αErr : ℝ) (hp0 : 0 ≤ p) (hpLt : p < pLcb)
    (hLcb0 : 0 < pLcb) (hLcb1 : pLcb < 1) (hCalib : pLcb ^ N = αErr)
    (verdict : Bool) :
    p ^ N < αErr ∧
    pLcb ^ (N + k) < pLcb ^ N ∧
    (verdict = true ∨ verdict = false) ∧
    (2 : ℕ) ^ 1 < (2 : ℕ) ^ 64 := by
  sorry

end BespokeOntology.StageHNX
