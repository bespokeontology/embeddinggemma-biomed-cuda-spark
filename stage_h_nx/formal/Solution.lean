/-
SPDX-License-Identifier: Apache-2.0
bespoke ontology (the kitchen) — Wave 12 Phase H-NX Machine-Checked Proofs (`Solution.lean`)

Complete proofs of all five theorems declared in `Challenge.lean` using only standard Lean 4
foundational rules (`propext`, `Quot.sound`, `Classical.choice`).
-/

import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.MeasureTheory.Integral.Bochner.Basic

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
## Internal Supporting Lemmas for Venkov `E_8` Spherical `7`-Design (Challenge 1)
-/

private def fullSpinSum (k : ℕ) (acc : ℤ) (d : ℕ) (y : ℕ → ℤ) : ℤ :=
  paritySpinSum k false acc d y + paritySpinSum k true acc d y

private def diffSpinSum (k : ℕ) (acc : ℤ) (d : ℕ) (y : ℕ → ℤ) : ℤ :=
  paritySpinSum k false acc d y - paritySpinSum k true acc d y

private lemma parity_two_eq_full_add_diff (k : ℕ) (acc : ℤ) (d : ℕ) (y : ℕ → ℤ) :
    2 * paritySpinSum k false acc d y = fullSpinSum k acc d y + diffSpinSum k acc d y := by
  unfold fullSpinSum diffSpinSum
  ring

private lemma fullSpin_succ (k : ℕ) (acc : ℤ) (d : ℕ) (y : ℕ → ℤ) :
    fullSpinSum (k + 1) acc d y =
      fullSpinSum k (acc + y k) d y + fullSpinSum k (acc - y k) d y := by
  simp only [fullSpinSum, paritySpinSum, Bool.not_false, Bool.not_true]
  ring

private lemma diffSpin_succ (k : ℕ) (acc : ℤ) (d : ℕ) (y : ℕ → ℤ) :
    diffSpinSum (k + 1) acc d y =
      diffSpinSum k (acc + y k) d y - diffSpinSum k (acc - y k) d y := by
  simp only [diffSpinSum, paritySpinSum, Bool.not_false, Bool.not_true]
  ring

private lemma fullSpin_d0 (k : ℕ) (acc : ℤ) (y : ℕ → ℤ) :
    fullSpinSum k acc 0 y = (2 : ℤ) ^ k := by
  induction k generalizing acc with
  | zero => simp [fullSpinSum, paritySpinSum]
  | succ k ih => rw [fullSpin_succ, ih, ih, pow_succ]; ring

private lemma fullSpin_d1 (k : ℕ) (acc : ℤ) (y : ℕ → ℤ) :
    fullSpinSum k acc 1 y = (2 : ℤ) ^ k * acc := by
  induction k generalizing acc with
  | zero => simp [fullSpinSum, paritySpinSum]
  | succ k ih => rw [fullSpin_succ, ih, ih, pow_succ]; ring

private lemma fullSpin_d2 (k : ℕ) (acc : ℤ) (y : ℕ → ℤ) :
    fullSpinSum k acc 2 y = (2 : ℤ) ^ k * (acc ^ 2 + coordPowSum k 2 y) := by
  induction k generalizing acc with
  | zero => simp [fullSpinSum, paritySpinSum, coordPowSum]
  | succ k ih => rw [fullSpin_succ, ih, ih, coordPowSum, pow_succ]; ring

private lemma fullSpin_d3 (k : ℕ) (acc : ℤ) (y : ℕ → ℤ) :
    fullSpinSum k acc 3 y = (2 : ℤ) ^ k * (acc ^ 3 + 3 * acc * coordPowSum k 2 y) := by
  induction k generalizing acc with
  | zero => simp [fullSpinSum, paritySpinSum, coordPowSum]
  | succ k ih => rw [fullSpin_succ, ih, ih, coordPowSum, pow_succ]; ring

private lemma fullSpin_d4 (k : ℕ) (acc : ℤ) (y : ℕ → ℤ) :
    fullSpinSum k acc 4 y =
      (2 : ℤ) ^ k * (acc ^ 4 + 6 * acc ^ 2 * coordPowSum k 2 y +
        3 * (coordPowSum k 2 y) ^ 2 - 2 * coordPowSum k 4 y) := by
  induction k generalizing acc with
  | zero => simp [fullSpinSum, paritySpinSum, coordPowSum]
  | succ k ih => rw [fullSpin_succ, ih, ih, coordPowSum, coordPowSum, pow_succ]; ring

private lemma fullSpin_d5 (k : ℕ) (acc : ℤ) (y : ℕ → ℤ) :
    fullSpinSum k acc 5 y =
      (2 : ℤ) ^ k * (acc ^ 5 + 10 * acc ^ 3 * coordPowSum k 2 y +
        15 * acc * (coordPowSum k 2 y) ^ 2 - 10 * acc * coordPowSum k 4 y) := by
  induction k generalizing acc with
  | zero => simp [fullSpinSum, paritySpinSum, coordPowSum]
  | succ k ih => rw [fullSpin_succ, ih, ih, coordPowSum, coordPowSum, pow_succ]; ring

private lemma fullSpin_d6 (k : ℕ) (acc : ℤ) (y : ℕ → ℤ) :
    fullSpinSum k acc 6 y =
      (2 : ℤ) ^ k * (acc ^ 6 + 15 * acc ^ 4 * coordPowSum k 2 y +
        45 * acc ^ 2 * (coordPowSum k 2 y) ^ 2 - 30 * acc ^ 2 * coordPowSum k 4 y +
        15 * (coordPowSum k 2 y) ^ 3 - 30 * coordPowSum k 2 y * coordPowSum k 4 y +
        16 * coordPowSum k 6 y) := by
  induction k generalizing acc with
  | zero => simp [fullSpinSum, paritySpinSum, coordPowSum]
  | succ k ih => rw [fullSpin_succ, ih, ih, coordPowSum, coordPowSum, coordPowSum, pow_succ]; ring

private lemma fullSpin_d7 (k : ℕ) (acc : ℤ) (y : ℕ → ℤ) :
    fullSpinSum k acc 7 y =
      (2 : ℤ) ^ k * (acc ^ 7 + 21 * acc ^ 5 * coordPowSum k 2 y +
        105 * acc ^ 3 * (coordPowSum k 2 y) ^ 2 - 70 * acc ^ 3 * coordPowSum k 4 y +
        105 * acc * (coordPowSum k 2 y) ^ 3 - 210 * acc * coordPowSum k 2 y * coordPowSum k 4 y +
        112 * acc * coordPowSum k 6 y) := by
  induction k generalizing acc with
  | zero => simp [fullSpinSum, paritySpinSum, coordPowSum]
  | succ k ih => rw [fullSpin_succ, ih, ih, coordPowSum, coordPowSum, coordPowSum, pow_succ]; ring

/-!
### Alternating Spin-Sum Identities (Venkov `E_8` Degree-8 Anisotropy)

`diffSpinSum k acc d y` is the signed sum over the `2^k` sign vectors.  Expanding
`(acc + S)^d` in powers of `acc` and applying the finite-difference recurrence gives
`diffSpinSum k 0 d y = 0` for `d < k` and `diffSpinSum k 0 k y = 2^k * k! * ∏ y_i`.
-/

private lemma diffSpinSum_eq_sum (k : ℕ) (acc : ℤ) (d : ℕ) (y : ℕ → ℤ) :
    diffSpinSum k acc d y =
      ∑ S ∈ (Finset.range k).powerset,
        (-1 : ℤ) ^ S.card *
          (acc + (∑ i ∈ Finset.range k, y i) - 2 * (∑ i ∈ S, y i)) ^ d := by
  induction k generalizing acc with
  | zero =>
      simp [diffSpinSum, paritySpinSum]
  | succ k ih =>
      rw [diffSpin_succ, ih (acc + y k), ih (acc - y k), ← Finset.sum_sub_distrib]
      rw [Finset.range_add_one, Finset.powerset_insert]
      have hkrange : k ∉ Finset.range k := by simp
      have hdisj : Disjoint ((Finset.range k).powerset)
          ((Finset.range k).powerset.image (insert k)) := by
        rw [Finset.disjoint_left]
        intro T hT hTim
        rw [Finset.mem_image] at hTim
        obtain ⟨S, hS, rfl⟩ := hTim
        exact hkrange (Finset.mem_powerset.mp hT (Finset.mem_insert_self k S))
      have hinj : Set.InjOn (insert k)
          (((Finset.range k).powerset : Finset (Finset ℕ)) : Set (Finset ℕ)) := by
        intro S hS T hT hST
        ext i
        by_cases hi : i = k
        · have hkS : k ∉ S := fun h => hkrange (Finset.mem_powerset.mp hS h)
          have hkT : k ∉ T := fun h => hkrange (Finset.mem_powerset.mp hT h)
          rw [hi]
          simp [hkS, hkT]
        · have h := Finset.ext_iff.mp hST i
          simpa [hi] using h
      rw [Finset.sum_union hdisj, Finset.sum_image hinj, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun S hS => ?_)
      have hkS : k ∉ S := fun h => hkrange (Finset.mem_powerset.mp hS h)
      have hcard : (insert k S).card = S.card + 1 := Finset.card_insert_of_notMem hkS
      have hsumS : (∑ i ∈ insert k S, y i) = y k + ∑ i ∈ S, y i := Finset.sum_insert hkS
      have hsumK : (∑ i ∈ insert k (Finset.range k), y i) =
          y k + ∑ i ∈ Finset.range k, y i := Finset.sum_insert hkrange
      rw [hcard, hsumS, hsumK, pow_succ]
      ring

private lemma pow_sub_pow_eq (A b : ℤ) (d : ℕ) :
    (A + b) ^ d - (A - b) ^ d =
      ∑ m ∈ Finset.range (d + 1),
        if (m + d) % 2 = 1 then
          (Nat.choose d m : ℤ) * 2 * b ^ (d - m) * A ^ m
        else 0 := by
  rw [add_pow A b d, sub_pow A b d, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun m hm => ?_)
  by_cases h : (m + d) % 2 = 1
  · rw [if_pos h]
    have hodd : Odd (m + d) := Nat.odd_iff.mpr h
    rw [hodd.neg_one_pow]
    ring
  · rw [if_neg h]
    have heven : Even (m + d) := Nat.even_iff.mpr (by omega)
    rw [heven.neg_one_pow]
    ring

private lemma diffSpinSum_zero_succ (k d : ℕ) (y : ℕ → ℤ) :
    diffSpinSum (k + 1) 0 d y =
      ∑ m ∈ Finset.range (d + 1),
        if (m + d) % 2 = 1 then
          (Nat.choose d m : ℤ) * 2 * (y k) ^ (d - m) * diffSpinSum k 0 m y
        else 0 := by
  rw [diffSpinSum_eq_sum]
  rw [Finset.range_add_one, Finset.powerset_insert]
  have hkrange : k ∉ Finset.range k := by simp
  have hdisj : Disjoint ((Finset.range k).powerset)
      ((Finset.range k).powerset.image (insert k)) := by
    rw [Finset.disjoint_left]
    intro T hT hTim
    rw [Finset.mem_image] at hTim
    obtain ⟨S, hS, rfl⟩ := hTim
    exact hkrange (Finset.mem_powerset.mp hT (Finset.mem_insert_self k S))
  have hinj : Set.InjOn (insert k)
      (((Finset.range k).powerset : Finset (Finset ℕ)) : Set (Finset ℕ)) := by
    intro S hS T hT hST
    ext i
    by_cases hi : i = k
    · have hkS : k ∉ S := fun h => hkrange (Finset.mem_powerset.mp hS h)
      have hkT : k ∉ T := fun h => hkrange (Finset.mem_powerset.mp hT h)
      rw [hi]
      simp [hkS, hkT]
    · have h := Finset.ext_iff.mp hST i
      simpa [hi] using h
  rw [Finset.sum_union hdisj, Finset.sum_image hinj, ← Finset.sum_add_distrib]
  trans ∑ S ∈ (Finset.range k).powerset,
      ∑ m ∈ Finset.range (d + 1),
        if (m + d) % 2 = 1 then
          (-1 : ℤ) ^ S.card * ((Nat.choose d m : ℤ) * 2 * (y k) ^ (d - m) *
            ((∑ i ∈ Finset.range k, y i) - 2 * (∑ i ∈ S, y i)) ^ m)
        else 0
  · refine Finset.sum_congr rfl (fun S hS => ?_)
    have hkS : k ∉ S := fun h => hkrange (Finset.mem_powerset.mp hS h)
    have hcard : (insert k S).card = S.card + 1 := Finset.card_insert_of_notMem hkS
    have hsumS : (∑ i ∈ insert k S, y i) = y k + ∑ i ∈ S, y i := Finset.sum_insert hkS
    have hsumK : (∑ i ∈ insert k (Finset.range k), y i) =
        y k + ∑ i ∈ Finset.range k, y i := Finset.sum_insert hkrange
    set A : ℤ := (∑ i ∈ Finset.range k, y i) - 2 * (∑ i ∈ S, y i)
    have hA1 : (0 + (y k + ∑ i ∈ Finset.range k, y i) - 2 * ∑ i ∈ S, y i) = A + y k := by
      simp only [A]; ring
    have hA2 : (0 + (y k + ∑ i ∈ Finset.range k, y i) - 2 * (y k + ∑ i ∈ S, y i)) = A - y k := by
      simp only [A]; ring
    rw [hcard, hsumS, hsumK, hA1, hA2]
    have hfac : (-1 : ℤ) ^ S.card * (A + y k) ^ d + (-1 : ℤ) ^ (S.card + 1) * (A - y k) ^ d
        = (-1 : ℤ) ^ S.card * ((A + y k) ^ d - (A - y k) ^ d) := by
      rw [pow_succ]; ring
    rw [hfac, pow_sub_pow_eq A (y k) d, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun m hm => ?_)
    by_cases h : (m + d) % 2 = 1 <;> simp [h]
  · rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun m hm => ?_)
    by_cases h : (m + d) % 2 = 1
    · simp only [h, if_true]
      have hinner : ∑ S ∈ (Finset.range k).powerset,
          (-1 : ℤ) ^ S.card * ((∑ i ∈ Finset.range k, y i) - 2 * (∑ i ∈ S, y i)) ^ m
          = diffSpinSum k 0 m y := by
        rw [diffSpinSum_eq_sum]
        simp
      have hfac2 : ∀ S : Finset ℕ,
          (-1 : ℤ) ^ S.card * ((Nat.choose d m : ℤ) * 2 * (y k) ^ (d - m) *
            ((∑ i ∈ Finset.range k, y i) - 2 * (∑ i ∈ S, y i)) ^ m)
          = ((Nat.choose d m : ℤ) * 2 * (y k) ^ (d - m)) *
            ((-1 : ℤ) ^ S.card * ((∑ i ∈ Finset.range k, y i) - 2 * (∑ i ∈ S, y i)) ^ m) := by
        intro S; ring
      simp_rw [hfac2]
      rw [← Finset.mul_sum, hinner]
    · simp [h]

private lemma diffSpinSum_zero_and_diag (y : ℕ → ℤ) :
    ∀ k : ℕ, (∀ d, d < k → diffSpinSum k 0 d y = 0) ∧
      diffSpinSum k 0 k y = (2 : ℤ) ^ k * (Nat.factorial k : ℤ) * ∏ i ∈ Finset.range k, y i := by
  intro k
  induction k with
  | zero =>
      constructor
      · intro d hd; omega
      · simp [diffSpinSum, paritySpinSum]
  | succ k ih =>
      rcases ih with ⟨ihzero, ihdiag⟩
      constructor
      · intro d hd
        rw [diffSpinSum_zero_succ]
        refine Finset.sum_eq_zero (fun m hm => ?_)
        by_cases hpar : (m + d) % 2 = 1
        · rw [if_pos hpar]
          have hmlt : m < k := by
            have hmle : m ≤ d := Nat.lt_succ_iff.mp (Finset.mem_range.mp hm)
            have hdle : d ≤ k := Nat.lt_succ_iff.mp hd
            by_contra hge
            have hmk : m = k := by omega
            have hdk : d = k := by omega
            rw [hmk, hdk] at hpar
            omega
          rw [ihzero m hmlt]
          ring
        · rw [if_neg hpar]
      · rw [diffSpinSum_zero_succ]
        rw [Finset.sum_eq_single k]
        · have hpar : (k + (k + 1)) % 2 = 1 := by omega
          rw [if_pos hpar]
          have hchoose : ((k + 1).choose k : ℤ) = (k : ℤ) + 1 := by
            have h := Nat.choose_symm (Nat.le_succ k)
            rw [← h]
            simp [Nat.choose_one_right]
          have hsub : k + 1 - k = 1 := by omega
          rw [hsub, pow_one, hchoose, ihdiag]
          have hfac : (Nat.factorial (k + 1) : ℤ) = ((k : ℤ) + 1) * (Nat.factorial k : ℤ) := by
            rw [Nat.factorial_succ]
            push_cast
            ring
          have hprod : (∏ i ∈ Finset.range (k + 1), y i) = (∏ i ∈ Finset.range k, y i) * y k :=
            Finset.prod_range_succ y k
          rw [hfac, hprod, pow_succ]
          ring
        · intro m hm hmk
          by_cases hpar : (m + (k + 1)) % 2 = 1
          · rw [if_pos hpar]
            have hmlt : m < k := by
              have hmle : m ≤ k + 1 := Nat.lt_succ_iff.mp (Finset.mem_range.mp hm)
              by_contra hge
              have hmk : m = k + 1 := by omega
              rw [hmk] at hpar
              omega
            rw [ihzero m hmlt]
            ring
          · rw [if_neg hpar]
        · intro hknot
          exact absurd (Finset.mem_range.mpr (by omega)) hknot

private lemma diffSpinSum_zero_lt (k d : ℕ) (y : ℕ → ℤ) (h : d < k) :
    diffSpinSum k 0 d y = 0 :=
  (diffSpinSum_zero_and_diag y k).1 d h

private lemma diffSpinSum_diag_8 (y : ℕ → ℤ) :
    diffSpinSum 8 0 8 y = 10321920 * (y 0 * y 1 * y 2 * y 3 * y 4 * y 5 * y 6 * y 7) := by
  rw [(diffSpinSum_zero_and_diag y 8).2]
  have hprod : (∏ i ∈ Finset.range 8, y i) =
      y 0 * y 1 * y 2 * y 3 * y 4 * y 5 * y 6 * y 7 := by
    simp only [Finset.prod_range_succ, Finset.prod_range_zero, one_mul]
  rw [hprod]
  norm_num

private lemma d8_odd_zero (j : ℕ) (y : ℕ → ℤ) :
    d8RootPairSum j 1 y = 0 ∧ d8RootPairSum j 3 y = 0 ∧
    d8RootPairSum j 5 y = 0 ∧ d8RootPairSum j 7 y = 0 := by
  have hRow : ∀ (i : ℕ) (yj : ℤ),
      d8PairRowSum i 1 yj y = 0 ∧ d8PairRowSum i 3 yj y = 0 ∧
      d8PairRowSum i 5 yj y = 0 ∧ d8PairRowSum i 7 yj y = 0 := by
    intro i yj
    induction i with
    | zero => simp [d8PairRowSum]
    | succ i ih =>
        rcases ih with ⟨r1, r3, r5, r7⟩
        refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [d8PairRowSum, r1, r3, r5, r7] <;> ring
  induction j with
  | zero => simp [d8RootPairSum]
  | succ j ih =>
      rcases ih with ⟨s1, s3, s5, s7⟩
      rcases hRow j (y j) with ⟨r1, r3, r5, r7⟩
      refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [d8RootPairSum, s1, s3, s5, s7, r1, r3, r5, r7] <;> ring

private lemma d8_even_closed (j : ℕ) (y : ℕ → ℤ) :
    d8RootPairSum j 0 y = 2 * (j : ℤ) * ((j : ℤ) - 1) ∧
    d8RootPairSum j 2 y = 16 * ((j : ℤ) - 1) * coordPowSum j 2 y ∧
    d8RootPairSum j 4 y =
      192 * (coordPowSum j 2 y) ^ 2 + (64 * (j : ℤ) - 256) * coordPowSum j 4 y ∧
    d8RootPairSum j 6 y =
      3840 * coordPowSum j 2 y * coordPowSum j 4 y +
        (256 * (j : ℤ) - 4096) * coordPowSum j 6 y := by
  have hRow : ∀ (i : ℕ) (yj : ℤ),
      d8PairRowSum i 0 yj y = 4 * (i : ℤ) ∧
      d8PairRowSum i 2 yj y = 16 * (i : ℤ) * yj ^ 2 + 16 * coordPowSum i 2 y ∧
      d8PairRowSum i 4 yj y =
        64 * (i : ℤ) * yj ^ 4 + 384 * yj ^ 2 * coordPowSum i 2 y + 64 * coordPowSum i 4 y ∧
      d8PairRowSum i 6 yj y =
        256 * (i : ℤ) * yj ^ 6 + 3840 * yj ^ 4 * coordPowSum i 2 y +
          3840 * yj ^ 2 * coordPowSum i 4 y + 256 * coordPowSum i 6 y := by
    intro i yj
    induction i with
    | zero => simp [d8PairRowSum, coordPowSum]
    | succ i ih =>
        rcases ih with ⟨r0, r2, r4, r6⟩
        refine ⟨?_, ?_, ?_, ?_⟩
        · simp only [d8PairRowSum, r0, Nat.cast_add, Nat.cast_one]; ring
        · simp only [d8PairRowSum, coordPowSum, r2, Nat.cast_add, Nat.cast_one]; ring
        · simp only [d8PairRowSum, coordPowSum, r4, Nat.cast_add, Nat.cast_one]; ring
        · simp only [d8PairRowSum, coordPowSum, r6, Nat.cast_add, Nat.cast_one]; ring
  induction j with
  | zero => simp [d8RootPairSum, coordPowSum]
  | succ j ih =>
      rcases ih with ⟨s0, s2, s4, s6⟩
      rcases hRow j (y j) with ⟨r0, r2, r4, r6⟩
      refine ⟨?_, ?_, ?_, ?_⟩
      · simp only [d8RootPairSum, s0, r0, Nat.cast_add, Nat.cast_one]; ring
      · simp only [d8RootPairSum, coordPowSum, s2, r2, Nat.cast_add, Nat.cast_one]; ring
      · simp only [d8RootPairSum, coordPowSum, s4, r4, Nat.cast_add, Nat.cast_one]; ring
      · simp only [d8RootPairSum, coordPowSum, s6, r6, Nat.cast_add, Nat.cast_one]; ring

private lemma paritySpin_agree_prefix (k : ℕ) (p : Bool) (acc : ℤ) (d : ℕ)
    (y1 y2 : ℕ → ℤ) (hEq : ∀ i : ℕ, i < k → y1 i = y2 i) :
    paritySpinSum k p acc d y1 = paritySpinSum k p acc d y2 := by
  induction k generalizing p acc with
  | zero => cases p <;> rfl
  | succ k ih =>
      have hk : y1 k = y2 k := hEq k (Nat.lt_succ_self k)
      have hSub : ∀ i : ℕ, i < k → y1 i = y2 i :=
        fun i hi => hEq i (Nat.lt_trans hi (Nat.lt_succ_self k))
      simp only [paritySpinSum, hk, ih p (acc + y2 k) hSub, ih (!p) (acc - y2 k) hSub]

private lemma d8Row_neg_symm (i : ℕ) (yj : ℤ) (y1 y2 : ℕ → ℤ)
    (hEq : ∀ r : ℕ, r < i → y1 r = y2 r) :
    d8PairRowSum i 8 (-yj) y2 = d8PairRowSum i 8 yj y1 := by
  induction i with
  | zero => rfl
  | succ i ih =>
      have hi : y2 i = y1 i := (hEq i (Nat.lt_succ_self i)).symm
      have hSub : ∀ r : ℕ, r < i → y1 r = y2 r :=
        fun r hr => hEq r (Nat.lt_trans hr (Nat.lt_succ_self i))
      simp only [d8PairRowSum, hi, ih hSub]
      ring

private lemma d8Root_agree_prefix (j : ℕ) (d : ℕ) (y1 y2 : ℕ → ℤ)
    (hEq : ∀ i : ℕ, i < j → y1 i = y2 i) :
    d8RootPairSum j d y1 = d8RootPairSum j d y2 := by
  have hRow : ∀ (i : ℕ) (yj : ℤ), (∀ r : ℕ, r < i → y1 r = y2 r) →
      d8PairRowSum i d yj y1 = d8PairRowSum i d yj y2 := by
    intro i yj hR
    induction i with
    | zero => rfl
    | succ i ih =>
        have hi : y1 i = y2 i := hR i (Nat.lt_succ_self i)
        have hSub : ∀ r : ℕ, r < i → y1 r = y2 r :=
          fun r hr => hR r (Nat.lt_trans hr (Nat.lt_succ_self i))
        simp only [d8PairRowSum, hi, ih hSub]
  induction j with
  | zero => rfl
  | succ j ih =>
      have hj : y1 j = y2 j := hEq j (Nat.lt_succ_self j)
      have hSub : ∀ i : ℕ, i < j → y1 i = y2 i :=
        fun i hi => hEq i (Nat.lt_trans hi (Nat.lt_succ_self j))
      simp only [d8RootPairSum, hj, ih hSub, hRow j (y2 j) hSub]

/-!
## Internal Supporting Lemmas for Challenges 2, 3 & 5
-/

private lemma nat_xor_mod_two (a b : ℕ) : (a ^^^ b) % 2 = (a + b) % 2 := by
  have h1 : (a ^^^ b).testBit 0 = ((a.testBit 0) != (b.testBit 0)) := Nat.testBit_xor a b 0
  have hMod : ∀ k : ℕ, k % 2 = if k.testBit 0 then 1 else 0 := by
    intro k
    rw [Nat.testBit_zero]
    rcases Nat.mod_two_eq_zero_or_one k with hk | hk <;> simp [hk]
  rw [hMod (a ^^^ b), h1]
  have ha := hMod a
  have hb := hMod b
  cases hta : a.testBit 0 <;> cases htb : b.testBit 0 <;> simp [hta, htb] at ha hb ⊢ <;> omega

private lemma f2Inner_agree (k : ℕ) (row x1 x2 : ℕ → Bool)
    (hEq : ∀ j : ℕ, j < k → x1 j = x2 j) :
    f2Inner k row x1 = f2Inner k row x2 := by
  induction k with
  | zero => rfl
  | succ k ih =>
      have hk : x1 k = x2 k := hEq k (Nat.lt_succ_self k)
      have hSub : ∀ j : ℕ, j < k → x1 j = x2 j :=
        fun j hj => hEq j (Nat.lt_trans hj (Nat.lt_succ_self k))
      simp only [f2Inner, hk, ih hSub]

private lemma posPart_convex (u v lam : ℝ) (h0 : 0 ≤ lam) (h1 : lam ≤ 1) :
    posPart (lam * u + (1 - lam) * v) ≤ lam * posPart u + (1 - lam) * posPart v := by
  unfold posPart
  have h1m : 0 ≤ 1 - lam := by linarith
  have hu : lam * u ≤ lam * max u 0 := mul_le_mul_of_nonneg_left (le_max_left u 0) h0
  have hv : (1 - lam) * v ≤ (1 - lam) * max v 0 := mul_le_mul_of_nonneg_left (le_max_left v 0) h1m
  have h0u : 0 ≤ lam * max u 0 := mul_nonneg h0 (le_max_right u 0)
  have h0v : 0 ≤ (1 - lam) * max v 0 := mul_nonneg h1m (le_max_right v 0)
  exact max_le (by linarith) (by linarith)

private lemma ru_expectation_floor {ι : Type*} [Fintype ι] (w z : ι → ℝ) (α τ : ℝ)
    (hwNonneg : ∀ i : ι, 0 ≤ w i) (hwSum : ∑ i : ι, w i = 1)
    (hα0 : 0 < α) (hα1 : α < 1) :
    (∑ i : ι, w i * z i) ≤ ruSurrogate w z α τ := by
  have h1mPos : 0 < 1 - α := by linarith
  have h1mNe : 1 - α ≠ 0 := ne_of_gt h1mPos
  have hInvGe1 : 1 ≤ (1 - α)⁻¹ := by
    have hmul : (1 - α) * 1 ≤ (1 - α) * (1 - α)⁻¹ := by rw [mul_inv_cancel₀ h1mNe]; linarith
    exact le_of_mul_le_mul_left (by simpa using hmul) h1mPos
  unfold ruSurrogate
  have hSumTau : (∑ i : ι, w i * τ) = τ := by rw [← Finset.sum_mul, hwSum, one_mul]
  have hExNonneg : 0 ≤ ∑ i : ι, w i * posPart (z i - τ) :=
    Finset.sum_nonneg (fun i _ => mul_nonneg (hwNonneg i) (le_max_right (z i - τ) 0))
  have hStep1 : (∑ i : ι, w i * z i) ≤ τ + ∑ i : ι, w i * posPart (z i - τ) := by
    have hSumLe : (∑ i : ι, w i * z i) ≤ ∑ i : ι, w i * (τ + posPart (z i - τ)) :=
      Finset.sum_le_sum (fun i _ =>
        mul_le_mul_of_nonneg_left
          (by unfold posPart; linarith [le_max_left (z i - τ) 0]) (hwNonneg i))
    calc
      ∑ i : ι, w i * z i ≤ ∑ i : ι, w i * (τ + posPart (z i - τ)) := hSumLe
      _ = ∑ i : ι, (w i * τ + w i * posPart (z i - τ)) := by
            refine Finset.sum_congr rfl (fun i _ => ?_); ring
      _ = (∑ i : ι, w i * τ) + ∑ i : ι, w i * posPart (z i - τ) := Finset.sum_add_distrib
      _ = τ + ∑ i : ι, w i * posPart (z i - τ) := by rw [hSumTau]
  have hStep2 : ∑ i : ι, w i * posPart (z i - τ) ≤
      (1 - α)⁻¹ * ∑ i : ι, w i * posPart (z i - τ) := by
    simpa using mul_le_mul_of_nonneg_right hInvGe1 hExNonneg
  linarith

private lemma pow_lt_pow_pos : ∀ (m : ℕ) (a b : ℝ), 0 ≤ a → a < b → a ^ (m + 1) < b ^ (m + 1)
  | 0, a, b, _, hab => by simpa using hab
  | m + 1, a, b, ha, hab => by
      have ih := pow_lt_pow_pos m a b ha hab
      have hb : 0 < b := by linarith
      have haPow : 0 ≤ a ^ (m + 1) := pow_nonneg ha (m + 1)
      have h1 : a ^ (m + 1) * a ≤ a ^ (m + 1) * b :=
        mul_le_mul_of_nonneg_left (le_of_lt hab) haPow
      have h2 : a ^ (m + 1) * b < b ^ (m + 1) * b :=
        mul_lt_mul_of_pos_right ih hb
      simpa [pow_succ] using lt_of_le_of_lt h1 h2

private lemma e8_deg8_anisotropy_witness :
    ∃ yPlus yMinus : ℕ → ℤ,
      coordPowSum 8 2 yPlus = coordPowSum 8 2 yMinus ∧
      e8Shell240Sum 8 yPlus - e8Shell240Sum 8 yMinus = 10321920 := by
  let yP : ℕ → ℤ := fun _ => 1
  let yM : ℕ → ℤ := fun i => if i = 7 then -1 else 1
  have hPre : ∀ i : ℕ, i < 7 → yP i = yM i := by
    intro i hi; have hne : i ≠ 7 := by omega
    simp [yP, yM, hne]
  have hNormEq : coordPowSum 8 2 yP = coordPowSum 8 2 yM := by simp [yP, yM, coordPowSum]
  have hD8Eq : d8RootPairSum 8 8 yP = d8RootPairSum 8 8 yM := by
    have h7 : d8RootPairSum 7 8 yP = d8RootPairSum 7 8 yM :=
      d8Root_agree_prefix 7 8 yP yM hPre
    have hy7 : yM 7 = -1 := by simp [yM]
    change d8RootPairSum 7 8 yP + d8PairRowSum 7 8 (yP 7) yP =
      d8RootPairSum 7 8 yM + d8PairRowSum 7 8 (yM 7) yM
    rw [h7, hy7, show yP 7 = 1 from rfl]
    rw [(d8Row_neg_symm 7 1 yP yM hPre).symm]
  have hFullEq : fullSpinSum 8 0 8 yP = fullSpinSum 8 0 8 yM := by
    rw [fullSpin_succ 7 0 8 yP, fullSpin_succ 7 0 8 yM, show yM 7 = -1 by simp [yM], show yP 7 = 1 from rfl]
    simp only [fullSpinSum, paritySpin_agree_prefix 7 false _ 8 yP yM hPre,
      paritySpin_agree_prefix 7 true _ 8 yP yM hPre]
    ring
  have hDiffP : diffSpinSum 8 0 8 yP = 10321920 := by
    rw [diffSpinSum_diag_8 yP]
    simp only [yP, Finset.prod_range_succ, Finset.prod_range_zero, one_mul]
    norm_num
  have hDiffM : diffSpinSum 8 0 8 yM = -10321920 := by
    rw [diffSpinSum_diag_8 yM]
    simp only [yM, Finset.prod_range_succ, Finset.prod_range_zero, one_mul]
    norm_num
  have hp8P := parity_two_eq_full_add_diff 8 0 8 yP
  have hp8M := parity_two_eq_full_add_diff 8 0 8 yM
  exact ⟨yP, yM, hNormEq, by unfold e8Shell240Sum; linarith⟩

/-!
## Proofs of Certified Phase H-NX (`CA-20`) Challenge Theorems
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
  rcases d8_odd_zero 8 y with ⟨hd1, hd3, hd5, hd7⟩
  rcases d8_even_closed 8 y with ⟨hd0, hd2, hd4, hd6⟩
  have dz7 : diffSpinSum 8 0 7 y = 0 := diffSpinSum_zero_lt 8 7 y (by omega)
  have dz0 : diffSpinSum 8 0 0 y = 0 := diffSpinSum_zero_lt 8 0 y (by omega)
  have dz1 : diffSpinSum 8 0 1 y = 0 := diffSpinSum_zero_lt 8 1 y (by omega)
  have dz2 : diffSpinSum 8 0 2 y = 0 := diffSpinSum_zero_lt 8 2 y (by omega)
  have dz3 : diffSpinSum 8 0 3 y = 0 := diffSpinSum_zero_lt 8 3 y (by omega)
  have dz4 : diffSpinSum 8 0 4 y = 0 := diffSpinSum_zero_lt 8 4 y (by omega)
  have dz5 : diffSpinSum 8 0 5 y = 0 := diffSpinSum_zero_lt 8 5 y (by omega)
  have dz6 : diffSpinSum 8 0 6 y = 0 := diffSpinSum_zero_lt 8 6 y (by omega)
  have hp0 := parity_two_eq_full_add_diff 8 0 0 y
  have hp1 := parity_two_eq_full_add_diff 8 0 1 y
  have hp2 := parity_two_eq_full_add_diff 8 0 2 y
  have hp3 := parity_two_eq_full_add_diff 8 0 3 y
  have hp4 := parity_two_eq_full_add_diff 8 0 4 y
  have hp5 := parity_two_eq_full_add_diff 8 0 5 y
  have hp6 := parity_two_eq_full_add_diff 8 0 6 y
  have hp7 := parity_two_eq_full_add_diff 8 0 7 y
  rw [fullSpin_d0, dz0] at hp0
  rw [fullSpin_d1, dz1] at hp1
  rw [fullSpin_d2, dz2] at hp2
  rw [fullSpin_d3, dz3] at hp3
  rw [fullSpin_d4, dz4] at hp4
  rw [fullSpin_d5, dz5] at hp5
  rw [fullSpin_d6, dz6] at hp6
  rw [fullSpin_d7, dz7] at hp7
  have e0 : e8Shell240Sum 0 y = 240 := by unfold e8Shell240Sum; norm_num at hd0 hp0; omega
  have e1 : e8Shell240Sum 1 y = 0 := by unfold e8Shell240Sum; norm_num at hd1 hp1; omega
  have e2 : e8Shell240Sum 2 y = 240 * coordPowSum 8 2 y := by
    unfold e8Shell240Sum; norm_num at hd2 hp2; linarith
  have e3 : e8Shell240Sum 3 y = 0 := by unfold e8Shell240Sum; norm_num at hd3 hp3; omega
  have e4 : e8Shell240Sum 4 y = 576 * (coordPowSum 8 2 y) ^ 2 := by
    unfold e8Shell240Sum; norm_num at hd4 hp4; linarith
  have e5 : e8Shell240Sum 5 y = 0 := by unfold e8Shell240Sum; norm_num at hd5 hp5; omega
  have e6 : e8Shell240Sum 6 y = 1920 * (coordPowSum 8 2 y) ^ 3 := by
    unfold e8Shell240Sum; norm_num at hd6 hp6; linarith
  have e7 : e8Shell240Sum 7 y = 0 := by unfold e8Shell240Sum; norm_num at hd7 hp7; omega
  have hCross : ∃ y1 y2 : ℕ → ℤ,
      coordPowSum 8 2 y1 = coordPowSum 8 2 y2 ∧
      crossPolytopeSum 8 4 y1 ≠ crossPolytopeSum 8 4 y2 := by
    refine ⟨(fun i => if i = 0 then 2 else 0), (fun i => if i < 4 then 1 else 0), ?_, ?_⟩
    · simp [coordPowSum]
    · simp [crossPolytopeSum]
  exact ⟨e0, e1, e2, e3, e4, e5, e6, e7, hCross, e8_deg8_anisotropy_witness⟩

theorem challenge2_niederreiter_xing_gray_xor_and_dyadic_net_balance
    (m b : ℕ) (hb : b < m) (row x x' : ℕ → Bool)
    (hFlip : ∀ j : ℕ, j < m → x' j = if j = b then !(x j) else x j)
    (q B K : ℕ) (hB : 0 < B) (hK : 0 < K) (target : Fin B) :
    f2Inner m row x' = ((f2Inner m row x) != (row b)) ∧
    ((grayCode (2 * q)) ^^^ (grayCode (2 * q + 1))) % 2 = 1 ∧
    (((B * K : ℕ) : ℝ)⁻¹ * ∑ bIdx : Fin B, ∑ _kIdx : Fin K,
      if bIdx = target then (1 : ℝ) else 0) = ((B : ℝ))⁻¹ := by
  have hXorStep : ∀ k : ℕ, k ≤ m →
      f2Inner k row x' =
        if b < k then ((f2Inner k row x) != (row b)) else f2Inner k row x := by
    intro k hk
    induction k with
    | zero => simp [f2Inner]
    | succ k ih =>
        have hkLt : k < m := Nat.lt_of_succ_le hk
        have ihk := ih (Nat.le_of_lt hkLt)
        have hxk : x' k = if k = b then !(x k) else x k := hFlip k hkLt
        simp only [f2Inner, hxk, ihk]
        by_cases hbk : b < k
        · have hne : k ≠ b := by omega
          have hbk1 : b < k + 1 := by omega
          simp only [hbk, hbk1, hne, ite_true, ite_false]
          cases f2Inner k row x <;> cases row b <;> cases row k <;> cases x k <;> rfl
        · by_cases heq : k = b
          · subst heq
            have hlt : k < k + 1 := Nat.lt_succ_self k
            simp only [hbk, hlt, ite_true, ite_false]
            cases f2Inner k row x <;> cases row k <;> cases x k <;> rfl
          · have hnot1 : ¬ (b < k + 1) := by omega
            simp only [hbk, heq, hnot1, ite_false]
  have hPart1 : f2Inner m row x' = ((f2Inner m row x) != (row b)) := by
    simpa [hb] using hXorStep m (Nat.le_refl m)
  have hGray : ((grayCode (2 * q)) ^^^ (grayCode (2 * q + 1))) % 2 = 1 := by
    unfold grayCode
    rw [nat_xor_mod_two, Nat.add_mod, nat_xor_mod_two,
      Nat.add_mod ((2 * q + 2 * q / 2) % 2), nat_xor_mod_two, ← Nat.add_mod]
    omega
  have hBox : (((B * K : ℕ) : ℝ)⁻¹ * ∑ bIdx : Fin B, ∑ _kIdx : Fin K,
      if bIdx = target then (1 : ℝ) else 0) = ((B : ℝ))⁻¹ := by
    have hInner : (∑ bIdx : Fin B, ∑ _kIdx : Fin K, if bIdx = target then (1 : ℝ) else 0) =
        (K : ℝ) := by
      have h1 : (∑ bIdx : Fin B, ∑ _kIdx : Fin K, if bIdx = target then (1 : ℝ) else 0) =
          ∑ bIdx : Fin B, if bIdx = target then (K : ℝ) else 0 := by
        refine Finset.sum_congr rfl (fun bIdx _ => ?_)
        by_cases hbt : bIdx = target <;> simp [hbt]
      rw [h1]
      simp
    rw [hInner, Nat.cast_mul]
    have hBR : (B : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
    have hKR : (K : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
    field_simp [hBR, hKR]
  exact ⟨hPart1, hGray, hBox⟩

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
  have h1mPos : 0 < 1 - α := by linarith
  have h1mNe : 1 - α ≠ 0 := ne_of_gt h1mPos
  have hFloor : (∑ i : ι, w i * z i) ≤ ruSurrogate w z α τ :=
    ru_expectation_floor w z α τ hwNonneg hwSum hα0 hα1
  have hConv : ruSurrogate w z α (lam * τ1 + (1 - lam) * τ2) ≤
      lam * ruSurrogate w z α τ1 + (1 - lam) * ruSurrogate w z α τ2 := by
    unfold ruSurrogate
    have hSumLe :
        (∑ i : ι, w i * posPart (z i - (lam * τ1 + (1 - lam) * τ2))) ≤
          lam * (∑ i : ι, w i * posPart (z i - τ1)) +
          (1 - lam) * (∑ i : ι, w i * posPart (z i - τ2)) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum (fun i _ => ?_)
      have hSplit : z i - (lam * τ1 + (1 - lam) * τ2) =
          lam * (z i - τ1) + (1 - lam) * (z i - τ2) := by ring
      rw [hSplit]
      have hpc := posPart_convex (z i - τ1) (z i - τ2) lam hLam0 hLam1
      calc
        w i * posPart (lam * (z i - τ1) + (1 - lam) * (z i - τ2))
            ≤ w i * (lam * posPart (z i - τ1) + (1 - lam) * posPart (z i - τ2)) :=
              mul_le_mul_of_nonneg_left hpc (hwNonneg i)
        _ = lam * (w i * posPart (z i - τ1)) + (1 - lam) * (w i * posPart (z i - τ2)) := by ring
    have hInvNonneg : 0 ≤ (1 - α)⁻¹ := inv_nonneg.mpr (le_of_lt h1mPos)
    have hScaled := mul_le_mul_of_nonneg_left hSumLe hInvNonneg
    linarith
  have hExact : (1 - α) * ruSurrogate w z α τ =
      (∑ i : ι, w i * (if τ ≤ z i then z i else 0)) := by
    unfold ruSurrogate
    have hMul : (1 - α) * (τ + (1 - α)⁻¹ * ∑ i : ι, w i * posPart (z i - τ)) =
        (1 - α) * τ + ∑ i : ι, w i * posPart (z i - τ) := by
      rw [mul_add, ← mul_assoc, mul_inv_cancel₀ h1mNe, one_mul]
    rw [hMul, ← hQuant, Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    unfold posPart
    by_cases hti : τ ≤ z i
    · have hsub : 0 ≤ z i - τ := by linarith
      simp [hti, max_eq_left hsub]
      ring
    · have hsub : z i - τ ≤ 0 := by linarith
      simp [hti, max_eq_right hsub]
  have hTail : |ruSurrogate wHat z α τ - ruSurrogate w z α τ| ≤ (1 - α)⁻¹ * ∑ i : ι, δ i := by
    have hDiff : ruSurrogate wHat z α τ - ruSurrogate w z α τ =
        (1 - α)⁻¹ * ∑ i : ι, ((wHat i - w i) * posPart (z i - τ)) := by
      unfold ruSurrogate
      have hSubSum : (∑ i : ι, wHat i * posPart (z i - τ)) - (∑ i : ι, w i * posPart (z i - τ)) =
          ∑ i : ι, ((wHat i - w i) * posPart (z i - τ)) := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        ring
      linarith [congrArg ((1 - α)⁻¹ * ·) hSubSum]
    rw [hDiff]
    have hUp : (∑ i : ι, ((wHat i - w i) * posPart (z i - τ))) ≤ ∑ i : ι, δ i :=
      Finset.sum_le_sum (fun i _ => (abs_le.mp (hPert i)).2)
    have hLo : -(∑ i : ι, δ i) ≤ ∑ i : ι, ((wHat i - w i) * posPart (z i - τ)) := by
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_le_sum (fun i _ => (abs_le.mp (hPert i)).1)
    have hInvNonneg : 0 ≤ (1 - α)⁻¹ := inv_nonneg.mpr (le_of_lt h1mPos)
    refine abs_le.mpr ⟨?_, ?_⟩
    · have hm := mul_le_mul_of_nonneg_left hLo hInvNonneg
      linarith
    · exact mul_le_mul_of_nonneg_left hUp hInvNonneg
  exact ⟨hFloor, hConv, hExact, hTail⟩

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
  have hInt : epsRankClosed2 σ1 σ2 tol = alg56RangDvs2 σ1 σ2 tol := by
    unfold epsRankClosed2 alg56RangDvs2
    have h1 : (tol < σ1 ↔ tol ≤ σ1) :=
      ⟨le_of_lt, fun hle => lt_of_le_of_ne hle hInterior1.symm⟩
    have h2 : (tol < σ2 ↔ tol ≤ σ2) :=
      ⟨le_of_lt, fun hle => lt_of_le_of_ne hle hInterior2.symm⟩
    simp [h1, h2]
  have hClosedTie : epsRankClosed2 σ1 tol tol = 1 := by
    unfold epsRankClosed2
    simp [hAbove]
  have hOpenTie : alg56RangDvs2 σ1 tol tol = 2 := by
    unfold alg56RangDvs2
    simp [le_of_lt hAbove]
  have hKPos : 0 < κ := by linarith
  have hKEpsPos : 0 < κ * epsMach := mul_pos hKPos hEps
  have hSqLt : κ * epsMach < κ ^ 2 * epsMach := by
    have hm := mul_lt_mul_of_pos_right hKappa hKEpsPos
    linarith [show κ * (κ * epsMach) = κ ^ 2 * epsMach by ring]
  have hSqGe : κ ≤ κ ^ 2 * epsMach := by
    have hm := mul_le_mul_of_nonneg_left hCrit (le_of_lt hKPos)
    linarith [show κ * (κ * epsMach) = κ ^ 2 * epsMach by ring]
  have hToeplitz : ((!![(1 : ℝ), -1; 0, 1] : Matrix (Fin 2) (Fin 2) ℝ) *
      (!![(1 : ℝ), 1; 0, 1] : Matrix (Fin 2) (Fin 2) ℝ)) = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
  exact ⟨hInt, hClosedTie, hOpenTie, hSqLt, hSqGe, hToeplitz⟩

theorem challenge5_kolmogorov_clopper_pearson_blind_referee_soundness
    (N k : ℕ) (hN : 0 < N) (hk : 0 < k)
    (p pLcb αErr : ℝ) (hp0 : 0 ≤ p) (hpLt : p < pLcb)
    (hLcb0 : 0 < pLcb) (hLcb1 : pLcb < 1) (hCalib : pLcb ^ N = αErr)
    (verdict : Bool) :
    p ^ N < αErr ∧
    pLcb ^ (N + k) < pLcb ^ N ∧
    (verdict = true ∨ verdict = false) ∧
    (2 : ℕ) ^ 1 < (2 : ℕ) ^ 64 := by
  have hSurv : p ^ N < αErr := by
    rcases Nat.exists_eq_succ_of_ne_zero (by omega : N ≠ 0) with ⟨m, rfl⟩
    rw [← hCalib]
    exact pow_lt_pow_pos m p pLcb hp0 hpLt
  have hTight : pLcb ^ (N + k) < pLcb ^ N := by
    rcases Nat.exists_eq_succ_of_ne_zero (by omega : k ≠ 0) with ⟨r, rfl⟩
    have hPowLt1 : pLcb ^ (r + 1) < 1 := by
      simpa using pow_lt_pow_pos r pLcb 1 (le_of_lt hLcb0) hLcb1
    have hBasePos : 0 < pLcb ^ N := pow_pos hLcb0 N
    calc
      pLcb ^ (N + (r + 1)) = pLcb ^ N * pLcb ^ (r + 1) := pow_add pLcb N (r + 1)
      _ < pLcb ^ N * 1 := mul_lt_mul_of_pos_left hPowLt1 hBasePos
      _ = pLcb ^ N := mul_one _
  have hBool : verdict = true ∨ verdict = false := by
    cases verdict <;> simp
  have hBits : (2 : ℕ) ^ 1 < (2 : ℕ) ^ 64 := by norm_num
  exact ⟨hSurv, hTight, hBool, hBits⟩

end BespokeOntology.StageHNX
