/-
SPDX-License-Identifier: Apache-2.0
bespokeontology — Stage F Machine-Checked Solution (`Solution.lean`)

Complete proofs of all four theorems declared in `Challenge.lean` using only
standard Lean 4 foundational rules (`propext`, `Quot.sound`, `Classical.choice`).
Verified via `lake comparator --config comparator.json` (`"enable_nanoda": true`).
-/

import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Set

open scoped BigOperators Matrix
open MeasureTheory

namespace BespokeOntology.StageF

abbrev BM (m : ℕ) := Fin m → Bool

def walshEntry (m : ℕ) (x y : BM m) : ℝ :=
  ∏ k : Fin m, if (x k && y k) then (-1 : ℝ) else (1 : ℝ)

def hadamardMat (m : ℕ) : Matrix (BM m) (BM m) ℝ :=
  Matrix.of (walshEntry m)

noncomputable def whtOrthogonal (m : ℕ) : Matrix (BM m) (BM m) ℝ :=
  ((Real.sqrt ((2 : ℝ) ^ m))⁻¹) • hadamardMat m

def l2EnergySq {ι : Type*} [Fintype ι] (x : ι → ℝ) : ℝ :=
  ∑ i : ι, (x i) ^ 2

def IsOrthProjector {ι : Type*} [Fintype ι] [DecidableEq ι] (P : Matrix ι ι ℝ) : Prop :=
  Pᵀ = P ∧ P * P = P

def IsOrthDressing {ι : Type*} [Fintype ι] [DecidableEq ι] (U : Matrix ι ι ℝ) : Prop :=
  Uᵀ * U = (1 : Matrix ι ι ℝ) ∧ U * Uᵀ = (1 : Matrix ι ι ℝ)

def HasSubspaceSpectralGap {ι : Type*} [Fintype ι] [DecidableEq ι]
    (H P : Matrix ι ι ℝ) (E0 γ : ℝ) : Prop :=
  Hᵀ = H ∧
  IsOrthProjector P ∧
  H * P = E0 • P ∧
  ∀ v : ι → ℝ, P.mulVec v = 0 →
    (∑ i : ι, v i * (H.mulVec v) i) ≥ (E0 + γ) * l2EnergySq v

def rank1Abliteration {ι : Type*} [Fintype ι] [DecidableEq ι] (u : ι → ℝ) : Matrix ι ι ℝ :=
  (1 : Matrix ι ι ℝ) - Matrix.of (fun i j => u i * u j)

def dagPsi {X Q Z : Type*} [AddCommGroup X] [AddCommGroup Q] [AddCommGroup Z]
    (psiXQ : X →+ Q) (psiQZ : Q →+ Z) : (X × Q × Z) →+ (X × Q × Z) where
  toFun v := (0, psiXQ v.1, psiQZ v.2.1)
  map_zero' := by simp
  map_add' a b := by simp [map_add]

def dagHomotopy {X Q Z : Type*} [AddCommGroup X] [AddCommGroup Q] [AddCommGroup Z]
    (hX : X →+ X) (hQ : Q →+ Q) : (X × Q × Z) →+ (X × Q × Z) where
  toFun v := (hX v.1, hQ v.2.1, 0)
  map_zero' := by simp
  map_add' a b := by simp [map_add]

def wt3 (c : Fin 3 → Bool) : ℕ :=
  (if c 0 then 1 else 0) + (if c 1 then 1 else 0) + (if c 2 then 1 else 0)

def comp3 (c : Fin 3 → Bool) : Fin 3 → Bool :=
  fun b => !(c b)

/-!
## Internal Supporting Lemmas
-/

private lemma walsh_bit_inner (a c : Bool) :
    (∑ b : Bool,
      (if (b && a) then (-1 : ℝ) else 1) * (if (b && c) then (-1 : ℝ) else 1)) =
    if a = c then (2 : ℝ) else 0 := by
  cases a <;> cases c <;> simp
  all_goals norm_num

private lemma hadamard_symm (m : ℕ) : (hadamardMat m)ᵀ = hadamardMat m := by
  ext x y
  simp only [Matrix.transpose_apply, hadamardMat, Matrix.of_apply, walshEntry]
  refine Finset.prod_congr rfl (fun k _ => ?_)
  rw [Bool.and_comm]

private lemma hadamard_transpose_mul_self (m : ℕ) :
    (hadamardMat m)ᵀ * (hadamardMat m) = ((2 : ℝ) ^ m) • (1 : Matrix (BM m) (BM m) ℝ) := by
  ext x z
  simp only [Matrix.mul_apply, Matrix.transpose_apply, hadamardMat, Matrix.of_apply, walshEntry]
  have hFactor :
      (∑ y : BM m,
        (∏ k : Fin m, if (y k && x k) then (-1 : ℝ) else 1) *
        (∏ k : Fin m, if (y k && z k) then (-1 : ℝ) else 1)) =
      ∏ k : Fin m, ∑ b : Bool,
        (if (b && x k) then (-1 : ℝ) else 1) * (if (b && z k) then (-1 : ℝ) else 1) := by
    calc
      (∑ y : BM m,
          (∏ k : Fin m, if (y k && x k) then (-1 : ℝ) else 1) *
          (∏ k : Fin m, if (y k && z k) then (-1 : ℝ) else 1))
          = ∑ y : BM m, ∏ k : Fin m,
              ((if (y k && x k) then (-1 : ℝ) else 1) *
               (if (y k && z k) then (-1 : ℝ) else 1)) := by
            refine Finset.sum_congr rfl (fun y _ => ?_)
            rw [← Finset.prod_mul_distrib]
      _ = ∏ k : Fin m, ∑ b : Bool,
            ((if (b && x k) then (-1 : ℝ) else 1) *
             (if (b && z k) then (-1 : ℝ) else 1)) := by
            symm
            exact Fintype.prod_sum (fun k b =>
              (if (b && x k) then (-1 : ℝ) else 1) * (if (b && z k) then (-1 : ℝ) else 1))
  rw [hFactor]
  by_cases hxz : x = z
  · subst hxz
    have hProd :
        (∏ k : Fin m, ∑ b : Bool,
          (if (b && x k) then (-1 : ℝ) else 1) * (if (b && x k) then (-1 : ℝ) else 1)) =
        ∏ _k : Fin m, (2 : ℝ) := by
      refine Finset.prod_congr rfl (fun k _ => ?_)
      rw [walsh_bit_inner]
      simp
    rw [hProd]
    simp
  · have hEx : ∃ k : Fin m, x k ≠ z k := by
      by_contra hAll
      push Not at hAll
      exact hxz (funext hAll)
    rcases hEx with ⟨k0, hk0⟩
    have hZero :
        (∏ k : Fin m, ∑ b : Bool,
          (if (b && x k) then (-1 : ℝ) else 1) * (if (b && z k) then (-1 : ℝ) else 1)) = 0 := by
      refine Finset.prod_eq_zero (Finset.mem_univ k0) ?_
      rw [walsh_bit_inner, ite_eq_right_iff]
      intro hEq
      exact False.elim (hk0 hEq)
    rw [hZero]
    simp [hxz]

private lemma l2EnergySq_eq_dotProduct {ι : Type*} [Fintype ι] (x : ι → ℝ) :
    l2EnergySq x = dotProduct x x := by
  simp [l2EnergySq, dotProduct, sq]

private lemma orth_preserves_l2EnergySq {ι : Type*} [Fintype ι] [DecidableEq ι]
    (U : Matrix ι ι ℝ) (hU : Uᵀ * U = 1) (x : ι → ℝ) :
    l2EnergySq (U.mulVec x) = l2EnergySq x := by
  rw [l2EnergySq_eq_dotProduct, l2EnergySq_eq_dotProduct]
  calc
    dotProduct (U.mulVec x) (U.mulVec x)
        = dotProduct x (Uᵀ.mulVec (U.mulVec x)) := by
            rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, dotProduct_comm]
    _ = dotProduct x ((Uᵀ * U).mulVec x) := by
            rw [Matrix.mulVec_mulVec]
    _ = dotProduct x x := by
            rw [hU, Matrix.one_mulVec]

/-!
## Proofs of Certified Stage F Challenge Theorems
-/

theorem challenge1_wht_orthogonality_and_energy_invariance
    (m : ℕ) (x : BM m → ℝ) :
    (hadamardMat m)ᵀ * (hadamardMat m) = ((2 : ℝ) ^ m) • (1 : Matrix (BM m) (BM m) ℝ) ∧
    IsOrthDressing (whtOrthogonal m) ∧
    l2EnergySq ((whtOrthogonal m).mulVec x) = l2EnergySq x := by
  have hHTH := hadamard_transpose_mul_self m
  have hPos : (0 : ℝ) < (2 : ℝ) ^ m := pow_pos (by norm_num) m
  have hNe : ((2 : ℝ) ^ m) ≠ 0 := ne_of_gt hPos
  have hSqrtSq : (Real.sqrt ((2 : ℝ) ^ m))⁻¹ * (Real.sqrt ((2 : ℝ) ^ m))⁻¹ * ((2 : ℝ) ^ m) = 1 := by
    have hSq : Real.sqrt ((2 : ℝ) ^ m) * Real.sqrt ((2 : ℝ) ^ m) = (2 : ℝ) ^ m :=
      Real.mul_self_sqrt (le_of_lt hPos)
    have hSNe : Real.sqrt ((2 : ℝ) ^ m) ≠ 0 := Real.sqrt_ne_zero'.mpr hPos
    field_simp [hSNe, hNe]
    linarith [hSq]
  have hWSym : (whtOrthogonal m)ᵀ = whtOrthogonal m := by
    simp [whtOrthogonal, Matrix.transpose_smul, hadamard_symm]
  have hWTW : (whtOrthogonal m)ᵀ * (whtOrthogonal m) = 1 := by
    simp only [whtOrthogonal, Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, hHTH,
      smul_smul]
    rw [← mul_assoc, hSqrtSq, one_smul]
  have hWWT : (whtOrthogonal m) * (whtOrthogonal m)ᵀ = 1 := by
    rw [hWSym] at hWTW ⊢
    exact hWTW
  refine ⟨hHTH, ⟨hWTW, hWWT⟩, ?_⟩
  exact orth_preserves_l2EnergySq (whtOrthogonal m) hWTW x

theorem challenge2_dumitrescu_gap_vs_rank1_abliteration
    {n : ℕ} (H P U : Matrix (Fin n) (Fin n) ℝ) (E0 γ : ℝ)
    (hGap : HasSubspaceSpectralGap H P E0 γ)
    (hOrth : IsOrthDressing U)
    (u v : Fin n → ℝ)
    (hu : l2EnergySq u = 1)
    (_hvP : P.mulVec v = v)
    (hOverlap : (∑ i : Fin n, u i * v i) ≠ 0) :
    Matrix.trace (U * P * Uᵀ) = Matrix.trace P ∧
    HasSubspaceSpectralGap (U * H * Uᵀ) (U * P * Uᵀ) E0 γ ∧
    l2EnergySq ((rank1Abliteration u).mulVec u) = 0 ∧
    l2EnergySq ((rank1Abliteration u).mulVec v) =
      l2EnergySq v - (∑ i : Fin n, u i * v i) ^ 2 ∧
    l2EnergySq ((rank1Abliteration u).mulVec v) < l2EnergySq v := by
  rcases hGap with ⟨hHSym, ⟨hPSym, hPIdem⟩, hHP, hQuad⟩
  rcases hOrth with ⟨hUTU, hUUT⟩
  have hTrace : Matrix.trace (U * P * Uᵀ) = Matrix.trace P := by
    rw [Matrix.trace_mul_comm (U * P) Uᵀ, ← Matrix.mul_assoc, hUTU, Matrix.one_mul]
  have hDressSymH : (U * H * Uᵀ)ᵀ = U * H * Uᵀ := by
    simp [Matrix.transpose_mul, Matrix.mul_assoc, hHSym]
  have hDressSymP : (U * P * Uᵀ)ᵀ = U * P * Uᵀ := by
    simp [Matrix.transpose_mul, Matrix.mul_assoc, hPSym]
  have hDressIdemP : (U * P * Uᵀ) * (U * P * Uᵀ) = U * P * Uᵀ := by
    calc
      (U * P * Uᵀ) * (U * P * Uᵀ)
          = U * P * (Uᵀ * U) * P * Uᵀ := by simp [Matrix.mul_assoc]
      _ = U * (P * P) * Uᵀ := by rw [hUTU, Matrix.mul_one]; simp [Matrix.mul_assoc]
      _ = U * P * Uᵀ := by rw [hPIdem]
  have hDressHP : (U * H * Uᵀ) * (U * P * Uᵀ) = E0 • (U * P * Uᵀ) := by
    calc
      (U * H * Uᵀ) * (U * P * Uᵀ)
          = U * H * (Uᵀ * U) * P * Uᵀ := by simp [Matrix.mul_assoc]
      _ = U * (H * P) * Uᵀ := by rw [hUTU, Matrix.mul_one]; simp [Matrix.mul_assoc]
      _ = E0 • (U * P * Uᵀ) := by rw [hHP]; simp [Matrix.mul_assoc]
  have hDressQuad : ∀ w : Fin n → ℝ, (U * P * Uᵀ).mulVec w = 0 →
      (∑ i : Fin n, w i * ((U * H * Uᵀ).mulVec w) i) ≥ (E0 + γ) * l2EnergySq w := by
    intro w hwKer
    let y : Fin n → ℝ := Uᵀ.mulVec w
    have hyKer : P.mulVec y = 0 := by
      have h0 : Uᵀ.mulVec ((U * P * Uᵀ).mulVec w) = 0 := by rw [hwKer, Matrix.mulVec_zero]
      rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec] at h0
      have hAssoc : Uᵀ * (U * P * Uᵀ) = P * Uᵀ := by
        calc
          Uᵀ * (U * P * Uᵀ) = (Uᵀ * U) * P * Uᵀ := by simp [Matrix.mul_assoc]
          _ = P * Uᵀ := by rw [hUTU, Matrix.one_mul]
      have h1 : (Uᵀ * (U * P * Uᵀ)).mulVec w = 0 := by
        simpa [Matrix.mulVec_mulVec, Matrix.mul_assoc] using h0
      rw [hAssoc, ← Matrix.mulVec_mulVec] at h1
      exact h1
    have hQF : (∑ i : Fin n, w i * ((U * H * Uᵀ).mulVec w) i) =
        ∑ i : Fin n, y i * (H.mulVec y) i := by
      change dotProduct w ((U * H * Uᵀ).mulVec w) = dotProduct y (H.mulVec y)
      calc
        dotProduct w ((U * H * Uᵀ).mulVec w)
            = dotProduct w (U.mulVec (H.mulVec y)) := by
                simp [y, Matrix.mulVec_mulVec, Matrix.mul_assoc]
        _ = dotProduct (Uᵀ.mulVec w) (H.mulVec y) := by
                rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
        _ = dotProduct y (H.mulVec y) := rfl
    have hNormY : l2EnergySq y = l2EnergySq w :=
      orth_preserves_l2EnergySq Uᵀ (by simpa using hUUT) w
    rw [hQF, ← hNormY]
    exact hQuad y hyKer
  have hAblFormula : ∀ w : Fin n → ℝ,
      l2EnergySq ((rank1Abliteration u).mulVec w) =
      l2EnergySq w - (∑ i : Fin n, u i * w i) ^ 2 := by
    intro w
    set s : ℝ := ∑ j : Fin n, u j * w j
    have hComp : ∀ i : Fin n, ((rank1Abliteration u).mulVec w) i = w i - u i * s := by
      intro i
      rw [rank1Abliteration, Matrix.sub_mulVec, Matrix.one_mulVec]
      simp [Matrix.mulVec, dotProduct, s, mul_assoc, Finset.mul_sum]
    simp only [l2EnergySq, hComp]
    have hExpand : ∀ i : Fin n, (w i - u i * s) ^ 2 =
        (w i) ^ 2 - 2 * s * (u i * w i) + s ^ 2 * (u i) ^ 2 := by
      intro i; ring
    simp only [hExpand]
    simp only [sub_eq_add_neg]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
    have hMid : (∑ i : Fin n, -(2 * s * (u i * w i))) = -(2 * s * s) := by
      rw [Finset.sum_neg_distrib, ← Finset.mul_sum]
    have hTail : (∑ i : Fin n, s ^ 2 * (u i) ^ 2) = s ^ 2 * 1 := by
      rw [← Finset.mul_sum]
      change s ^ 2 * l2EnergySq u = s ^ 2 * 1
      rw [hu]
    rw [hMid, hTail]
    ring
  have hAblNull : l2EnergySq ((rank1Abliteration u).mulVec u) = 0 := by
    have h0 := hAblFormula u
    have hUU : (∑ i : Fin n, u i * u i) = l2EnergySq u := by
      unfold l2EnergySq
      refine Finset.sum_congr rfl (fun i _ => ?_)
      ring
    rw [hUU, hu] at h0
    linarith
  have hAblEnergy :
      l2EnergySq ((rank1Abliteration u).mulVec v) =
      l2EnergySq v - (∑ i : Fin n, u i * v i) ^ 2 := hAblFormula v
  have hAblStrict :
      l2EnergySq ((rank1Abliteration u).mulVec v) < l2EnergySq v := by
    rw [hAblEnergy]
    have hPosSq : 0 < (∑ i : Fin n, u i * v i) ^ 2 := sq_pos_of_ne_zero hOverlap
    linarith
  exact ⟨hTrace, ⟨hDressSymH, ⟨hDressSymP, hDressIdemP⟩, hDressHP, hDressQuad⟩,
    hAblNull, hAblEnergy, hAblStrict⟩

theorem challenge3_hayden_nilpotent_hpl_and_16_27_contraction
    {X Q Z : Type*} [AddCommGroup X] [AddCommGroup Q] [AddCommGroup Z]
    (psiXQ : X →+ Q) (psiQZ : Q →+ Z) (hX : X →+ X) (hQ : Q →+ Q)
    (v : X × Q × Z) (c : Fin 3 → Bool) (s e1 e2 e_final : ℕ)
    (hStage1 : 3 * e1 ≤ 4 * s) (hStage2 : 3 * e2 ≤ 4 * e1) (hMaj : 3 * e_final ≤ e2) :
    let Psi := dagPsi psiXQ psiQZ
    let h := dagHomotopy hX hQ
    let A := Psi.comp h
    A (A (A v)) = 0 ∧
    h (A (A v)) = 0 ∧
    h (v - A v + A (A v)) = h v - h (Psi (h v)) ∧
    wt3 c + wt3 (comp3 c) = 3 ∧
    min (wt3 c) (wt3 (comp3 c)) ≤ 1 ∧
    27 * e_final ≤ 16 * s ∧
    (16 : ℚ) / 27 < 1 := by
  dsimp [dagPsi, dagHomotopy, wt3, comp3]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp
  · simp
  · simp [map_sub]
  · rcases Bool.eq_false_or_eq_true (c 0) with h0 | h0 <;>
    rcases Bool.eq_false_or_eq_true (c 1) with h1 | h1 <;>
    rcases Bool.eq_false_or_eq_true (c 2) with h2 | h2 <;>
    simp [h0, h1, h2]
  · rcases Bool.eq_false_or_eq_true (c 0) with h0 | h0 <;>
    rcases Bool.eq_false_or_eq_true (c 1) with h1 | h1 <;>
    rcases Bool.eq_false_or_eq_true (c 2) with h2 | h2 <;>
    simp [h0, h1, h2]
  · omega
  · norm_num

theorem challenge4_kolmogorov_radon_nikodym_pooling_dilution
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (E : Set Ω) (hEm : MeasurableSet E)
    (Δ : ℝ) (hΔ : 0 < Δ)
    (hPos : 0 < (μ E).toReal) (hLt : (μ E).toReal < 1) :
    let p := (μ E).toReal
    let f : Ω → ℝ := E.indicator (fun _ => Δ)
    (∫ ω, f ω ∂μ) = p * Δ ∧
    (p⁻¹ * ∫ ω in E, f ω ∂μ) = Δ ∧
    (∫ ω, f ω ∂μ) < (p⁻¹ * ∫ ω in E, f ω ∂μ) ∧
    (p⁻¹ * ∫ ω in E, f ω ∂μ) / (∫ ω, f ω ∂μ) = 1 / p := by
  dsimp
  have hpNe : (μ E).toReal ≠ 0 := ne_of_gt hPos
  have hΔNe : Δ ≠ 0 := ne_of_gt hΔ
  have hFull : (∫ ω, E.indicator (fun _ => Δ) ω ∂μ) = (μ E).toReal * Δ := by
    rw [MeasureTheory.integral_indicator_const Δ hEm, smul_eq_mul]
    rfl
  have hSub : (∫ ω in E, E.indicator (fun _ => Δ) ω ∂μ) = (μ E).toReal * Δ := by
    rw [MeasureTheory.setIntegral_indicator hEm, Set.inter_self,
      MeasureTheory.setIntegral_const, smul_eq_mul]
    rfl
  have hCond : ((μ E).toReal)⁻¹ * (∫ ω in E, E.indicator (fun _ => Δ) ω ∂μ) = Δ := by
    rw [hSub, ← mul_assoc, inv_mul_cancel₀ hpNe, one_mul]
  refine ⟨hFull, hCond, ?_, ?_⟩
  · rw [hFull, hCond]
    calc
      (μ E).toReal * Δ < 1 * Δ := mul_lt_mul_of_pos_right hLt hΔ
      _ = Δ := one_mul Δ
  · rw [hFull, hCond]
    field_simp [hpNe, hΔNe]

end BespokeOntology.StageF
