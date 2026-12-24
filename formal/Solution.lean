/-
SPDX-License-Identifier: Apache-2.0
bespoke ontology (the kitchen) — Wave 11 Stage G Machine-Checked Solution (`Solution.lean`)

Complete proofs of all four theorems declared in `Challenge.lean` using only standard Lean 4
foundational rules (`propext`, `Quot.sound`, `Classical.choice`).
Verified via `lake exe comparator --config comparator.json` (`"enable_nanoda": true`).
-/

import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open scoped BigOperators Matrix

namespace BespokeOntology.StageG

def xorParity7 (u0 u1 u2 u3 u4 u5 u6 : ℕ) : ℕ :=
  (u0 ^^^ u1 ^^^ u2 ^^^ u3 ^^^ u4 ^^^ u5 ^^^ u6) &&& 1

def reconstructD8Coord7 (u0 u1 u2 u3 u4 u5 u6 q7 : ℕ) : ℕ :=
  2 * q7 + xorParity7 u0 u1 u2 u3 u4 u5 u6

def l2EnergySq {ι : Type*} [Fintype ι] (x : ι → ℝ) : ℝ :=
  ∑ i : ι, (x i) ^ 2

def IsOrthProjector {ι : Type*} [Fintype ι] [DecidableEq ι] (P : Matrix ι ι ℝ) : Prop :=
  Pᵀ = P ∧ P * P = P

def ransEncode (M f c x : ℕ) : ℕ :=
  (x / f) * M + (x % f) + c

def ransDecode (M f c y : ℕ) : ℕ :=
  f * (y / M) + (y % M - c)

noncomputable def ludersCondState {ι : Type*} [Fintype ι] [DecidableEq ι]
    (P ρ : Matrix ι ι ℝ) : Matrix ι ι ℝ :=
  (Matrix.trace (P * ρ * P))⁻¹ • (P * ρ * P)

/-- Squared `ℓ₂` norm of an integer 8-vector (`E_8` coordinate lattice). -/
def e8NormSq (z : Fin 8 → ℤ) : ℤ :=
  ∑ k : Fin 8, (z k) * (z k)

/-- 32-symbol `[-16..+15]` hardware alphabet encoding `u_k = z_k + 16 ∈ [0,31]`. -/
def e8Sym (z : Fin 8 → ℤ) (k : Fin 8) : ℕ :=
  (z k + 16).toNat

/-- Recover the 8th stored symbol from `u7 / 2` and the `𝔽₂` XOR parity of `u0..u6`. -/
def e8RecoverSymbol7 (u0 u1 u2 u3 u4 u5 u6 u7 : ℕ) : ℕ :=
  2 * (u7 / 2) + xorParity7 u0 u1 u2 u3 u4 u5 u6

/-!
## Supporting Lemmas
-/

private lemma nat_and_one_eq_mod_two (a : ℕ) : a &&& 1 = a % 2 := by
  simp [Nat.and_one_is_mod]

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

private lemma nat_xor_mod_two_add (a b c : ℕ) : ((a ^^^ b) + c) % 2 = (a + b + c) % 2 := by
  rw [Nat.add_mod, nat_xor_mod_two, ← Nat.add_mod]

private lemma xorParity7_eq_sum_mod_two (u0 u1 u2 u3 u4 u5 u6 : ℕ) :
    xorParity7 u0 u1 u2 u3 u4 u5 u6 = (u0 + u1 + u2 + u3 + u4 + u5 + u6) % 2 := by
  unfold xorParity7
  rw [nat_and_one_eq_mod_two]
  calc
    (u0 ^^^ u1 ^^^ u2 ^^^ u3 ^^^ u4 ^^^ u5 ^^^ u6) % 2
        = ((u0 ^^^ u1 ^^^ u2 ^^^ u3 ^^^ u4 ^^^ u5) + u6) % 2 := nat_xor_mod_two _ _
    _ = ((u0 ^^^ u1 ^^^ u2 ^^^ u3 ^^^ u4) + (u5 + u6)) % 2 := by rw [nat_xor_mod_two_add, add_assoc]
    _ = ((u0 ^^^ u1 ^^^ u2 ^^^ u3) + (u4 + (u5 + u6))) % 2 := by rw [nat_xor_mod_two_add, add_assoc]
    _ = ((u0 ^^^ u1 ^^^ u2) + (u3 + (u4 + (u5 + u6)))) % 2 := by rw [nat_xor_mod_two_add, add_assoc]
    _ = ((u0 ^^^ u1) + (u2 + (u3 + (u4 + (u5 + u6))))) % 2 := by rw [nat_xor_mod_two_add, add_assoc]
    _ = (u0 + u1 + u2 + u3 + u4 + u5 + u6) % 2 := by rw [nat_xor_mod_two_add]; ac_rfl

private lemma l2EnergySq_eq_dotProduct {ι : Type*} [Fintype ι] (x : ι → ℝ) :
    l2EnergySq x = dotProduct x x := by
  simp [l2EnergySq, dotProduct, sq]

private lemma l2EnergySq_nonneg {ι : Type*} [Fintype ι] (x : ι → ℝ) :
    0 ≤ l2EnergySq x := by
  unfold l2EnergySq
  exact Finset.sum_nonneg (fun i _ => sq_nonneg (x i))

private lemma e8_abs_le_twelve (z : Fin 8 → ℤ) (hNorm : e8NormSq z ≤ 162) (k : Fin 8) :
    |z k| ≤ 12 := by
  have hsq_le : (z k) * (z k) ≤ 162 := by
    calc
      (z k) * (z k) ≤ ∑ i : Fin 8, (z i) * (z i) := by
        exact Finset.single_le_sum (fun i _ => mul_self_nonneg (z i)) (Finset.mem_univ k)
      _ ≤ 162 := hNorm
  have hsq_abs : (|z k| : ℤ) ^ 2 ≤ 162 := by
    rw [sq_abs, sq]
    exact hsq_le
  by_contra h
  have h13 : (13 : ℤ) ≤ |z k| := by omega
  have hsq13 : (13 : ℤ) ^ 2 ≤ (|z k| : ℤ) ^ 2 := by
    exact pow_le_pow_left₀ (by norm_num) h13 2
  have h169 : (169 : ℤ) ≤ (z k) ^ 2 := by
    have h := hsq13
    rw [sq_abs] at h
    norm_num at h
    exact h
  have hsq_abs_z : (z k) ^ 2 ≤ 162 := by
    have h := hsq_abs
    rwa [sq_abs] at h
  linarith [hsq_abs_z, h169]

/-!
## Proofs of Certified Stage G Challenge Theorems
-/

theorem challenge1_e8_d8_gf2_parity_recovery
    (u0 u1 u2 u3 u4 u5 u6 q7 u7 : ℕ)
    (hEven : (u0 + u1 + u2 + u3 + u4 + u5 + u6 + u7) % 2 = 0) :
    (u0 + u1 + u2 + u3 + u4 + u5 + u6 + reconstructD8Coord7 u0 u1 u2 u3 u4 u5 u6 q7) % 2 = 0 ∧
    reconstructD8Coord7 u0 u1 u2 u3 u4 u5 u6 (u7 / 2) = u7 := by
  unfold reconstructD8Coord7
  rw [xorParity7_eq_sum_mod_two]
  constructor
  · omega
  · omega

theorem challenge2_dumitrescu_cross_expert_energy_contraction
    {n : ℕ} (P : Matrix (Fin n) (Fin n) ℝ) (e : Fin n → ℝ)
    (hP : IsOrthProjector P) :
    let s := P.mulVec e
    let r := ((1 : Matrix (Fin n) (Fin n) ℝ) - P).mulVec e
    dotProduct s r = 0 ∧
    l2EnergySq e = l2EnergySq s + l2EnergySq r ∧
    l2EnergySq r ≤ l2EnergySq e ∧
    (0 < l2EnergySq s → l2EnergySq r < l2EnergySq e) := by
  rcases hP with ⟨hPSym, hPIdem⟩
  dsimp only
  set s := P.mulVec e
  set r := ((1 : Matrix (Fin n) (Fin n) ℝ) - P).mulVec e
  have hOrthMat : ((1 : Matrix (Fin n) (Fin n) ℝ) - P)ᵀ * P = 0 := by
    rw [Matrix.transpose_sub, Matrix.transpose_one, hPSym, Matrix.sub_mul, Matrix.one_mul, hPIdem, sub_self]
  have hDotSR : dotProduct s r = 0 := by
    calc
      dotProduct (P.mulVec e) (((1 : Matrix (Fin n) (Fin n) ℝ) - P).mulVec e)
          = dotProduct (((1 : Matrix (Fin n) (Fin n) ℝ) - P)ᵀ.mulVec (P.mulVec e)) e := by
              rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
      _ = dotProduct ((((1 : Matrix (Fin n) (Fin n) ℝ) - P)ᵀ * P).mulVec e) e := by
              rw [Matrix.mulVec_mulVec]
      _ = 0 := by
              rw [hOrthMat, Matrix.zero_mulVec, zero_dotProduct]
  have hSumVec : s + r = e := by
    ext i
    simp [s, r, Matrix.sub_mulVec, Matrix.one_mulVec]
  have hPyth : l2EnergySq e = l2EnergySq s + l2EnergySq r := by
    rw [l2EnergySq_eq_dotProduct, l2EnergySq_eq_dotProduct, l2EnergySq_eq_dotProduct]
    rw [← hSumVec, dotProduct_add, add_dotProduct, add_dotProduct]
    have hDotRS : dotProduct r s = 0 := by rw [dotProduct_comm, hDotSR]
    rw [hDotSR, hDotRS]
    ring
  have hLe : l2EnergySq r ≤ l2EnergySq e := by
    have hsNonneg : 0 ≤ l2EnergySq s := l2EnergySq_nonneg s
    linarith
  have hLt : 0 < l2EnergySq s → l2EnergySq r < l2EnergySq e := by
    intro hPos
    linarith
  exact ⟨hDotSR, hPyth, hLe, hLt⟩

theorem challenge3_kolmogorov_radon_nikodym_and_rans_invertibility
    {ι : Type*} [Fintype ι] (p q f : ι → ℝ)
    (hq : ∀ i : ι, q i ≠ 0) (hpSum : ∑ i : ι, p i = 1)
    (M freq cum x : ℕ) (hFreq : 0 < freq) (hBound : cum + freq ≤ M) :
    (∑ i : ι, q i * ((p i / q i) * f i)) = (∑ i : ι, p i * f i) ∧
    (∑ i : ι, q i * (p i / q i)) = 1 ∧
    cum ≤ ransEncode M freq cum x % M ∧
    ransEncode M freq cum x % M < cum + freq ∧
    ransDecode M freq cum (ransEncode M freq cum x) = x := by
  have hRN : (∑ i : ι, q i * ((p i / q i) * f i)) = (∑ i : ι, p i * f i) := by
    refine Finset.sum_congr rfl (fun i _ => ?_)
    have hqi : q i ≠ 0 := hq i
    field_simp [hqi]
  have hRNOne : (∑ i : ι, q i * (p i / q i)) = 1 := by
    calc
      (∑ i : ι, q i * (p i / q i)) = ∑ i : ι, p i := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        have hqi : q i ≠ 0 := hq i
        field_simp [hqi]
      _ = 1 := hpSum
  have hRemLt : x % freq < freq := Nat.mod_lt x hFreq
  have hSlotLt : x % freq + cum < M := by omega
  have hMpos : 0 < M := by omega
  have hEncEq : ransEncode M freq cum x = (x % freq + cum) + M * (x / freq) := by
    unfold ransEncode
    ring
  have hMod : ransEncode M freq cum x % M = x % freq + cum := by
    rw [hEncEq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hSlotLt]
  have hDiv : ransEncode M freq cum x / M = x / freq := by
    rw [hEncEq, Nat.add_mul_div_left _ _ hMpos, Nat.div_eq_of_lt hSlotLt, zero_add]
  have hDec : ransDecode M freq cum (ransEncode M freq cum x) = x := by
    unfold ransDecode
    rw [hDiv, hMod]
    have hSub : x % freq + cum - cum = x % freq := Nat.add_sub_cancel _ _
    rw [hSub]
    exact Nat.div_add_mod x freq
  refine ⟨hRN, hRNOne, ?_, ?_, hDec⟩
  · omega
  · omega

theorem challenge4_luders_quantum_conditioning
    {n : ℕ} (P ρ O : Matrix (Fin n) (Fin n) ℝ)
    (hP : IsOrthProjector P)
    (hProb : Matrix.trace (P * ρ * P) ≠ 0) :
    let ρc := ludersCondState P ρ
    Matrix.trace ρc = 1 ∧
    P * ρc * P = ρc ∧
    Matrix.trace (ρc * O) = Matrix.trace (ρc * (P * O * P)) ∧
    (P * O ≠ O * P →
      ((1 : Matrix (Fin n) (Fin n) ℝ) - P) * O * P ≠ 0 ∨
      P * O * ((1 : Matrix (Fin n) (Fin n) ℝ) - P) ≠ 0) := by
  rcases hP with ⟨_hPSym, hPIdem⟩
  dsimp only
  set ρc := ludersCondState P ρ
  have hTraceOne : Matrix.trace ρc = 1 := by
    simp [ρc, ludersCondState, Matrix.trace_smul, smul_eq_mul, inv_mul_cancel₀ hProb]
  have hProjInv : P * ρc * P = ρc := by
    simp only [ρc, ludersCondState, Matrix.mul_smul, Matrix.smul_mul]
    congr 1
    calc
      P * (P * ρ * P) * P = (P * P) * ρ * (P * P) := by simp [Matrix.mul_assoc]
      _ = P * ρ * P := by rw [hPIdem]
  have hExpectLoc : Matrix.trace (ρc * O) = Matrix.trace (ρc * (P * O * P)) := by
    calc
      Matrix.trace (ρc * O)
          = Matrix.trace ((P * ρc * P) * O) := by rw [hProjInv]
      _ = Matrix.trace (P * (ρc * (P * O))) := by simp [Matrix.mul_assoc]
      _ = Matrix.trace ((ρc * (P * O)) * P) := Matrix.trace_mul_comm P (ρc * (P * O))
      _ = Matrix.trace (ρc * (P * O * P)) := by simp [Matrix.mul_assoc]
  have hNonComm :
      P * O ≠ O * P →
        ((1 : Matrix (Fin n) (Fin n) ℝ) - P) * O * P ≠ 0 ∨
        P * O * ((1 : Matrix (Fin n) (Fin n) ℝ) - P) ≠ 0 := by
    intro hNe
    by_contra hBoth
    push Not at hBoth
    rcases hBoth with ⟨h1, h2⟩
    have hOP : O * P = P * O * P := by
      have hSub : O * P - P * O * P = 0 := by
        simpa [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc] using h1
      exact sub_eq_zero.mp hSub
    have hPO : P * O = P * O * P := by
      have hSub : P * O - P * O * P = 0 := by
        simpa [Matrix.mul_sub, Matrix.mul_one, Matrix.mul_assoc] using h2
      exact sub_eq_zero.mp hSub
    exact hNe (hPO.trans hOP.symm)
  exact ⟨hTraceOne, hProjInv, hExpectLoc, hNonComm⟩

theorem challenge5_e8_rans4_wide_shell_xor_closure_and_octave_contraction
    (z : Fin 8 → ℤ)
    (hNorm : e8NormSq z ≤ 162)
    (hEven : (∑ k : Fin 8, z k) % 2 = 0)
    (max_norm d3 : ℝ) (hd3 : 0 < d3) (hmax : 0 < max_norm) :
    (∀ k : Fin 8, |z k| ≤ 12) ∧
    (∀ k : Fin 8, e8Sym z k < 32) ∧
    e8RecoverSymbol7 (e8Sym z 0) (e8Sym z 1) (e8Sym z 2) (e8Sym z 3)
      (e8Sym z 4) (e8Sym z 5) (e8Sym z 6) (e8Sym z 7) = e8Sym z 7 ∧
    (max_norm / (2 * d3)) ^ 2 = (1 / 4 : ℝ) * (max_norm / d3) ^ 2 ∧
    (max_norm / (2 * d3)) ^ 2 < (max_norm / d3) ^ 2 := by
  have hAbs : ∀ k : Fin 8, |z k| ≤ 12 := fun k => e8_abs_le_twelve z hNorm k
  have hSymLt : ∀ k : Fin 8, e8Sym z k < 32 := by
    intro k
    unfold e8Sym
    have hle := abs_le.mp (hAbs k)
    have hnonneg : 0 ≤ z k + 16 := by omega
    have hlt : z k + 16 < 32 := by omega
    have hcast : ((z k + 16).toNat : ℤ) < 32 := by
      rw [Int.toNat_of_nonneg hnonneg]
      exact hlt
    exact_mod_cast hcast
  have hn_eq : ∀ k : Fin 8, (e8Sym z k : ℤ) = z k + 16 := by
    intro k
    unfold e8Sym
    exact Int.toNat_of_nonneg (by have hle := abs_le.mp (hAbs k); omega)
  have hz_eq : ∀ k : Fin 8, z k = (e8Sym z k : ℤ) - 16 := by
    intro k
    have := hn_eq k
    omega
  have hsum_z_eq : (∑ k : Fin 8, z k) = (∑ k : Fin 8, (e8Sym z k : ℤ)) - 128 := by
    simp [hz_eq, Finset.sum_sub_distrib]
  have htotal_int : ((∑ k : Fin 8, e8Sym z k : ℕ) : ℤ) % 2 = 0 := by
    have h := hEven
    rw [hsum_z_eq] at h
    have hcast : ((∑ k : Fin 8, e8Sym z k : ℕ) : ℤ) = (∑ k : Fin 8, (e8Sym z k : ℤ)) := by simp
    rw [hcast]
    omega
  have htotal : (∑ k : Fin 8, e8Sym z k) % 2 = 0 := by
    exact_mod_cast htotal_int
  have hparity : (e8Sym z 0 + e8Sym z 1 + e8Sym z 2 + e8Sym z 3 + e8Sym z 4 + e8Sym z 5 + e8Sym z 6) % 2 =
      e8Sym z 7 % 2 := by
    have hsum8 : (∑ k : Fin 8, e8Sym z k) = e8Sym z 0 + e8Sym z 1 + e8Sym z 2 + e8Sym z 3 + e8Sym z 4 + e8Sym z 5 + e8Sym z 6 + e8Sym z 7 := by
      simp [Fin.sum_univ_succ]
      ring
    have htot2 : (e8Sym z 0 + e8Sym z 1 + e8Sym z 2 + e8Sym z 3 + e8Sym z 4 + e8Sym z 5 + e8Sym z 6 + e8Sym z 7) % 2 = 0 := by
      rw [← hsum8]
      exact htotal
    omega
  have hrec : e8RecoverSymbol7 (e8Sym z 0) (e8Sym z 1) (e8Sym z 2) (e8Sym z 3)
      (e8Sym z 4) (e8Sym z 5) (e8Sym z 6) (e8Sym z 7) = e8Sym z 7 := by
    unfold e8RecoverSymbol7
    rw [xorParity7_eq_sum_mod_two, hparity]
    exact Nat.div_add_mod (e8Sym z 7) 2
  have hB1 : (max_norm / (2 * d3)) ^ 2 = (1 / 4 : ℝ) * (max_norm / d3) ^ 2 := by
    field_simp [ne_of_gt hd3]
    ring
  have hB2 : (max_norm / (2 * d3)) ^ 2 < (max_norm / d3) ^ 2 := by
    have hpos : 0 < (max_norm / d3) ^ 2 := by positivity
    nlinarith [hB1, hpos]
  exact ⟨hAbs, hSymLt, hrec, hB1, hB2⟩

end BespokeOntology.StageG
