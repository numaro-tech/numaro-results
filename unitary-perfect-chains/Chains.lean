import Erdos1052.GaleResult
import Erdos1052.QuartetResult

/-! Unitary perfect numbers and chains of full odd prime powers.
The general finiteness question in Erdős problem 1052 remains open. -/

namespace Erdos1052.Chains
open Finset
set_option autoImplicit false

/-- Connect the predicate used below directly to proper unitary divisors. -/
theorem definition_check (n : ℕ) :
    IsUnitaryPerfect n ↔
      (∑ d ∈ (Ico 1 n).filter (fun d => d ∣ n ∧ d.Coprime (n / d)), d) = n ∧ 0 < n :=
  Iff.rfl

/-- A cover of the full odd prime powers by at most k increasing chains.
Only consecutive members of a chain must satisfy the divisibility condition. -/
def HasCover (n k : ℕ) : Prop :=
  ∃ L : Finset (Finset ℕ), L.card ≤ k ∧
    L.biUnion id = (n.primeFactors.erase 2).image (fun p => p ^ n.factorization p) ∧
    ∀ I ∈ L, ∀ x ∈ I, ∀ y ∈ I, x < y →
      (∀ z ∈ I, x < z → z < y → False) → x ∣ y + 1

/-- The main classification has no constraint on the exponent of 2. -/
theorem three_chains (n : ℕ) :
    (IsUnitaryPerfect n ∧ HasCover n 3) ↔
      n ∈ ({6, 60, 90, 87360} : Set ℕ) :=
  Gale.three_chains n

/-- The minimum cover size cannot be three. -/
theorem no_exactly_three {n : ℕ} (hn : IsUnitaryPerfect n) (h : HasCover n 3) :
    HasCover n 2 := by
  have hh := (TwoPaths.classification n).mpr ((three_chains n).mp ⟨hn,h⟩)
  exact Terminals.cover_upper (TwoPaths.family hn Subset.rfl) hh.2

/-- A necessary condition for the next possible minimum cover size. -/
theorem four_chains {n : ℕ} (hn : IsUnitaryPerfect n)
    (h : HasCover n 4) (h₃ : ¬ HasCover n 3) :
    Even (n.factorization 2) ∧ n.factorization 3 = 1 ∧
    ((n.factorization 5 = 1 ∧ n.factorization 7 = 1) ∨
     (n.factorization 5 = 1 ∧ n.factorization 13 = 1) ∨
     (n.factorization 7 = 1 ∧ n.factorization 13 = 1)) :=
  Quartet.exponents hn h (fun hm => h₃ ((three_chains n).mpr hm).2)

set_option maxHeartbeats 6000000 in
theorem wall :
    IsUnitaryPerfect 146361946186458562560000 ∧
    HasCover 146361946186458562560000 4 ∧
    ¬ HasCover 146361946186458562560000 3 := by
  have hn := isUnitaryPerfect_146361946186458562560000
  refine ⟨hn, Terminals.cover_upper (TwoPaths.family hn Subset.rfl) ?_, ?_⟩
  · decide +kernel
  intro hc
  exact (by decide : 146361946186458562560000 ∉ ({6, 60, 90, 87360} : Set ℕ))
    ((three_chains _).mp ⟨hn,hc⟩)

#print axioms definition_check
#print axioms three_chains
#print axioms no_exactly_three
#print axioms four_chains
#print axioms wall

end Erdos1052.Chains
