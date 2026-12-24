/-
SPDX-License-Identifier: Apache-2.0
bespoke ontology (the kitchen) — Wave 11 Stage G Lean 4 Dual-Environment Kernel Comparator (`Comparator.lean`)

Verifies at the elaborated Lean 4 kernel AST level (not regex/text only):
  1. All 10 shared definitions in `Challenge` and `Solution` have identical elaborated types AND values.
  2. All 5 Stage G challenge theorems in `Challenge` and `Solution` have identical elaborated types & level params.
  3. All 5 theorems in `Solution` depend strictly on permitted foundational axioms (`propext`, `Quot.sound`, `Classical.choice`),
     with zero `sorryAx`, zero custom `axiom`, and zero `Lean.ofReduceBool` (`native_decide`).
  4. Zero forbidden escape tokens in `Solution.lean`.
  5. Optional independent Rust `nanoda_bin` kernel replay (`leanexport` -> `nanoda_bin`) when `--nanoda <bin>` is passed.
-/

import Lean

open Lean

private def defNames : List Name := [
  `BespokeOntology.StageG.xorParity7,
  `BespokeOntology.StageG.reconstructD8Coord7,
  `BespokeOntology.StageG.l2EnergySq,
  `BespokeOntology.StageG.IsOrthProjector,
  `BespokeOntology.StageG.ransEncode,
  `BespokeOntology.StageG.ransDecode,
  `BespokeOntology.StageG.ludersCondState,
  `BespokeOntology.StageG.e8NormSq,
  `BespokeOntology.StageG.e8Sym,
  `BespokeOntology.StageG.e8RecoverSymbol7
]

private def thmNames : List Name := [
  `BespokeOntology.StageG.challenge1_e8_d8_gf2_parity_recovery,
  `BespokeOntology.StageG.challenge2_dumitrescu_cross_expert_energy_contraction,
  `BespokeOntology.StageG.challenge3_kolmogorov_radon_nikodym_and_rans_invertibility,
  `BespokeOntology.StageG.challenge4_luders_quantum_conditioning,
  `BespokeOntology.StageG.challenge5_e8_rans4_wide_shell_xor_closure_and_octave_contraction
]

private def permittedAxioms : List Name := [
  `propext,
  `Quot.sound,
  `Classical.choice
]

private partial def collectAxiomsDfs (env : Environment) (n : Name)
    (visited : NameSet) (axioms : NameSet) : (NameSet × NameSet) :=
  if visited.contains n then (visited, axioms)
  else
    let visited := visited.insert n
    match env.find? n with
    | none => (visited, axioms)
    | some (.axiomInfo _) => (visited, axioms.insert n)
    | some ci =>
      let deps := ci.type.getUsedConstants ++
        (match ci.value? with | some v => v.getUsedConstants | none => #[])
      deps.foldl (fun (v, a) d => collectAxiomsDfs env d v a) (visited, axioms)

private def collectAxiomsFor (env : Environment) (n : Name) : List Name :=
  (collectAxiomsDfs env n {} {}).2.toList

private def checkNoForbiddenTokens (src : String) : List String :=
  let forbidden := ["sorry", "admit", "native_decide", "implemented_by", "skipKernelTC", "@[extern]", "unsafe ", "axiom ", "partial "]
  forbidden.filter fun tok => (src.splitOn tok).length > 1

def main (args : List String) : IO UInt32 := do
  initSearchPath (← findSysroot)
  let mut nanodaBin : Option String := none
  let mut leanExportBin : String := "leanexport"
  let mut solutionPath : String := "Solution.lean"
  let mut i := 0
  while i < args.length do
    match args[i]? with
    | some "--nanoda" =>
      nanodaBin := args[i + 1]?
      i := i + 2
    | some "--leanexport" =>
      if let some p := args[i + 1]? then leanExportBin := p
      i := i + 2
    | some "--solution" =>
      if let some p := args[i + 1]? then solutionPath := p
      i := i + 2
    | _ =>
      i := i + 1

  let envChal ← importModules #[{ module := `Challenge }] {} (trustLevel := 0)
  let envSol  ← importModules #[{ module := `Solution  }] {} (trustLevel := 0)

  -- 1. Verify all 7 shared definitions match identically (type + body) in elaborated kernel AST!
  for dn in defNames do
    match envChal.find? dn, envSol.find? dn with
    | some ciC, some ciS =>
      if ciC.levelParams != ciS.levelParams || ciC.type != ciS.type then
        IO.eprintln s!"FAIL: definition signature mismatch for {dn}"
        return 1
      match ciC.value?, ciS.value? with
      | some vC, some vS =>
        if vC != vS then
          IO.eprintln s!"FAIL: definition body mismatch for {dn}"
          return 1
      | _, _ =>
        IO.eprintln s!"FAIL: missing definition body for {dn}"
        return 1
    | _, _ =>
      IO.eprintln s!"FAIL: definition {dn} missing from Challenge or Solution"
      return 1
  IO.println s!"[COMPARATOR] 10/10 shared definition kernel ASTs identical (Challenge == Solution)"

  -- 2. Verify all 4 theorem signatures match identically and check axioms in Solution!
  for tn in thmNames do
    match envChal.find? tn, envSol.find? tn with
    | some ciC, some ciS =>
      if ciC.levelParams != ciS.levelParams || ciC.type != ciS.type then
        IO.eprintln s!"FAIL: theorem statement mismatch for {tn}"
        return 1
      let axs := collectAxiomsFor envSol tn
      let bad := axs.filter fun a => !(permittedAxioms.contains a)
      if !bad.isEmpty then
        IO.eprintln s!"FAIL: theorem {tn} uses unpermitted axioms: {bad}"
        return 1
      IO.println s!"[COMPARATOR] PASS theorem {tn} | axioms={axs}"
    | _, _ =>
      IO.eprintln s!"FAIL: theorem {tn} missing from Challenge or Solution"
      return 1

  -- 3. Verify 0 forbidden escape tokens in Solution.lean source
  let solSrc ← IO.FS.readFile solutionPath
  let hits := checkNoForbiddenTokens solSrc
  if !hits.isEmpty then
    IO.eprintln s!"FAIL: forbidden escape tokens in {solutionPath}: {hits}"
    return 1
  IO.println s!"[COMPARATOR] PASS Solution.lean escape audit (0 forbidden tokens; Challenge.lean carries 5 specification sorry stubs)"

  -- 4. Optional independent Rust nanoda_bin replay
  if let some nbin := nanodaBin then
    let expFile := "/tmp/stage_g_comparator.export"
    let cfgFile := "/tmp/stage_g_comparator_nanoda.json"
    let leOut ← IO.Process.output {
      cmd := leanExportBin
      args := #["Solution", "--",
        "BespokeOntology.StageG.challenge1_e8_d8_gf2_parity_recovery",
        "BespokeOntology.StageG.challenge2_dumitrescu_cross_expert_energy_contraction",
        "BespokeOntology.StageG.challenge3_kolmogorov_radon_nikodym_and_rans_invertibility",
        "BespokeOntology.StageG.challenge4_luders_quantum_conditioning",
        "BespokeOntology.StageG.challenge5_e8_rans4_wide_shell_xor_closure_and_octave_contraction"]
    }
    if leOut.exitCode != 0 then
      IO.eprintln s!"FAIL: leanexport exited {leOut.exitCode}: {leOut.stderr}"
      return 1
    IO.FS.writeFile expFile leOut.stdout
    let cfgJson := "{\"export_file_path\":\"" ++ expFile ++ "\",\"use_stdin\":false,\"permitted_axioms\":[\"propext\",\"Quot.sound\",\"Classical.choice\"],\"unpermitted_axiom_hard_error\":true,\"enable_partitions\":false,\"nat_extension\":true,\"string_extension\":true,\"pp_decl_depth\":0,\"pp_options\":{},\"pp_to_stdout\":false,\"print_success_message\":true}\n"
    IO.FS.writeFile cfgFile cfgJson
    let nOut ← IO.Process.output { cmd := nbin, args := #[cfgFile] }
    if nOut.exitCode != 0 then
      IO.eprintln s!"FAIL: nanoda_bin exited {nOut.exitCode}: {nOut.stdout} {nOut.stderr}"
      return 1
    IO.println s!"[COMPARATOR] PASS independent Rust nanoda_bin kernel verification (rc=0)"

  IO.println "[COMPARATOR] ALL_GATES_PASSED"
  return 0
