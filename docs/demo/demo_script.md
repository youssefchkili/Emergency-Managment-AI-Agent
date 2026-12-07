# Demonstration script (about 12 minutes)

> Educational simulation only: the agent does not give real medical diagnosis or
> treatment advice.

## Before the presentation

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q            # 116 tests must pass
python -m learning.train       # optional: shows the model evaluation (about 15 s)
```

Open a terminal with a large font. Every command below starts from the project folder.
Logs of every scenario are already saved in `docs/demo/logs/` in case the live run fails.

---

## Part 1: complete scenario (4 min)

```powershell
python demo.py -s complete --pause
```

Press Enter at each pause and comment on the output:

| Output | What to say |
|--------|-------------|
| Patients / doctors / beds | The structured interface (JSON) is converted into the internal representation: entities, then a `HospitalState`, then symbolic facts. Example from the statement: P1, 72 y, chest pain, SpO2 87%. |
| `[ML] ML_Risk(P1,Critical,0.9)` | The ML model (logistic regression, best of 4 models) reads P1's **current** measurements. |
| `[DL] DL_Risk(P1,Critical,0.97)` | The LSTM reads the **evolution** of P1's last 5 measurements (HR 105 to 132, BP 110 to 84, SpO2 95 to 87) and detects a deterioration. P3 has a single measurement, so no DL prediction. |
| `[REASONING] CriticalRisk(P1) <= R3 ... from DL_Risk(P1,Critical,0.97)` | Learned evidence becomes a fact of the knowledge base; the rules turn it into `CriticalRisk(P1)` and then `RequiresICU(P1)` (R14). Nothing is inserted by hand. |
| `RequiresSpecialist(P1,Cardiology)` | Unification binds `x` to `P1` in the rule `HasSymptom(x,ChestPain) & RequiresUrgentEvaluation(x) -> RequiresSpecialist(x,Cardiology)`. |
| `[SEARCH] UCS: 8 ... A*: 7 ... cost 14` | The requirements become a search problem. A* gives ICU1 and the cardiologist D1 to P1, D2 and ER1 to P2. P3 waits: only two doctors. |
| `[PLAN] 1. AssignDoctor(P1,D1) ...` | Search chose **what** configuration; planning finds **how**: an ordered sequence of STRIPS actions. TransferToICU only after ReserveICUBed and an evaluation. The validator confirms every precondition holds. |
| `[RESOLUTION] ... Empty clause reached` | Formal proof of `RequiresICU(P1)` by refutation: we add `~RequiresICU(P1)` and resolve until the empty clause. |
| `[ACT] ...` / `[DONE]` | The agent executes the plan step by step and updates its state. |

## Part 2: dynamic scenarios (6 min)

### A. The ICU bed becomes unavailable

```powershell
python demo.py -s icu --pause
```

Point at:
`[CHECK] remaining plan is obsolete: step 1 ReserveICUBed(P1,ICU1) cannot be executed: missing Available(ICU1)`.
The agent does not continue an obsolete plan: `[REPLAN]`, new search (P1 gets ER1, a
fallback that the cost function penalises but accepts), new valid plan.

### B. A second critical patient arrives

```powershell
python demo.py -s new-patient --pause
```

Point at: `[CHECK] requirements changed: +CriticalRisk(P4), ... +RequiresICU(P4)`.
Two critical patients, one ICU bed: the search recomputes the allocation, keeps D1
with P1 (already assigned) and gives D2 and ICU1 to P4, ER1 to P1.

### C. A patient deteriorates

```powershell
python demo.py -s deterioration --pause
```

Point at: the ML and DL models are re-run on the new measurements.
First `+HighRisk(P2)`, then `DL_Risk(P2,Critical,0.93)` gives `+CriticalRisk(P2), +RequiresICU(P2)`:
each change of requirements produces a new plan. The third measurement changes nothing:
`plan still valid and requirements unchanged -> continue`.

### D. The doctor leaves (if time allows)

```powershell
python demo.py -s doctor
```

D1 leaves while treating P1: `Reevaluate(P1,D1)` is no longer possible, the agent assigns D2.

## Part 3: conclusion (2 min)

- No component decides alone: ML/DL give evidence, logic interprets it, search
  chooses the allocation, planning orders the actions, the agent loop adapts.
- Optional: `python -m search.compare` shows that A* explores about 3.7 times
  fewer states than UCS for the same optimal cost.

## Likely questions

| Question | Short answer |
|----------|--------------|
| Difference between ML and DL here? | ML: current vitals of one moment (tabular). DL: LSTM over the last 5 measurements, sees trends. On data where final values overlap, the LSTM reaches F1 0.94 vs 0.48 for a model that only sees the last step. |
| Why is the heuristic admissible? | It adds, for each undecided need, the cheapest option still free and ignores conflicts between patients, so it never exceeds the real remaining cost. |
| Search vs planning? | Search picks the best final configuration (who gets which resource). Planning finds the ordered actions, with preconditions and effects, that reach it. |
| What if the predictions disagree? | Both facts enter the KB. The rules take the more serious risk, because every risk level adds requirements. Low-confidence predictions (< 0.6) are ignored. |
| Is the data real? | No, synthetic data generated with a fixed seed; results describe the method, not clinical performance. |
