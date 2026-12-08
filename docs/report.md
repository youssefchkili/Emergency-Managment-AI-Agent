# Integrated Intelligent Agent for Emergency Management

**GL4 – Artificial Intelligence project, INSAT – 2026**

**Group GL 4/1:** Youssef Chékili, Yasser Chouket, Firas Guizani, Youssef Gargouri,
Mohamed Dhia Selmi, Aziz Kchaou

> **Disclaimer.** The hospital is only an educational case study. The system is a
> simulation and decision-support prototype; it does **not** provide real medical
> diagnosis or treatment recommendations. All data are synthetic.

---

## Table of contents

1. [Introduction](#1-introduction)
2. [Architecture of the agent](#2-architecture-of-the-agent)
3. [Block 1 – Environment and knowledge representation](#3-block-1--environment-and-knowledge-representation)
4. [Block 2 – Logical reasoning, unification and resolution](#4-block-2--logical-reasoning-unification-and-resolution)
5. [Block 3 – Machine learning and deep learning](#5-block-3--machine-learning-and-deep-learning)
6. [Block 4 – Search and resource allocation](#6-block-4--search-and-resource-allocation)
7. [Block 5 – Planning](#7-block-5--planning)
8. [Block 6 – Integration and dynamic environment](#8-block-6--integration-and-dynamic-environment)
9. [Complete end-to-end example](#9-complete-end-to-end-example)
10. [Testing](#10-testing)
11. [Limitations and future work](#11-limitations-and-future-work)
12. [Conclusion](#12-conclusion)
13. [Appendix – how to run](#13-appendix--how-to-run)

---

## 1. Introduction

The goal of the project is one intelligent agent that assists decision-making in a
simulated emergency department. The agent must represent the situation, reason
about it, learn risk patterns from data, choose an allocation of scarce
resources, plan the actions that realize it, and adapt when the situation changes.

The central question is **how different AI techniques can cooperate inside one
agent**. In our implementation no technique decides alone:

* Machine Learning and Deep Learning **provide evidence** (`ML_Risk`, `DL_Risk` facts);
* logical reasoning **interprets** that evidence with explicit knowledge and derives requirements;
* Search **chooses** the resource configuration;
* Planning **orders the actions** that reach that configuration;
* the agent loop **executes** the plan and **reconsiders** its decisions after every change.

The whole system is written in plain Python (about 3,700 lines including tests),
with scikit-learn for ML and PyTorch for the LSTM. Each block was developed on its
own git branch and merged after all tests passed.

## 2. Architecture of the agent

```mermaid
flowchart TB
    IN[JSON scenario / events / CLI] --> ENV[HospitalState<br/>Block 1]
    ENV --> FACTS[Symbolic facts]
    ENV --> ML[ML model<br/>current vitals]
    ENV --> DL[LSTM<br/>vital evolution]
    ML -->|ML_Risk| KB[Knowledge Base<br/>Block 2]
    DL -->|DL_Risk| KB
    FACTS --> KB
    KB -->|forward chaining| REQ[Risks and requirements]
    REQ --> S[A* / UCS allocation<br/>Block 4]
    S --> P[STRIPS planner<br/>Block 5]
    P --> ACT[Execution]
    ACT -->|state updates| ENV
    EV[Event] -->|new state| ENV
    EV --> CHK{Plan still valid?<br/>Requirements unchanged?}
    CHK -->|no| KB
```

| Package | Role | Block |
|---------|------|-------|
| `environment/` | entities, immutable state, facts, JSON interface, objectives | 1 |
| `logic/` | terms, unification, knowledge base, rules, forward chaining, resolution | 2 |
| `learning/` | synthetic data, ML classifiers, LSTM, bridge to the KB | 3 |
| `search/` | allocation problem, best-first search, UCS, A*, comparison | 4 |
| `planning/` | STRIPS actions, planner, plan validator | 5 |
| `agent/` | decision cycle, execution, event handling and replanning | 6 |
| `main.py`, `demo.py` | command line and demonstration | 6 |

---

## 3. Block 1 – Environment and knowledge representation

**Question: what does the agent know about its environment, and how is it represented?**

### 3.1 Entities

| Entity | Properties |
|--------|------------|
| `Patient` | id, age, current `Vitals`, symptoms, history of all measurements, status (waiting / under treatment / in ICU) |
| `Vitals` | heart rate, systolic blood pressure, SpO2, temperature, respiratory rate |
| `Doctor` | id, specialty (Cardiology, General), available |
| `Nurse` | id, available |
| `Bed` | id, type (ER or ICU), available |
| `Equipment` | id, kind (Ventilator, CardiacMonitor), available |
| `Assignment` | patient id, resource id |

### 3.2 State

A **state** is a `HospitalState`: all patients, resources and assignments at one
moment, plus a clock `time`. The state is **immutable**: every update (add a patient,
new measurements, resource (un)available, assign, release) returns a **new**
state. This choice has three advantages used later:

* Search and Planning can explore many alternative states without side effects;
* the agent can compare the state before and after an event (fact differences);
* bugs caused by hidden modifications are avoided.

Example: in the initial state of the statement there are three waiting patients,
two free doctors, two free ER beds and one free ICU bed. After `assign("P1","D1")`
the new state has P1 under treatment and D1 unavailable, while the old state is unchanged.

### 3.3 Symbolic representation

`environment/facts.py` converts a state into predicates, exactly as in the statement:

```
Patient(P1)  Age(P1,72)  HeartRate(P1,132)  BloodPressure(P1,84)  OxygenSaturation(P1,87)
Temperature(P1,39)  HasSymptom(P1,ChestPain)  HasSymptom(P1,ShortnessOfBreath)
LowBloodPressure(P1)  PatientWaiting(P1)
Doctor(D1)  Specialty(D1,Cardiology)  Available(D1)
Bed(ICU1)  Type(ICU1,ICU)  Available(ICU1)
```

Numeric measurements are turned into **qualitative facts** with named thresholds,
so that the logic engine only manipulates symbols:

| Fact | Condition (simulation thresholds) |
|------|-----------------------------------|
| `Tachycardia(P)` | heart rate > 110 |
| `LowBloodPressure(P)` | systolic BP < 90 |
| `LowOxygen(P)` | SpO2 < 92 |
| `HighTemperature(P)` | temperature ≥ 38 °C |
| `Tachypnea(P)` | respiratory rate > 22 |
| `Elderly(P)` | age ≥ 65 |

### 3.4 Objectives of the agent

Defined in `environment/objectives.py` and used by Search and Planning:

| Objective | Type | Where it is used |
|-----------|------|------------------|
| Prioritize critical patients | hard | goal test of the search, planning order |
| Satisfy the derived requirements | hard | slots of the search problem |
| No resource assigned twice | hard | search actions only use free, unused resources |
| Reduce (risk-weighted) waiting | soft | cost of leaving a need unserved |
| Efficient use of scarce resources | soft | cost of using a specialist without need |

### 3.5 Structured interface

Since no LLM is used, information enters the system through:

* **JSON scenarios** (`scenarios/base.json`): patients with current vitals and
  history, doctors, nurses, beds, equipment;
* **JSON events** (`scenarios/events/*.json`): `new_patient`, `update_vitals`,
  `resource_unavailable`, `resource_available`;
* an **interactive command line form** (`python main.py ... --add-patient`).

All inputs are validated (missing values, wrong types, out-of-range measurements,
duplicate ids, unknown bed types) and converted into entities, then a state, then
facts. Symptoms typed as `chest pain` become the constant `ChestPain`.

---

## 4. Block 2 – Logical reasoning, unification and resolution

**Question: what can the agent logically conclude from its knowledge?**

### 4.1 Knowledge base

The knowledge base (`logic/knowledge_base.py`) contains the facts of the current
state, the learned evidence (Block 3) and 19 Horn rules written as readable text
and parsed automatically. Lowercase names are variables.

| Rule | Meaning |
|------|---------|
| R1–R3 | `DL_Risk(x,Medium/High/Critical,p) -> MediumRisk/HighRisk/CriticalRisk(x)` |
| R4–R6 | `ML_Risk(x,Medium/High/Critical,p) -> MediumRisk/HighRisk/CriticalRisk(x)` |
| R7 | `HasSymptom(x,ChestPain) & LowBloodPressure(x) -> HighRisk(x)` |
| R8 | `LowOxygen(x) & Tachycardia(x) -> HighRisk(x)` |
| R9 | `HasSymptom(x,ShortnessOfBreath) & LowOxygen(x) -> HighRisk(x)` |
| R10 | `HighRisk(x) & LowOxygen(x) & Tachypnea(x) -> CriticalRisk(x)` |
| R11 | `HighTemperature(x) -> MediumRisk(x)` |
| R12, R13 | `HighRisk(x)` or `CriticalRisk(x) -> RequiresUrgentEvaluation(x)` |
| R14 | `CriticalRisk(x) -> RequiresICU(x)` |
| R15 | `HasSymptom(x,ChestPain) & RequiresUrgentEvaluation(x) -> RequiresSpecialist(x,Cardiology)` |
| R16, R17 | `HighRisk(x)` or `MediumRisk(x) -> RequiresERBed(x)` |
| R18 | `HasSymptom(x,AbdominalPain) -> RequiresExamination(x)` |
| R19 | `Patient(x) -> RequiresDoctor(x)` |

The learned-evidence rules are listed first so that, when a prediction supports a
conclusion, the inference trace shows it.

### 4.2 Unification

`logic/unification.py` implements the classic algorithm: substitutions are
dictionaries, chains of bindings are followed, and the **occurs check** rejects
bindings such as `x = f(x)`. The example of the statement:

```
unify(RequiresSpecialist(x,Cardiology), RequiresSpecialist(P1,Cardiology)) = {x/P1}
```

Rules are **standardized apart** (variables renamed `x_1`, `x_2`, ...) before each use
in resolution, so that two uses of the same rule never interfere.

### 4.3 Deduction (forward chaining)

`logic/inference.py` applies every rule whose premises can all be matched by
unification, adds the conclusion, and repeats until no new fact appears (fixpoint).
Each derived fact keeps its rule, substitution and premises, which gives an
inference trace and proof trees. Extract on the base scenario (with ML/DL evidence):

```
CriticalRisk(P1)  <= R3 {x/P1, p/0.97} from DL_Risk(P1,Critical,0.97)
MediumRisk(P2)  <= R4 {x/P2, p/0.91} from ML_Risk(P2,Medium,0.91)
HighRisk(P1)  <= R7 {x/P1} from HasSymptom(P1,ChestPain), LowBloodPressure(P1)
RequiresUrgentEvaluation(P1)  <= R12 {x/P1} from HighRisk(P1)
RequiresICU(P1)  <= R14 {x/P1} from CriticalRisk(P1)
RequiresSpecialist(P1,Cardiology)  <= R15 {x/P1} from HasSymptom(P1,ChestPain), RequiresUrgentEvaluation(P1)
RequiresERBed(P2)  <= R17 {x/P2} from MediumRisk(P2)
```

These conclusions are **derived**, never inserted manually.

### 4.4 Resolution

`logic/resolution.py` proves a query by **refutation**: facts become unit clauses,
a rule `A & B -> C` becomes the clause `~A | ~B | C`, the negated query is added,
and resolution steps are applied until the empty clause is reached. Because the
knowledge base is made of Horn clauses we use **SLD resolution** (always resolve
the first negative literal of the goal clause), which is complete for Horn
clauses, with backtracking and a depth limit. Queries with variables return the
binding (for example `RequiresSpecialist(P1,s)` gives `s = Cardiology`).

Proof of `RequiresICU(P1)?` on the agent's knowledge base:

```
~RequiresICU(P1)  with  R14: ~CriticalRisk(x_1) | RequiresICU(x_1)  {x_1/P1}  =>  ~CriticalRisk(P1)
  ~CriticalRisk(P1)  with  R3: ~DL_Risk(x_2,Critical,p_2) | CriticalRisk(x_2)  {x_2/P1}  =>  ~DL_Risk(P1,Critical,p_2)
    ~DL_Risk(P1,Critical,p_2)  with  fact: DL_Risk(P1,Critical,0.97)  {p_2/0.97}  =>  []
Empty clause reached => RequiresICU(P1) is PROVED
```

Without learned evidence the same query is proved through the symbolic chain
R14 → R10 → R7 → facts (7 steps). The query `RequiresICU(P3)?` is **not provable**:
the trace shows every branch tried (R10, R7, R8, R9, the ML and DL rules) failing.

### 4.5 Integration with learning

The statement's example `DL_Risk(P1,Critical,0.91) → CriticalRisk(P1) → RequiresICU(P1)`
is reproduced exactly (our model gives 0.97 instead of 0.91). The knowledge base is
therefore not isolated from the learning components.

---

## 5. Block 3 – Machine learning and deep learning

**Question: what can the agent learn from patient data, and how does it become part of its reasoning?**

### 5.1 Datasets

No real patient data is used. `learning/data_generation.py` builds two synthetic,
reproducible datasets (fixed seeds, saved in `data/`):

* **Tabular dataset** (2,000 patients, 4 balanced classes Low / Medium / High / Critical):
  age, heart rate, systolic BP, SpO2, temperature, respiratory rate and three
  symptom flags. Each class has its own overlapping distributions, and 5% of the
  labels are moved to a neighbouring class, so the task is realistic and not trivial.
* **Sequence dataset** (1,600 patients): 5 successive measurements of heart rate,
  systolic BP and SpO2. The **final values** of Medium, High and Critical patients
  are drawn from the same range on purpose; what separates them is the **trend**
  (stable, slowly worsening, quickly worsening). Measurement noise and 5% label
  noise are added.

### 5.2 Machine learning (current state)

Preprocessing: stratified 75/25 train/test split; standardization for the models
that need it (logistic regression, k-NN). Four models are compared:

| Model | Why it was tried | Accuracy | Precision | Recall | F1 (macro) |
|-------|------------------|---------:|----------:|-------:|-----------:|
| Decision Tree (depth 6) | readable rules, but overfits easily | 0.888 | 0.891 | 0.889 | 0.890 |
| Random Forest (150 trees) | robust to noise, non-linear limits | 0.934 | 0.934 | 0.935 | 0.935 |
| **Logistic Regression** | simple, calibrated probabilities | **0.936** | **0.937** | **0.937** | **0.937** |
| k-NN (k = 15) | similarity between patients | 0.922 | 0.923 | 0.922 | 0.923 |

The best model (macro F1) is kept: **logistic regression**. Its confusion matrix
on the 500 test patients:

| true \ predicted | Low | Medium | High | Critical |
|------------------|----:|-------:|-----:|---------:|
| Low | 117 | 4 | 0 | 0 |
| Medium | 4 | 115 | 7 | 0 |
| High | 0 | 3 | 120 | 9 |
| Critical | 0 | 0 | 5 | 116 |

Errors only happen between neighbouring levels, as expected from the overlapping
distributions and the label noise. The good result of a linear model shows that
the risk levels are mostly ordered along the vital signs.

### 5.3 Deep learning (evolution over time)

Model: an **LSTM** (3 inputs, 32 hidden units) followed by a linear layer with 4
outputs, trained with Adam (learning rate 0.01, 150 full-batch epochs, cross-entropy).
Inputs are standardized with the training mean and standard deviation.
To measure what the temporal information brings, it is compared with a
logistic regression that only sees the **last** measurement:

| Model | Accuracy | Precision | Recall | F1 (macro) |
|-------|---------:|----------:|-------:|-----------:|
| **LSTM (5 time steps)** | **0.935** | **0.936** | **0.936** | **0.935** |
| Baseline (last step only) | 0.492 | 0.489 | 0.494 | 0.484 |

LSTM confusion matrix (400 test sequences):

| true \ predicted | Low | Medium | High | Critical |
|------------------|----:|-------:|-----:|---------:|
| Low | 96 | 2 | 0 | 0 |
| Medium | 2 | 96 | 4 | 0 |
| High | 0 | 8 | 87 | 7 |
| Critical | 0 | 0 | 3 | 95 |

The baseline cannot separate stable, slowly worsening and quickly worsening
patients whose final values look alike; the LSTM recognises the trend. For P1 of
the statement (HR 105 → 132, BP 110 → 84, SpO2 95 → 87) the LSTM predicts
**Critical with probability 0.97**; after the "P1 deteriorates" event it still
predicts Critical (0.95).

### 5.4 Roles of ML and DL

| | Machine Learning | Deep Learning |
|---|---|---|
| Input | one snapshot: current vitals, age, symptoms | the last 5 measurements |
| Captures | how abnormal the patient is **now** | whether the patient is **getting worse** |
| Needs | any patient | at least 3 measurements (P3, with a single one, gets no DL prediction) |
| Fact produced | `ML_Risk(P,level,prob)` | `DL_Risk(P,level,prob)` |

### 5.5 From prediction to knowledge

`learning/bridge.py` runs both models on every patient and inserts the predictions
as facts. Only predictions with probability ≥ **0.6** enter the KB (weak evidence
is ignored), and new predictions replace older ones for the same patient. The rules
R1–R6 then translate them into risk levels, as shown in section 4.

### 5.6 Limitations

* **Synthetic data**: the scores describe the method, not clinical performance.
  The distributions were designed by us, so the models partly learn our assumptions.
* **Class imbalance**: classes are balanced by construction; in a real emergency
  department critical patients are rare, and recall on the Critical class would
  need specific attention (class weights, threshold tuning).
* **Overfitting**: limited by the simple models, the depth limit of the tree and a
  held-out test set; no hyper-parameter search was done.
* **Uncertainty**: probabilities are not calibrated. The 0.6 threshold is a simple
  guard. The two models may disagree: in the deterioration scenario the first new
  measurement of P2 gives `ML_Risk(P2,High,0.79)` but `DL_Risk(P2,Low,0.92)`,
  because P2's short history is padded with its first measurement and looks stable.
  Both facts enter the KB; the rules keep the more serious conclusion.

---

## 6. Block 4 – Search and resource allocation

**Question: given the knowledge, priorities, constraints and resources, which valid allocation should the agent select?**

### 6.1 Formulation

The requirements come from the reasoning (never hard-coded): for each patient, its
risk (priority 4 = Critical … 1 = Low), whether it still needs a doctor (and which
specialty), and which bed (ICU if `RequiresICU`, ER if `RequiresERBed`). Resources
already assigned to a patient satisfy its needs.

| Element | Definition |
|---------|------------|
| Slots | every remaining need ("P1 needs a cardiologist", "P1 needs an ICU bed"), most urgent patient first |
| State | the tuple of decisions already taken, one per handled slot (resource id or none) |
| Initial state | `()` – nothing decided |
| Actions | `AssignDoctor(P,D)`, `ReserveICUBed(P,B)`, `ReserveERBed(P,B)` with a **free resource not already used** in this state, or `LeaveDoctorUnassigned(P)` / `LeaveBedUnassigned(P)`. ICU beds are only offered to patients that require the ICU. |
| Transition | append the decision to the state |
| Goal test | every slot decided **and** every critical patient received a doctor and a bed |

No resource can be assigned twice, by construction of the actions.

### 6.2 Cost function

| Decision | Cost | Reason |
|----------|-----:|--------|
| any assignment | 1 | using a resource is not free |
| need left unserved | 10 × priority | the patient waits; waiting is worse for critical patients |
| ER bed instead of a required ICU bed | 1 + 4 × priority | degraded care, but better than nothing |
| general doctor instead of a required specialist | 1 + 3 × priority | degraded care |
| specialist for a patient who does not need one | 1 + 2 | the specialist may be missing for the next critical patient |

This cost expresses the objectives of section 3.4: priority to critical patients,
risk-weighted waiting time and efficient use of scarce resources.

### 6.3 Algorithms and heuristic

Both algorithms share one best-first graph search (`search/best_first.py`):

* **Uniform Cost Search**: f(n) = g(n);
* **A\***: f(n) = g(n) + h(n), where h(n) is the sum, over the needs not decided yet,
  of the cheapest option still available for that need.

**Admissibility.** Each remaining need will be served by one of its options, whose
cost is at least the cheapest option available now (resources only disappear as
decisions are taken). Conflicts between patients are ignored, so h(n) can only be
lower than the real remaining cost: h is admissible (and consistent), and A\* returns
an optimal allocation. It counts the unsatisfied requirements and gives more weight
to critical patients because their unserved and fallback costs are multiplied by
their priority.

### 6.4 Results

Base scenario (statement example): both algorithms find cost **14**:
P1 → D1 (cardiologist) + ICU1, P2 → D2 + ER1, P3 waits (no doctor left).
UCS expands 8 states, A\* 7.

Larger synthetic problem (7 patients, 4 doctors, 1 ICU bed, 3 ER beds), `python -m search.compare`:

| Algorithm | Time (ms) | Expanded states | Generated states | Cost |
|-----------|----------:|----------------:|-----------------:|-----:|
| UCS | 160.7 | 51,636 | 86,046 | 114 |
| A\* | 292.7 | 13,844 | 31,604 | 114 |

A\* explores **3.7 times fewer states** for the same optimal cost. Its wall-clock
time is higher here because the heuristic is recomputed in Python for every
generated state; with a cheaper heuristic implementation, or larger problems where
the explored-state gap grows, A\* would also win in time. The allocation is
meaningful: the critical patients get the specialists, the single ICU bed and the
first ER bed; the high-risk patients get the remaining doctors and beds; the
medium and low-risk patients wait.

---

## 7. Block 5 – Planning

**Question: once a solution is selected, which sequence of actions realizes it?**

### 7.1 Actions (STRIPS)

| Action | Preconditions | Add | Delete |
|--------|---------------|-----|--------|
| `AssignDoctor(P,D)` | `PatientWaiting(P)`, `Available(D)` | `DoctorAssigned(P,D)`, `NotAvailable(D)` | `Available(D)`, `PatientWaiting(P)` |
| `ReserveICUBed(P,B)` | `CriticalRisk(P)`, `Available(B)`, `Type(B,ICU)` | `BedReserved(P,B)`, `NotAvailable(B)` | `Available(B)` |
| `ReserveERBed(P,B)` | `Available(B)`, `Type(B,ER)` | `BedReserved(P,B)`, `NotAvailable(B)` | `Available(B)` |
| `UrgentEvaluation(P,D)` | `DoctorAssigned(P,D)`, `RequiresUrgentEvaluation(P)` | `Evaluated(P)` | – |
| `Evaluation(P,D)` | `DoctorAssigned(P,D)` | `Evaluated(P)` | – |
| `TransferToICU(P,B)` | `BedReserved(P,B)`, `Evaluated(P)`, `Type(B,ICU)` | `InBed(P,B)`, `PatientAssignedToICU(P)` | – |
| `TransferToERBed(P,B)` | `BedReserved(P,B)`, `Evaluated(P)`, `Type(B,ER)` | `InBed(P,B)` | – |
| `StartMonitoring(P,B)` | `InBed(P,B)` | `Monitored(P)` | – |
| `Reevaluate(P,D)` | `Monitored(P)`, `DoctorAssigned(P,D)` | `Reevaluated(P)` | – |

### 7.2 Planner

The allocation of Block 4 gives each patient a doctor and/or a bed. The planner
sets a goal per patient (`Reevaluated(P)` with doctor and bed, `Evaluated(P)` with a
doctor only, `BedReserved(P,B)` with a bed only) and runs a **breadth-first forward
search** in the space of fact sets, using only the ground actions of that patient
with its chosen resources. Patients are planned **most urgent first**, each one
starting from the state reached after the previous patient's actions. Only
applicable actions are expanded, so the planner never produces an action whose
preconditions do not hold. BFS returns the shortest sequence.

Plan for the base scenario:

```
1. AssignDoctor(P1,D1)        7. AssignDoctor(P2,D2)
2. UrgentEvaluation(P1,D1)    8. Evaluation(P2,D2)
3. ReserveICUBed(P1,ICU1)     9. ReserveERBed(P2,ER1)
4. TransferToICU(P1,ICU1)    10. TransferToERBed(P2,ER1)
5. StartMonitoring(P1,ICU1)  11. StartMonitoring(P2,ER1)
6. Reevaluate(P1,D1)         12. Reevaluate(P2,D2)
```

The transfer can only happen after the reservation and the evaluation; P2, who
does not require urgent evaluation, gets a normal `Evaluation`.

### 7.3 Validation

`planning/validator.py` simulates a plan from a state and stops at the first
action whose preconditions are not satisfied. The plan above is reported valid.
A wrong order such as `TransferToICU(P1,ICU1)` before `ReserveICUBed(P1,ICU1)` is
rejected with "step 1 ... missing BedReserved(P1,ICU1)", and assigning D1 to two
patients is rejected with "missing Available(D1)".

### 7.4 Search versus planning

| | Search (Block 4) | Planning (Block 5) |
|---|---|---|
| Question | which configuration? | which ordered actions reach it? |
| Result | who receives which resource | a sequence of actions |
| Knows about | costs, priorities, constraints | preconditions and effects of actions |
| Example | "ICU1 and D1 for P1" | "assign D1, evaluate, reserve ICU1, transfer, monitor, re-evaluate" |

---

## 8. Block 6 – Integration and dynamic environment

**Question: can all the techniques cooperate to produce one agent that reasons, learns, decides, plans and adapts?**

### 8.1 Decision cycle

`agent/agent.py` (`EmergencyAgent.decide`) runs one full cycle, every stage being logged:

```
[INPUT]     current state summary
[ML] [DL]   predictions -> ML_Risk / DL_Risk facts in the KB
[REASONING] derived risks and requirements, with rule and substitution
[SEARCH]    UCS and A* statistics, selected allocation
[PLAN]      ordered actions and validation result
```

The agent then executes the plan step by step (`[ACT]`). Executing an assignment
updates the hospital state; the care already given (`Evaluated`, `InBed`,
`Monitored`, `Reevaluated`) is kept in the agent's memory (`progress`) so that a new
plan continues from where the previous one stopped.

### 8.2 Reacting to changes

`agent/replanning.py` handles each event that happens during execution:

1. the state is updated and the changed facts are logged (`[EVENT]`);
2. the learning models and the reasoning are run again on the new state;
3. the **remaining** plan is checked with the validator and the risk/requirement
   conclusions are compared with the previous ones (`[CHECK]`);
4. if the plan became obsolete or the requirements changed, the old plan is
   dropped and a new decision cycle starts (`[REPLAN]`); otherwise the agent continues.

### 8.3 Dynamic scenarios

All scenarios start from the statement example; the event happens after two
executed actions (`AssignDoctor(P1,D1)`, `UrgentEvaluation(P1,D1)`).

| Scenario | Detection | New decision |
|----------|-----------|--------------|
| ICU1 becomes unavailable | remaining plan obsolete: `ReserveICUBed(P1,ICU1)` misses `Available(ICU1)` | P1 gets ER1 (fallback), P2 gets D2 and ER2 |
| New critical patient P4 | requirements changed: `+CriticalRisk(P4)`, `+RequiresICU(P4)`, ... | P1 keeps D1 and gets ER1, P4 gets D2 and ICU1, P2 gets ER2 (no doctor left) |
| P2 deteriorates (3 measurements) | 1st: `+HighRisk(P2)`; 2nd: `DL_Risk(P2,Critical,0.93)` → `+CriticalRisk(P2)`, `+RequiresICU(P2)`; 3rd: nothing new | two replans, then the plan is kept; P2 gets ICU1, P1 gets ER1 |
| D1 leaves | remaining plan obsolete: `Reevaluate(P1,D1)` misses `DoctorAssigned(P1,D1)` | P1 gets D2 (already evaluated, so no new evaluation), P2 keeps only a bed |
| P1 deteriorates | requirements unchanged, plan still valid | the agent continues the original plan |

Two critical patients compete for one ICU bed in scenarios B and C: both
assignments have the same cost (one critical patient on an ER bed either way), so
the search tie-break decides. The decision is still consistent with the objectives.

The full logs of these runs are in `docs/demo/logs/`.

### 8.4 Web interface

To show the agent working without reading terminal logs, the project includes a
web interface built with Streamlit (`app.py`, started with `streamlit run app.py`).
It only **displays** what the agent computes: every number comes from the same
`EmergencyAgent`, which now keeps a structured report of each decision cycle
(evidence, conclusions, search results, allocation, plan and validation).

* **Sidebar**: choose the event that happens during execution and after how many
  actions it happens, optionally add a patient, then press *Run the agent*.
* **Summary**: decision cycles, replans, executed actions, patients still waiting.
  When the agent replans, a selector shows each decision cycle separately.
* **Six tabs**, one per stage of the agent: *Situation* (patients, resources,
  evolution of the vital signs), *Learning* (ML and DL predictions and whether they
  enter the knowledge base), *Reasoning* (every derived conclusion with its rule and
  substitution, plus a box to prove any query by resolution), *Search* (UCS and A*
  statistics, chosen allocation), *Plan* (ordered actions and validation) and
  *Execution* (timeline of actions, events, checks and replans).

![Web interface after the "ICU unavailable" scenario](images/interface-overview.png)

![Reasoning tab: each conclusion with its rule and substitution](images/interface-reasoning.png)

![Execution tab: the agent detects the obsolete plan and replans](images/interface-execution.png)

---

## 9. Complete end-to-end example

Statement example: P1 (72 y, chest pain, shortness of breath, low blood pressure,
SpO2 87%), P2 (45 y, moderate fever, stable), P3 (30 y, abdominal pain, stable);
two doctors (D1 Cardiology, D2 General), two ER beds, one ICU bed.

1. **Interface → state → facts**: `Patient(P1)`, `HasSymptom(P1,ChestPain)`,
   `LowBloodPressure(P1)`, `LowOxygen(P1)`, `Available(ICU1)`, ...
2. **Learning**: `ML_Risk(P1,Critical,0.9)`, `DL_Risk(P1,Critical,0.97)`,
   `ML_Risk(P2,Medium,0.91)`, `ML_Risk(P3,Low,0.83)`.
3. **Reasoning**: `CriticalRisk(P1)` (R3), `RequiresICU(P1)` (R14),
   `RequiresUrgentEvaluation(P1)`, `RequiresSpecialist(P1,Cardiology)`,
   `RequiresERBed(P2)`; resolution proves `RequiresICU(P1)` and fails on `RequiresICU(P3)`.
4. **Search**: A\* selects P1 → D1 + ICU1, P2 → D2 + ER1 (cost 14).
5. **Planning**: the 12-step plan of section 7.2, validated.
6. **Dynamic change**: ICU1 becomes unavailable after two actions → the validator
   detects the obsolete step → new cycle → P1 → ER1 → new valid plan → execution completes
   (12 actions, 2 decision cycles).

No component took the decision alone: the DL evidence made P1 critical, the rules
turned it into an ICU requirement, the search chose the configuration, the planner
ordered the actions, and the agent loop adapted when the ICU disappeared.

---

## 10. Testing

The project contains **121 automated tests** (`python -m pytest -q`, under a minute).
They use the examples of the statement as test cases.

| Test file | Tests | What is checked |
|-----------|------:|-----------------|
| `test_state.py` | 13 | state updates, immutability, assignments, errors |
| `test_facts.py` | 5 | facts of the statement, thresholds, fact differences |
| `test_interface.py` | 14 | JSON loading, validation, events, interactive entry |
| `test_unification.py` | 8 | parsing, unification example, failures, occurs check, renaming |
| `test_inference.py` | 10 | forward chaining, statement chain, ML/DL rules, proof trees |
| `test_resolution.py` | 7 | provable / not provable queries, variable answers, backtracking, depth limit |
| `test_learning.py` | 16 | datasets, ML quality, LSTM vs baseline, P1 predictions, bridge |
| `test_search.py` | 11 | requirements from the KB, goal test, no double assignment, UCS = A* cost, fallbacks |
| `test_planning.py` | 10 | preconditions/effects, plan order, validator, unreachable goals |
| `test_agent.py` | 10 | decision cycle, cycle reports, complete execution, each dynamic scenario |
| `test_main.py` | 9 | command line output, timed events, invalid inputs |
| `test_demo.py` | 4 | demonstration scenarios, pauses, saved logs |
| `test_app.py` | 4 | web interface: page load, complete run, replanning, invalid query |

---

## 11. Limitations and future work

* **Data**: synthetic only; the next step would be a public dataset (for example
  vital-sign time series) with real class imbalance.
* **Uncertainty**: probabilities are used with a fixed threshold; calibration and
  a probabilistic combination of ML and DL evidence would be more principled.
* **Logic**: Horn clauses only (no negation), and numeric comparisons are done
  before reasoning, in `facts.py`.
* **Search**: the state space grows exponentially with the number of needs; for
  large departments a greedy or local-search method could complement A\*.
* **Planning**: actions have no duration; time, nurses and equipment could be added
  to the planning model, as well as freeing resources when care is finished.
* **Agent**: events are applied at chosen steps of a simulation; a real system
  would receive them asynchronously.

## 12. Conclusion

We built one coherent agent in which knowledge representation, logical reasoning
(deduction, unification, resolution), machine learning, deep learning, search and
planning each have a precise role and exchange information through the knowledge
base and the state. The demonstrations show the full chain from patient
information to an executed action plan, and an agent that detects when its plan
becomes obsolete or when the situation of a patient changes, and then decides again.

## 13. Appendix – how to run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m pytest -q                                   # tests
python -m learning.train                              # model evaluation
python -m search.compare                              # UCS vs A*
python main.py scenarios/base.json --event scenarios/events/icu_unavailable.json
python demo.py --pause                                # presentation
streamlit run app.py                                  # web interface (http://localhost:8501)
```
