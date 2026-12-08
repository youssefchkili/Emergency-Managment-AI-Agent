# Emergency Management AI Agent

An integrated intelligent agent that supports decision-making in a **simulated** hospital
emergency department. It combines knowledge representation, logical reasoning
(deduction, unification, resolution), machine learning, deep learning, search,
planning and a dynamic agent loop.

**Group GL 4/1:** Youssef Chékili, Yasser Chouket, Firas Guizani, Youssef Gargouri,
Mohamed Dhia Selmi, Aziz Kchaou

> **Disclaimer:** this is an educational simulation and decision-support prototype
> (GL4 Artificial Intelligence project). It does **not** provide real medical
> diagnosis or treatment recommendations.

**Documents:** [project report](docs/report.md) ([PDF](docs/report.pdf)) ·
[slides](docs/slides/presentation.pptx) ·
[demonstration script](docs/demo/demo_script.md) ·
[saved demo logs](docs/demo/logs/)

To rebuild them after a change: `python docs/build_pdf.py` (needs `pip install -r docs/requirements-docs.txt`
and Chrome or Edge) and, in `docs/slides`, `npm install` then `npm run build` (needs Node.js).

## Web interface

```powershell
streamlit run app.py
```

Opens http://localhost:8501. Choose an event in the sidebar (or add a patient), press
**Run the agent**, then follow the decision in the tabs: *Situation*, *Learning*,
*Reasoning* (with a resolution query box), *Search*, *Plan* and *Execution*. When the
agent replans, a selector shows each decision cycle. The first run takes a few seconds
while the models are loaded.

## Demonstration

```powershell
python demo.py                          # complete scenario + 4 dynamic scenarios
python demo.py -s icu --pause           # one scenario, pausing at each decision and event
python demo.py --logs docs/demo/logs    # also save one log file per scenario
```

Scenarios: `complete`, `icu`, `new-patient`, `deterioration`, `doctor`.

## Installation (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
# Complete scenario: patient information -> predictions -> reasoning -> allocation -> plan -> execution
python main.py scenarios/base.json

# Dynamic scenario: the ICU bed becomes unavailable after 2 executed actions
python main.py scenarios/base.json --event scenarios/events/icu_unavailable.json

# Choose when an event happens with FILE@STEP (after STEP executed actions)
python main.py scenarios/base.json --event scenarios/events/new_critical_patient.json@3

# Enter a new patient interactively before the agent starts
python main.py scenarios/base.json --add-patient

# Prove your own queries by resolution (variables are lowercase)
python main.py scenarios/base.json --query "RequiresICU(P1)" --query "RequiresSpecialist(P1,s)"
```

### How the agent works

Each decision cycle makes every technique cooperate; none decides alone:

```
INPUT (state) -> ML / DL (ML_Risk, DL_Risk facts) -> KB + REASONING (risks, requirements)
      -> SEARCH (A*: which doctor and bed for whom) -> PLAN (ordered STRIPS actions) -> ACT
```

During execution, each event updates the state; the agent re-runs learning and
reasoning, checks the remaining plan with the validator and compares the
requirements. If the plan became obsolete or the requirements changed, it
starts a new decision cycle (`[REPLAN]`); otherwise it continues.

Train the learning models and print their evaluation (models are also trained
automatically the first time they are needed):

```powershell
python -m learning.train
```

Compare UCS and A* on a larger synthetic allocation problem:

```powershell
python -m search.compare
```

On that problem A* expands about 4 times fewer states than UCS for the same
optimal cost; because the heuristic is recomputed in Python for every state,
the wall-clock time can still be similar.

The output of `main.py` shows, in order: objectives, environment facts,
knowledge-base rules, a unification example, the agent's first decision cycle
(each line tagged `[INPUT] [ML] [DL] [REASONING] [SEARCH] [PLAN]`), the
resolution proofs on the agent's knowledge base, then the execution
(`[ACT] [EVENT] [CHECK] [REPLAN] [DONE]`).

Available events in `scenarios/events/`:

| Event | What happens | Agent reaction |
|-------|--------------|----------------|
| `icu_unavailable` | ICU1 goes out of service | remaining plan obsolete -> P1 gets an ER bed |
| `new_critical_patient` | critical P4 arrives | requirements changed -> new allocation for both critical patients (one ICU bed) |
| `p2_deteriorates` | three worse measurements for P2 | ML/DL re-run, P2 becomes critical -> replan |
| `doctor_unavailable` | D1 leaves | P1 loses its doctor -> replan with D2 |
| `p1_deteriorates` | worse measurements for P1 | P1 already critical -> plan kept |

## Tests

```powershell
python -m pytest -q
```

## Project structure

| Path | Role |
|------|------|
| `environment/entities.py` | Patients, doctors, nurses, beds, equipment (immutable dataclasses) |
| `environment/state.py` | `HospitalState`: the environment at one moment; every update returns a new state |
| `environment/facts.py` | Converts the state into predicates such as `HasSymptom(P1,ChestPain)` |
| `environment/interface.py` | JSON scenarios/events and interactive patient entry, with validation |
| `environment/objectives.py` | Objectives of the agent (used by Search and Planning) |
| `logic/terms.py` | Atoms, variables (lowercase) and Horn rules, with a text parser |
| `logic/unification.py` | Unification with occurs check, substitution, renaming of variables |
| `logic/knowledge_base.py` | Immutable knowledge base built from the environment state |
| `logic/rules.py` | Domain rules (risk, ICU, specialist, beds, ML/DL evidence) |
| `logic/inference.py` | Forward chaining (deduction) with inference trace and proof trees |
| `logic/resolution.py` | Resolution refutation (SLD) with step-by-step trace |
| `learning/data_generation.py` | Synthetic tabular and time-series datasets (fixed seed), saved in `data/` |
| `learning/ml_model.py` | Decision Tree, Random Forest, Logistic Regression, k-NN on current vitals; best kept |
| `learning/dl_model.py` | LSTM on the last 5 measurements, compared with a last-step baseline |
| `learning/bridge.py` | Predictions -> `ML_Risk` / `DL_Risk` facts (confidence >= 0.6) in the KB |
| `learning/train.py` | Generates data, trains and evaluates both models |
| `search/problem.py` | Allocation problem: needs from the KB, states, actions, goal test, cost, heuristic |
| `search/best_first.py` | Generic best-first search with statistics |
| `search/ucs.py`, `search/astar.py` | Uniform Cost Search (f = g) and A* (f = g + h) |
| `search/compare.py` | Comparison table (time, expanded states, cost) |
| `planning/actions.py` | STRIPS actions (preconditions, add, delete) and the initial planning state |
| `planning/planner.py` | Goals from the allocation; BFS forward planning, most urgent patient first |
| `planning/validator.py` | Simulates a plan and reports the first unsatisfied precondition |
| `agent/agent.py` | `EmergencyAgent`: decision cycle (learn, reason, search, plan) and step-by-step execution |
| `agent/replanning.py` | Event handling, plan invalidation checks, replanning and the execution loop |
| `scenarios/` | Example scenario from the project statement and dynamic events |
| `main.py` | Command-line entry point |
| `app.py` | Web interface (Streamlit): run the agent and follow every step in the browser |
| `demo.py` | Demonstration of the five scenarios (pause mode, log saving) |
| `docs/` | Project report, demonstration script and saved logs |

## Project blocks

| Block | Topic | Status |
|-------|-------|--------|
| 1 | Agent, environment and knowledge representation | done |
| 2 | Logical reasoning, deduction, unification, resolution | done |
| 3 | Machine learning and deep learning | done |
| 4 | Search and resource allocation | done |
| 5 | Planning | done |
| 6 | Integration and dynamic agent | done |
