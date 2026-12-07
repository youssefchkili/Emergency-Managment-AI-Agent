# Emergency Management AI Agent

An integrated intelligent agent that supports decision-making in a **simulated** hospital
emergency department. It combines knowledge representation, logical reasoning
(deduction, unification, resolution), machine learning, deep learning, search,
planning and a dynamic agent loop.

> **Disclaimer:** this is an educational simulation and decision-support prototype
> (GL4 Artificial Intelligence project). It does **not** provide real medical
> diagnosis or treatment recommendations.

## Installation (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
# Show the environment and its symbolic facts
python main.py scenarios/base.json

# Apply one or more events and see which facts change
python main.py scenarios/base.json --event scenarios/events/icu_unavailable.json --event scenarios/events/p1_deteriorates.json

# Enter a new patient interactively
python main.py scenarios/base.json --add-patient

# Prove your own queries by resolution (variables are lowercase)
python main.py scenarios/base.json --query "RequiresICU(P1)" --query "RequiresSpecialist(P1,s)"
```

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

The output of `main.py` shows, in order: objectives, environment facts, knowledge-base rules,
a unification example, the ML/DL predictions inserted as `ML_Risk` / `DL_Risk`
facts, every conclusion derived by forward chaining (rule +
substitution + premises), the resolution trace of each query, and the resource
allocation found by Search (UCS vs A* table, then the selected allocation), and
the ordered action plan produced by Planning with its validation. After each
event, the facts and the conclusions that changed are printed.

Available events in `scenarios/events/`: `icu_unavailable`, `new_critical_patient`,
`p1_deteriorates`, `doctor_unavailable`.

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
| `environment/objectives.py` | Objectives of the agent (used later by Search and Planning) |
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
| `scenarios/` | Example scenario from the project statement and dynamic events |
| `main.py` | Command-line entry point |

## Project blocks

| Block | Topic | Status |
|-------|-------|--------|
| 1 | Agent, environment and knowledge representation | done |
| 2 | Logical reasoning, deduction, unification, resolution | done |
| 3 | Machine learning and deep learning | done |
| 4 | Search and resource allocation | done |
| 5 | Planning | done |
| 6 | Integration and dynamic agent | todo |
