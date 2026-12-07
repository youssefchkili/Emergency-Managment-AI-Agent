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
```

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
| `scenarios/` | Example scenario from the project statement and dynamic events |
| `main.py` | Command-line entry point |

## Project blocks

| Block | Topic | Status |
|-------|-------|--------|
| 1 | Agent, environment and knowledge representation | done |
| 2 | Logical reasoning, deduction, unification, resolution | todo |
| 3 | Machine learning and deep learning | todo |
| 4 | Search and resource allocation | todo |
| 5 | Planning | todo |
| 6 | Integration and dynamic agent | todo |
