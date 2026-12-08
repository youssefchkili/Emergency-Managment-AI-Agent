"""Web interface of the emergency agent.

Run with:  streamlit run app.py

Choose an event in the sidebar, press "Run the agent", then follow each step of
the decision in the tabs: situation, learning, reasoning, search, plan, execution.
Educational simulation only - no real medical diagnosis or treatment advice.
"""
from pathlib import Path

import streamlit as st

from agent.agent import CycleReport, EmergencyAgent
from agent.replanning import run
from environment.entities import Bed, Doctor
from environment.facts import fact_to_str, state_to_facts
from environment.interface import load_events, load_scenario, patient_from_dict
from environment.state import HospitalState
from learning.bridge import CONFIDENCE_THRESHOLD, add_evidence
from logic.knowledge_base import KnowledgeBase
from logic.resolution import prove
from logic.terms import parse_atom
from logic.unification import substitution_to_str

ROOT = Path(__file__).resolve().parent
BASE_SCENARIO = ROOT / "scenarios" / "base.json"
EVENTS_DIR = ROOT / "scenarios" / "events"
EVENTS = {
    "No event": None,
    "The ICU bed becomes unavailable": "icu_unavailable.json",
    "A critical patient arrives (P4)": "new_critical_patient.json",
    "Patient P2 deteriorates": "p2_deteriorates.json",
    "Cardiologist D1 leaves": "doctor_unavailable.json",
    "Patient P1 deteriorates": "p1_deteriorates.json",
}
SYMPTOMS = ["ChestPain", "ShortnessOfBreath", "Fever", "AbdominalPain"]
TIMELINE_TAGS = {"[ACT]": "gray", "[EVENT]": "red", "[CHECK]": "orange", "[REPLAN]": "blue", "[DONE]": "green"}


# ------------------------------------------------------------------ running the agent
def run_agent(event_file: str | None, event_step: int, extra_patient: dict | None) -> EmergencyAgent:
    """Build the initial state, run the agent with the chosen event, return it."""
    state = load_scenario(BASE_SCENARIO)
    if extra_patient:
        state = state.add_patient(patient_from_dict(extra_patient))
    agent = EmergencyAgent(state, output=lambda _line: None)
    events = {event_step: load_events(EVENTS_DIR / event_file)} if event_file else {}
    run(agent, events)
    return agent


def sidebar() -> tuple[str | None, int, dict | None, bool]:
    """Scenario controls; return (event file, event step, extra patient, run clicked)."""
    st.sidebar.header("Scenario")
    st.sidebar.caption("Start: the example of the project statement - 3 patients, "
                       "2 doctors, 2 emergency beds, 1 ICU bed.")
    label = st.sidebar.selectbox("Event during execution", list(EVENTS))
    step = st.sidebar.slider("The event happens after this many actions", 0, 12, 2,
                             disabled=EVENTS[label] is None)
    patient = None
    with st.sidebar.expander("Add a patient (optional)"):
        if st.checkbox("Add this patient before the agent starts"):
            patient = {
                "id": st.text_input("Id", "P5"),
                "age": st.number_input("Age", 0, 120, 68),
                "symptoms": st.multiselect("Symptoms", SYMPTOMS, ["ChestPain"]),
                "vitals": {
                    "heart_rate": st.number_input("Heart rate (bpm)", 20, 250, 120),
                    "systolic_bp": st.number_input("Systolic BP (mmHg)", 40, 250, 85),
                    "spo2": st.number_input("SpO2 (%)", 50, 100, 90),
                    "temperature": st.number_input("Temperature (C)", 30.0, 45.0, 39.0, step=0.1),
                    "respiratory_rate": st.number_input("Respiratory rate (/min)", 4, 60, 24),
                },
            }
    clicked = st.sidebar.button("Run the agent", type="primary", width="stretch")
    return EVENTS[label], step, patient, clicked


# ------------------------------------------------------------------ tabs
def show_situation(state: HospitalState) -> None:
    st.subheader("Patients")
    st.dataframe([{
        "Patient": p.id, "Age": p.age, "Heart rate": p.vitals.heart_rate, "Blood pressure": p.vitals.systolic_bp,
        "SpO2 %": p.vitals.spo2, "Temperature": p.vitals.temperature, "Resp. rate": p.vitals.respiratory_rate,
        "Symptoms": ", ".join(p.symptoms), "Status": p.status.replace("_", " "), "Measurements": len(p.history),
    } for p in state.patients], hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Resources")
        st.dataframe([{"Resource": r.id, "Kind": type(r).__name__,
                       "Detail": getattr(r, "specialty", getattr(r, "type", getattr(r, "kind", ""))),
                       "Available": "yes" if r.available else "no"} for r in state.all_resources()],
                     hide_index=True, width="stretch")
    with right:
        st.subheader("Evolution of the vital signs")
        with_history = [p for p in state.patients if len(p.history) > 1]
        if with_history:
            chosen = st.selectbox("Patient", [p.id for p in with_history])
            history = next(p for p in with_history if p.id == chosen).history
            st.line_chart({"Heart rate": [v.heart_rate for v in history],
                           "Blood pressure": [v.systolic_bp for v in history],
                           "SpO2": [v.spo2 for v in history]})
    with st.expander("Symbolic facts given to the agent"):
        st.code("\n".join(fact_to_str(f) for f in state_to_facts(state)), language=None)


def show_learning(report: CycleReport) -> None:
    st.markdown("The **ML model** reads the current measurements; the **LSTM** reads the evolution "
                f"of the last measurements (needs at least 3). Predictions with probability ≥ "
                f"{CONFIDENCE_THRESHOLD} become facts of the knowledge base.")
    st.dataframe([{
        "Patient": e.patient_id, "Model": "ML - current vitals" if e.source == "ML" else "DL - evolution",
        "Predicted risk": e.level, "Probability": e.probability,
        "Fact": fact_to_str(e.fact), "In the knowledge base": "yes" if e.is_confident else "no (low confidence)",
    } for e in report.evidence], hide_index=True, width="stretch")


def show_reasoning(report: CycleReport) -> None:
    st.markdown("Every conclusion is **derived** by forward chaining (rule + unification), never typed by hand.")
    st.dataframe([{
        "Conclusion": fact_to_str(d.fact), "Rule": d.rule.name, "Substitution": substitution_to_str(d.substitution),
        "From": ", ".join(fact_to_str(p) for p in d.premises),
    } for d in report.conclusions.derivations], hide_index=True, width="stretch")

    st.subheader("Resolution")
    query = st.text_input("Query to prove (variables are lowercase)", "RequiresICU(P1)",
                          key=f"query-{report.number}")
    try:
        kb = add_evidence(KnowledgeBase.from_state(report.state), list(report.evidence))
        result = prove(kb, parse_atom(query))
    except ValueError as error:
        st.error(str(error))
        return
    (st.success if result.proved else st.warning)(result.trace()[-1])
    st.code("\n".join(result.trace()), language=None)


def show_search(report: CycleReport) -> None:
    ucs, astar = report.ucs, report.astar
    cols = st.columns(4)
    cols[0].metric("UCS - states expanded", ucs.expanded)
    cols[1].metric("A* - states expanded", astar.expanded)
    cols[2].metric("Optimal cost", astar.cost if astar.found else "none")
    cols[3].metric("A* time", f"{astar.seconds * 1000:.1f} ms")
    if not astar.found:
        st.error("No valid allocation: a critical patient cannot receive a doctor and a bed.")
        return
    rows = []
    for need in report.problem.needs:
        chosen = report.allocation.get(need.patient_id, {})
        wanted = [f"doctor ({need.specialty or 'any'})" if need.doctor else "", f"{need.bed} bed" if need.bed else ""]
        rows.append({"Patient": need.patient_id, "Risk": need.risk, "Needs": ", ".join(w for w in wanted if w),
                     "Doctor": chosen.get("doctor", "-") or "none free", "Bed": chosen.get("bed", "-") or "none free"})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Resources already held by a patient count as satisfied and are not searched again.")


def show_plan(report: CycleReport) -> None:
    if report.plan:
        st.dataframe([{"Step": i, "Action": str(a)} for i, a in enumerate(report.plan, start=1)],
                     hide_index=True, width="stretch")
    else:
        st.info("Nothing to do in this cycle.")
    for patient in report.unreachable:
        st.warning(f"No valid plan for {patient}.")
    (st.success if "is valid" in report.validation else st.error)(report.validation)


def show_execution(agent: EmergencyAgent) -> None:
    for line in agent.journal:
        tag = line.split(" ", 1)[0]
        if tag in TIMELINE_TAGS and not line.startswith(("[EVENT] +", "[EVENT] -")):
            st.markdown(f":{TIMELINE_TAGS[tag]}[**{tag[1:-1]}**]  `{line.split(' ', 1)[1]}`")
    st.subheader("Final assignments")
    st.dataframe([{"Patient": p.id, "Resources": ", ".join(agent.state.resources_of(p.id)) or "waiting"}
                  for p in agent.state.patients], hide_index=True, width="stretch")
    with st.expander("Full trace of the agent"):
        st.code("\n".join(agent.journal), language=None)


# ------------------------------------------------------------------ page
def main() -> None:
    st.set_page_config(page_title="Emergency Agent", layout="wide")
    st.title("Emergency Agent")
    st.caption("Group GL 4/1 · GL4 Artificial Intelligence · INSAT 2026 — "
               "educational simulation, no real medical diagnosis or treatment advice.")

    event_file, event_step, patient, clicked = sidebar()
    if clicked:
        try:
            with st.spinner("The agent is learning, reasoning, searching and planning..."):
                st.session_state["agent"] = run_agent(event_file, event_step, patient)
        except (ValueError, KeyError) as error:
            st.error(f"Invalid input: {error}")
    agent = st.session_state.get("agent")
    if agent is None:
        st.info("Choose an event in the sidebar, then press **Run the agent**.")
        show_situation(load_scenario(BASE_SCENARIO))
        return

    cols = st.columns(4)
    cols[0].metric("Decision cycles", agent.cycles)
    cols[1].metric("Replans", agent.cycles - 1)
    cols[2].metric("Actions executed", len(agent.executed))
    cols[3].metric("Patients still waiting", sum(1 for p in agent.state.patients if not agent.state.resources_of(p.id)))

    labels = [f"Cycle {r.number}" + (" (initial decision)" if r.number == 1 else " (after a change)")
              for r in agent.reports]
    index = labels.index(st.radio("Decision cycle", labels, horizontal=True)) if len(labels) > 1 else 0
    report = agent.reports[index]

    tabs = st.tabs(["1 · Situation", "2 · Learning", "3 · Reasoning", "4 · Search", "5 · Plan", "6 · Execution"])
    with tabs[0]:
        show_situation(report.state)
    with tabs[1]:
        show_learning(report)
    with tabs[2]:
        show_reasoning(report)
    with tabs[3]:
        show_search(report)
    with tabs[4]:
        show_plan(report)
    with tabs[5]:
        show_execution(agent)


main()
