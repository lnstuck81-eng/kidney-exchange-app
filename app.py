from dataclasses import dataclass
from random import Random

import numpy as np
import streamlit as st
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


SEED = 2026
PAIR_COUNT = 202
MAX_DONORS = 6
BASELINE_CHAIN_LIMIT = 2
CYCLE_LIMIT = 3

BLOOD_TYPES = ("O", "A", "B", "AB")
BLOOD_WEIGHTS = (0.45, 0.40, 0.11, 0.04)
COMPATIBLE_RECIPIENTS = {
    "O": {"O", "A", "B", "AB"},
    "A": {"A", "AB"},
    "B": {"B", "AB"},
    "AB": {"AB"},
}


@dataclass(frozen=True)
class Pair:
    patient_blood: str
    donor_blood: str
    highly_sensitized: bool


@dataclass(frozen=True)
class Exchange:
    patients: tuple[int, ...]
    altruist: int | None = None


def generate_pool():
    rng = Random(SEED)

    def blood_type():
        return rng.choices(BLOOD_TYPES, weights=BLOOD_WEIGHTS, k=1)[0]

    pairs = []
    while len(pairs) < PAIR_COUNT:
        patient, donor = blood_type(), blood_type()
        highly_sensitized = rng.random() < 0.25
        crossmatch_probability = 0.25 if highly_sensitized else 0.85
        compatible_with_own_donor = (
            patient in COMPATIBLE_RECIPIENTS[donor]
            and rng.random() < crossmatch_probability
        )
        if not compatible_with_own_donor:
            pairs.append(Pair(patient, donor, highly_sensitized))

    def eligible_patients(donor_blood, own_patient=None):
        matches = []
        for index, pair in enumerate(pairs):
            if index == own_patient:
                continue
            if pair.patient_blood in COMPATIBLE_RECIPIENTS[donor_blood]:
                # Toy probabilities keep the compatibility network small enough to enumerate.
                probability = 0.015 if pair.highly_sensitized else 0.055
                if rng.random() < probability:
                    matches.append(index)
        return tuple(matches)

    pair_edges = tuple(
        eligible_patients(pair.donor_blood, index)
        for index, pair in enumerate(pairs)
    )
    altruist_edges = tuple(
        eligible_patients(blood_type()) for _ in range(MAX_DONORS)
    )
    return tuple(pairs), pair_edges, altruist_edges


def enumerate_exchanges(pair_edges, altruist_edges, chain_limit):
    exchanges = []

    def add_cycles(path):
        start = path[0]
        for recipient in pair_edges[path[-1]]:
            if recipient == start and len(path) >= 2:
                exchanges.append(Exchange(path))
            elif len(path) < CYCLE_LIMIT and recipient > start and recipient not in path:
                # Start at the lowest pair ID to avoid duplicate cycle rotations.
                add_cycles((*path, recipient))

    def add_chains(altruist, path):
        exchanges.append(Exchange(path, altruist))
        if len(path) < chain_limit:
            for recipient in pair_edges[path[-1]]:
                if recipient not in path:
                    add_chains(altruist, (*path, recipient))

    for start in range(len(pair_edges)):
        add_cycles((start,))

    for altruist, recipients in enumerate(altruist_edges):
        for recipient in recipients:
            add_chains(altruist, (recipient,))

    return exchanges


def optimize(pair_edges, altruist_edges, chain_limit, sensitized):
    exchanges = enumerate_exchanges(pair_edges, altruist_edges, chain_limit)
    if not exchanges:
        return []

    pair_count = len(pair_edges)
    rows, columns, scores = [], [], []
    for column, exchange in enumerate(exchanges):
        participants = list(exchange.patients)
        if exchange.altruist is not None:
            participants.append(pair_count + exchange.altruist)
        rows.extend(participants)
        columns.extend([column] * len(participants))

        # One extra transplant outweighs every possible sensitization tie-break.
        high_count = sum(sensitized[patient] for patient in exchange.patients)
        scores.append((pair_count + 1) * len(exchange.patients) + high_count)

    incidence = coo_matrix(
        (np.ones(len(rows)), (rows, columns)),
        shape=(pair_count + len(altruist_edges), len(exchanges)),
    ).tocsc()

    result = milp(
        c=-np.array(scores, dtype=float),
        integrality=np.ones(len(exchanges)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(incidence, 0, 1),
        options={"time_limit": 15.0, "mip_rel_gap": 0.0},
    )
    if result.status != 0 or result.x is None:
        raise RuntimeError("The solver did not confirm an optimum. Try fewer donors or a shorter chain.")
    return [exchange for exchange, value in zip(exchanges, result.x) if value > 0.5]


def transplant_count(exchanges):
    return sum(len(exchange.patients) for exchange in exchanges)


def exchange_rows(exchanges, pairs):
    rows = []
    for exchange in exchanges:
        pair_labels = [f"Pair {i + 1}" for i in exchange.patients]
        if exchange.altruist is None:
            sequence = [*pair_labels, pair_labels[0]]
            kind = "Cycle"
        else:
            sequence = [f"Donor {exchange.altruist + 1}", *pair_labels]
            kind = "Chain"
        rows.append({
            "Exchange": kind,
            "Donation sequence": " → ".join(sequence),
            "Transplants": len(exchange.patients),
            "Highly sensitized matched": sum(
                pairs[i].highly_sensitized for i in exchange.patients
            ),
        })
    return rows


@st.cache_data
def compare_policies(donor_count, chain_limit):
    pairs, edges, donors = generate_pool()
    donors = donors[:donor_count]
    sensitized = tuple(pair.highly_sensitized for pair in pairs)
    baseline = optimize(edges, donors, BASELINE_CHAIN_LIMIT, sensitized)
    proposed = optimize(edges, donors, chain_limit, sensitized)
    return pairs, baseline, proposed


st.set_page_config(page_title="Kidney Exchange Explorer", layout="wide")
st.title("Kidney Exchange Explorer")
st.write("Compare short simultaneous exchanges with longer donor chains in a synthetic kidney exchange pool.")

with st.sidebar:
    st.header("Scenario")
    donor_count = st.slider("Altruistic donors", 0, MAX_DONORS, 3)
    chain_limit = st.slider("Maximum chain length", BASELINE_CHAIN_LIMIT, 5, 4)
    st.caption(f"{PAIR_COUNT} incompatible pairs · Random seed {SEED}")

results, check, model = st.tabs(["Policy comparison", "Hand-check", "Model and data"])

with results:
    st.caption(
        "Both policies use the same pool and allow cycles of up to three pairs. "
        "The short-chain baseline serves at most two patients per chain within the pool."
    )
    try:
        pairs, baseline, proposed = compare_policies(donor_count, chain_limit)
    except RuntimeError as error:
        st.error(str(error))
    else:
        before_rows = exchange_rows(baseline, pairs)
        after_rows = exchange_rows(proposed, pairs)
        before_total, after_total = transplant_count(baseline), transplant_count(proposed)
        before_high = sum(row["Highly sensitized matched"] for row in before_rows)
        after_high = sum(row["Highly sensitized matched"] for row in after_rows)

        first, second, third = st.columns(3)
        first.metric("Baseline transplants", before_total)
        second.metric("Scenario transplants", after_total, delta=after_total - before_total)
        third.metric("Highly sensitized patients matched", after_high, delta=after_high - before_high)
        st.caption(f"Baseline matched {before_high} highly sensitized patients.")

        for heading, rows in (("Scenario exchanges", after_rows), ("Baseline exchanges", before_rows)):
            with st.expander(heading, expanded=(heading == "Scenario exchanges")):
                if rows:
                    st.dataframe(rows, hide_index=True)
                else:
                    st.write("The solver selected no exchanges for this policy.")

with check:
    st.subheader("One altruistic donor and three pairs")
    st.write("The only compatible donations are Donor → Pair A → Pair B → Pair C.")
    st.write(
        "By hand, the first two links are feasible with a chain cap of two. "
        "At a cap of three, all three patients can receive a kidney."
    )
    toy_edges = ((1,), (2,), ())
    toy_donors = ((0,),)
    rows = []
    for cap, expected in ((2, 2), (3, 3)):
        actual = transplant_count(optimize(toy_edges, toy_donors, cap, (False,) * 3))
        rows.append({
            "Chain cap": cap,
            "By hand": expected,
            "Solver": actual,
            "Result": "Pass" if expected == actual else "Fail",
        })
    st.dataframe(rows, hide_index=True)

with model:
    st.subheader("Integer programming model")
    st.write(
        "Each variable is 1 if the solver selects a feasible cycle or chain and 0 otherwise. "
        "The solver maximizes transplants and breaks ties by matching more highly sensitized patients. "
        "Each pair can participate once, and each altruistic donor can start one chain."
    )
    st.subheader("Synthetic data and simplifications")
    st.write(
        "The default pool size of 202 pairs and three altruistic donors comes from "
        "one instance in Table 1 of Anderson et al. (2015). Blood-type shares, "
        "sensitization probabilities, and crossmatch probabilities are prototype assumptions. "
        "The model uses one snapshot and omits scheduling, donor withdrawal, and final "
        "donations to patients outside the pool."
    )
    st.markdown(
        "[Anderson et al. (2015), Kidney Exchange and the Alliance for Paired Donation]"
        "(https://doi.org/10.1287/inte.2014.0766)"
    )
