import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Tied Column Designer", layout="wide")

# -------------------------------------------------
# Material / bar database
# -------------------------------------------------
BAR_DATA = {
    "#3": {"db": 0.375, "A": 0.11},
    "#4": {"db": 0.500, "A": 0.20},
    "#5": {"db": 0.625, "A": 0.31},
    "#6": {"db": 0.750, "A": 0.44},
    "#7": {"db": 0.875, "A": 0.60},
    "#8": {"db": 1.000, "A": 0.79},
    "#9": {"db": 1.128, "A": 1.00},
    "#10": {"db": 1.270, "A": 1.27},
    "#11": {"db": 1.410, "A": 1.56},
}

ES = 29000.0  # ksi

# -------------------------------------------------
# Basic helpers
# -------------------------------------------------
def beta1(fc_psi: float) -> float:
    fc_ksi = fc_psi / 1000.0
    if fc_ksi <= 4.0:
        return 0.85
    elif fc_ksi >= 8.0:
        return 0.65
    else:
        return 0.85 - 0.05 * (fc_ksi - 4.0)

def steel_stress(eps: float, fy_ksi: float) -> float:
    fs = ES * eps
    fs = max(min(fs, fy_ksi), -fy_ksi)
    return fs

def phi_tied_column(eps_t: float) -> float:
    # tied column flexure-compression phi transition
    if eps_t <= 0.002:
        return 0.65
    elif eps_t >= 0.005:
        return 0.90
    else:
        return 0.65 + (eps_t - 0.002) * (0.25 / 0.003)

def min_tie_size(long_bar_label: str) -> str:
    # simple ACI-style rule of thumb
    if long_bar_label == "#14" or long_bar_label == "#18":
        return "#5"
    if long_bar_label == "#11":
        return "#4"
    return "#3"

def tie_spacing_max(db_long: float, db_tie: float, b: float) -> float:
    return min(16 * db_long, 48 * db_tie, b)

def compression_splice_length(db_long: float, fc_psi: float = 4000, fy_psi: float = 60000) -> float:
    # practical conservative approximation for Grade-60, normal-weight column bars
    # aligns well with ~19db for fc'=4 ksi
    val1 = 0.02 * fy_psi / math.sqrt(fc_psi) * db_long
    val2 = 0.0003 * fy_psi * db_long
    return max(val1, val2, 8.0)

# -------------------------------------------------
# Bar placement
# -------------------------------------------------
def bar_coordinates_square(b: float, cover: float, tie_db: float, bar_db: float, n_bars: int, faces: str):
    """
    Returns list of (x, y) coordinates in inches, measured from lower-left corner.
    Supports:
      faces = "two"  -> 4, 6, 8 bars
      faces = "four" -> 4, 8, 12, 16 bars
    """
    c = cover + tie_db + 0.5 * bar_db
    if c >= b / 2:
        return []

    if faces == "two":
        if n_bars not in [4, 6, 8]:
            return []
        per_face = n_bars // 2
        xs = np.linspace(c, b - c, per_face)
        y_bot = c
        y_top = b - c
        coords = [(x, y_bot) for x in xs] + [(x, y_top) for x in xs]
        return coords

    if faces == "four":
        if n_bars == 4:
            return [(c, c), (b - c, c), (b - c, b - c), (c, b - c)]

        if n_bars == 8:
            mid = b / 2
            return [
                (c, c), (mid, c), (b - c, c),
                (b - c, mid),
                (b - c, b - c), (mid, b - c), (c, b - c),
                (c, mid),
            ]

        if n_bars == 12:
            x1 = c + (b - 2 * c) / 3
            x2 = c + 2 * (b - 2 * c) / 3
            return [
                (c, c), (x1, c), (x2, c), (b - c, c),
                (b - c, x1), (b - c, x2),
                (b - c, b - c), (x2, b - c), (x1, b - c), (c, b - c),
                (c, x2), (c, x1),
            ]

        if n_bars == 16:
            vals = [c, c + (b - 2 * c) / 3, c + 2 * (b - 2 * c) / 3, b - c]
            coords = []
            coords += [(x, c) for x in vals]
            coords += [(b - c, y) for y in vals[1:]]
            coords += [(x, b - c) for x in vals[-2::-1]]
            coords += [(c, y) for y in vals[-2:0:-1]]
            return coords

    return []

# -------------------------------------------------
# Interaction calculation
# -------------------------------------------------
def interaction_diagram_square(
    b: float,
    fc_psi: float,
    fy_psi: float,
    bar_label: str,
    n_bars: int,
    faces: str,
    cover: float,
    tie_bar_label: str,
):
    fc = fc_psi / 1000.0  # ksi
    fy = fy_psi / 1000.0  # ksi
    db = BAR_DATA[bar_label]["db"]
    Ab = BAR_DATA[bar_label]["A"]
    tie_db = BAR_DATA[tie_bar_label]["db"]
    beta = beta1(fc_psi)

    coords = bar_coordinates_square(b, cover, tie_db, db, n_bars, faces)
    if not coords:
        return None, None

    ys_from_top = [b - y for (x, y) in coords]  # convert to distance from top
    Ast = n_bars * Ab

    rows = []
    c_values = np.concatenate([np.linspace(0.1, 2.0, 40), np.linspace(2.1, 60.0, 400)])

    for c in c_values:
        a = min(beta * c, b)

        Cc = 0.85 * fc * b * a
        y_cc = a / 2.0

        Pn = Cc
        Mn = Cc * (b / 2.0 - y_cc)

        eps_t_max = 0.0

        for y in ys_from_top:
            eps = 0.003 * (1.0 - y / c)  # compression positive
            fs = steel_stress(eps, fy)

            if y <= a:
                Fs = (fs - 0.85 * fc) * Ab
            else:
                Fs = fs * Ab

            Pn += Fs
            Mn += Fs * (b / 2.0 - y)

            eps_t = max(0.0, -eps)
            eps_t_max = max(eps_t_max, eps_t)

        phi = phi_tied_column(eps_t_max)

        rows.append({
            "c": c,
            "Pn_kip": Pn,
            "Mn_kipin": abs(Mn),
            "phi": phi,
            "phiPn_kip": phi * Pn,
            "phiMn_kipft": phi * abs(Mn) / 12.0,
            "eps_t": eps_t_max,
            "Ast_in2": Ast,
        })

    df = pd.DataFrame(rows)
    return df, coords

# -------------------------------------------------
# Fit / practicality checks
# -------------------------------------------------
def steel_ratio_ok(Ast: float, b: float) -> bool:
    rho = Ast / (b * b)
    return 0.01 <= rho <= 0.08

def find_designs(Pu, Mu, fc_psi, fy_psi, faces, sizes, bar_labels, cover):
    results = []

    for b in sizes:
        for bar_label in bar_labels:
            db = BAR_DATA[bar_label]["db"]

            if faces == "two":
                n_options = [4, 6, 8]
            else:
                n_options = [4, 8, 12, 16]

            tie_label = min_tie_size(bar_label)

            for n_bars in n_options:
                df, coords = interaction_diagram_square(
                    b=b,
                    fc_psi=fc_psi,
                    fy_psi=fy_psi,
                    bar_label=bar_label,
                    n_bars=n_bars,
                    faces=faces,
                    cover=cover,
                    tie_bar_label=tie_label,
                )

                if df is None:
                    continue

                Ast = n_bars * BAR_DATA[bar_label]["A"]
                if not steel_ratio_ok(Ast, b):
                    continue

                ok = df[(df["phiPn_kip"] >= Pu) & (df["phiMn_kipft"] >= Mu)]
                if ok.empty:
                    continue

                tie_db = BAR_DATA[tie_label]["db"]
                smax = tie_spacing_max(db, tie_db, b)
                splice = compression_splice_length(db, fc_psi, fy_psi)

                rho = Ast / (b * b)
                extra_ties = False
                if faces == "two" and n_bars >= 6:
                    extra_ties = True
                if faces == "four" and n_bars >= 8:
                    extra_ties = True

                # pick the point closest to demand
                ok = ok.copy()
                ok["margin"] = (ok["phiPn_kip"] - Pu) + (ok["phiMn_kipft"] - Mu)
                best_pt = ok.sort_values("margin").iloc[0]

                results.append({
                    "b_in": b,
                    "bar": bar_label,
                    "n_bars": n_bars,
                    "Ast_in2": Ast,
                    "rho": rho,
                    "tie_bar": tie_label,
                    "tie_spacing_max_in": smax,
                    "recommended_tie_spacing_in": min(12.0, smax),
                    "splice_length_in": splice,
                    "extra_ties_needed": extra_ties,
                    "phiPn_at_pick_kip": best_pt["phiPn_kip"],
                    "phiMn_at_pick_kipft": best_pt["phiMn_kipft"],
                    "df": df,
                    "coords": coords,
                })

    if not results:
        return pd.DataFrame()

    out = pd.DataFrame(results)
    out = out.sort_values(["b_in", "Ast_in2", "n_bars"]).reset_index(drop=True)
    return out

# -------------------------------------------------
# Plotting
# -------------------------------------------------
def plot_interaction(df, Pu, Mu):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(df["phiMn_kipft"], df["phiPn_kip"])
    ax.scatter([Mu], [Pu], s=60)
    ax.set_xlabel("ϕMn (kip-ft)")
    ax.set_ylabel("ϕPn (kip)")
    ax.set_title("Interaction Diagram")
    ax.grid(True)
    return fig

def plot_section(b, coords, cover, tie_db):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, b, b, 0, 0], [0, 0, b, b, 0])

    c = cover + tie_db / 2.0
    ax.plot([c, b - c, b - c, c, c], [c, c, b - c, b - c, c])

    xs = [p[0] for p in coords]
    ys = [p[1] for p in coords]
    ax.scatter(xs, ys, s=120)

    ax.set_aspect("equal")
    ax.set_xlim(-1, b + 1)
    ax.set_ylim(-1, b + 1)
    ax.set_title(f"{b:.0f} in x {b:.0f} in Section")
    ax.set_xlabel("in.")
    ax.set_ylabel("in.")
    ax.grid(True)
    return fig

# -------------------------------------------------
# UI
# -------------------------------------------------
st.title("Tied Reinforced Concrete Column Designer")
st.write("Mechanics-based interaction design app for square tied columns.")

with st.sidebar:
    st.header("Inputs")

    fc_psi = st.number_input("Concrete strength f'c (psi)", value=4000.0, step=500.0)
    fy_psi = st.number_input("Steel yield strength fy (psi)", value=60000.0, step=5000.0)

    Pu = st.number_input("Factored axial load Pu (kip)", value=390.0, step=10.0)
    Mu = st.number_input("Factored moment Mu (kip-ft)", value=220.0, step=5.0)

    faces = st.selectbox("Bar arrangement", ["two", "four"])
    cover = st.number_input("Clear cover to outside of tie (in.)", value=1.5, step=0.25)

    sizes = st.multiselect(
        "Trial square sizes (in.)",
        options=[12, 14, 16, 18, 20, 22, 24],
        default=[14, 16, 18, 20],
    )

    bar_labels = st.multiselect(
        "Trial longitudinal bar sizes",
        options=list(BAR_DATA.keys()),
        default=["#7", "#8", "#9", "#10"],
    )

run = st.button("Run design search")

if run:
    if not sizes or not bar_labels:
        st.error("Please select at least one size and one bar size.")
    else:
        results = find_designs(Pu, Mu, fc_psi, fy_psi, faces, sizes, bar_labels, cover)

        if results.empty:
            st.warning("No acceptable section found in the selected search range.")
        else:
            best = results.iloc[0]

            st.subheader("Recommended Design")
            col1, col2 = st.columns(2)

            with col1:
                st.write(f"**Section:** {best['b_in']:.0f} in x {best['b_in']:.0f} in")
                st.write(f"**Longitudinal steel:** {int(best['n_bars'])}-{best['bar']}")
                st.write(f"**Steel area As:** {best['Ast_in2']:.2f} in²")
                st.write(f"**Steel ratio ρg:** {100*best['rho']:.2f}%")
                st.write(f"**Tie bar:** {best['tie_bar']}")
                st.write(f"**Max tie spacing:** {best['tie_spacing_max_in']:.2f} in")
                st.write(f"**Use tie spacing:** {best['recommended_tie_spacing_in']:.2f} in")
                st.write(f"**Compression splice length:** {best['splice_length_in']:.2f} in")
                st.write(f"**Additional crossties needed:** {'Yes' if best['extra_ties_needed'] else 'No'}")

            with col2:
                st.pyplot(plot_interaction(best["df"], Pu, Mu))

            st.subheader("Typical Cross Section")
            tie_db = BAR_DATA[best["tie_bar"]]["db"]
            st.pyplot(plot_section(best["b_in"], best["coords"], cover, tie_db))

            st.subheader("Alternative Acceptable Designs")
            show_cols = [
                "b_in", "bar", "n_bars", "Ast_in2", "rho",
                "tie_bar", "recommended_tie_spacing_in", "splice_length_in",
                "extra_ties_needed", "phiPn_at_pick_kip", "phiMn_at_pick_kipft"
            ]
            st.dataframe(results[show_cols], use_container_width=True)

st.markdown("---")
st.caption("Notes: The app computes a mechanics-based interaction diagram instead of reading scanned appendix charts directly.")
