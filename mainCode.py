import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ==============================================================================
# 1. PHYSICAL CONSTANTS & THERMODYNAMIC SOLVER (SEPARATED MODEL)
# ==============================================================================
CP = 1005.0    # J/(kg*K)
R = 287.0      # J/(kg*K)
GAMMA = 1.4


def solve_nozzle_diffuser(P1, T1, V1, D1_cm, Dt_ratio, diff_ang, P2, etaN, V3, etaD):
    """Core 1D SSSF adiabatic nozzle + diffuser solver with normal shock & separation."""
    res = {"valid": True, "warnings": []}

    if P2 >= P1:
        res["valid"] = False
        res["warnings"].append("ERROR: Nozzle exit P2 must be less than inlet P1.")
        return res

    # --- State 1 (Nozzle Inlet) ---
    D1 = D1_cm / 100.0
    A1 = np.pi * (D1 ** 2) / 4.0
    rho1 = (P1 * 1000.0) / (R * T1)
    mdot = rho1 * A1 * V1
    M1 = V1 / np.sqrt(GAMMA * R * T1)
    T01 = T1 + (V1 ** 2) / (2.0 * CP)
    P01 = P1 * (T01 / T1) ** (GAMMA / (GAMMA - 1.0))

    # --- Nozzle (1 -> 2, Adiabatic SSSF) ---
    T2s = T1 * (P2 / P1) ** ((GAMMA - 1.0) / GAMMA)
    T2 = T1 - etaN * (T1 - T2s)
    V2_sq = (V1 ** 2) + 2.0 * CP * (T1 - T2)
    if V2_sq <= 0:
        res["valid"] = False
        res["warnings"].append("ERROR: Non-physical nozzle velocity.")
        return res

    V2 = np.sqrt(V2_sq)
    rho2 = (P2 * 1000.0) / (R * T2)
    A2 = mdot / (rho2 * V2)
    D2 = np.sqrt(4.0 * A2 / np.pi)
    M2 = V2 / np.sqrt(GAMMA * R * T2)

    if V3 >= V2:
        res["valid"] = False
        res["warnings"].append(f"ERROR: Diffuser exit V3 ({V3:.1f} m/s) must be < V2 ({V2:.1f} m/s).")
        return res

    # --- Diffuser Flow Separation Penalty (> 7.5 deg half-angle) ---
    has_separation = diff_ang > 7.5
    sep_penalty = max(0.0, (diff_ang - 7.5) * 0.025)
    etaD_eff = max(0.42, etaD * (1.0 - sep_penalty))
    if has_separation:
        res["warnings"].append(
            f"SEPARATION: Diffuser half-angle {diff_ang:.1f}° > 7.5° (Effective ηD = {etaD_eff:.2f})."
        )

    # --- Normal Shock Check (M2 > 1.0) ---
    has_shock = M2 > 1.0
    if has_shock:
        P_jump = 1.0 + (2.0 * GAMMA / (GAMMA + 1.0)) * (M2 ** 2 - 1.0)
        P2b = P2 * P_jump
        M2b = np.sqrt((1.0 + 0.5 * (GAMMA - 1.0) * M2 ** 2) / (GAMMA * M2 ** 2 - 0.5 * (GAMMA - 1.0)))
        T2b = T2 * P_jump * (((GAMMA + 1.0) / (GAMMA - 1.0) + P_jump) / (1.0 + ((GAMMA + 1.0) / (GAMMA - 1.0)) * P_jump))
        V2b = M2b * np.sqrt(GAMMA * R * T2b)
        dP_shock = P2b - P2
        res["warnings"].append(
            f"NORMAL SHOCK: M = {M2:.2f} → {M2b:.2f} | Pressure Jump ΔP = +{dP_shock:.1f} kPa."
        )
    else:
        P2b, T2b, V2b, M2b, dP_shock = P2, T2, V2, M2, 0.0

    # --- Diffuser (2b -> 3, Adiabatic SSSF) ---
    T3 = T2b + (V2b ** 2 - V3 ** 2) / (2.0 * CP)
    T3s = T2b + etaD_eff * (T3 - T2b)
    P3 = P2b * (T3s / T2b) ** (GAMMA / (GAMMA - 1.0))
    rho3 = (P3 * 1000.0) / (R * T3)
    A3 = mdot / (rho3 * V3)
    D3 = np.sqrt(4.0 * A3 / np.pi)
    M3 = V3 / np.sqrt(GAMMA * R * T3)
    T03 = T3 + (V3 ** 2) / (2.0 * CP)
    P03 = P3 * (T03 / T3) ** (GAMMA / (GAMMA - 1.0))

    # --- 5 Core KPIs & Validation ---
    m1 = rho1 * A1 * V1
    m2 = rho2 * A2 * V2
    m3 = rho3 * A3 * V3
    mass_err = max(abs(m2 - m1), abs(m3 - m1)) / m1 * 100.0

    P0_loss = max(0.0, P01 - P03)
    P0_loss_pct = (P0_loss / P01) * 100.0

    res.update({
        "P": [P1, P2, P3], "P2b": P2b,
        "T": [T1, T2, T3], "T2b": T2b,
        "V": [V1, V2, V3], "V2b": V2b,
        "M": [M1, M2, M3], "M2b": M2b,
        "rho": [rho1, rho2, rho3],
        "A": [A1, A2, A3], "D": [D1, D2, D3],
        "Dt": D1 * Dt_ratio, "diff_ang": diff_ang,
        "has_shock": has_shock, "has_separation": has_separation,
        "dP_shock": dP_shock,
        # 5 Core KPIs
        "thrust": mdot * (V2 - V1),
        "PR0": P03 / P01,
        "PR": P3 / P1,
        "P0_loss": P0_loss,
        "P0_loss_pct": P0_loss_pct,
        "etaN": etaN,
        "etaD_eff": etaD_eff,
        "etaSys": etaN * etaD_eff,
        "m1": m1, "m2": m2, "m3": m3,
        "mdot": mdot,
        "mass_err": mass_err,
        "sGen": CP * np.log(T3 / T1) - R * np.log(P3 / P1),
    })
    return res


# ==============================================================================
# 2. VISUALIZATION FUNCTIONS
# ==============================================================================
def build_cfd_heatmap(r, hm_field, Dt_ratio):
    """Builds an interactive 2D CFD heatmap with dynamic lambda-shock, separation & animated particles."""
    nx, ny = 90, 22
    x_vec = np.linspace(0, 1, nx)
    R_in = 0.42
    R_th = max(0.14, R_in * Dt_ratio)
    R_out = min(0.50, R_th + 0.36 * np.tan(np.deg2rad(r["diff_ang"])))

    if r["has_shock"]:
        x_sh = min(0.78, max(0.42, 0.38 + 0.22 * (r["M"][1] - 1.0)))
        x_wall = [0.0, 0.24, x_sh, 1.0]
        r_wall = [R_in, R_th, min(0.44, R_th * (1.15 + 0.35 * (x_sh - 0.24))), R_out]
        x_pts = [0.0, x_sh - 0.01, x_sh + 0.01, 1.0]
        mach_pts = [r["M"][0], r["M"][1], r["M2b"], r["M"][2]]
        vel_pts = [r["V"][0], r["V"][1], r["V2b"], r["V"][2]]
        field_map = {
            "Mach Number": mach_pts,
            "Velocity (m/s)": vel_pts,
            "Pressure (kPa)": [r["P"][0], r["P"][1], r["P2b"], r["P"][2]],
            "Temperature (K)": [r["T"][0], r["T"][1], r["T2b"], r["T"][2]],
            "Density (kg/m^3)": [r["rho"][0], r["rho"][1], (r["P2b"] * 1000.0) / (R * r["T2b"]), r["rho"][2]],
        }
    else:
        x_sh = None
        x_wall = [0.0, 0.48, 1.0]
        r_wall = [R_in, R_th, R_out]
        x_pts = [0.0, 0.48, 1.0]
        mach_pts = r["M"]
        vel_pts = r["V"]
        field_map = {
            "Mach Number": r["M"],
            "Velocity (m/s)": r["V"],
            "Pressure (kPa)": r["P"],
            "Temperature (K)": r["T"],
            "Density (kg/m^3)": r["rho"],
        }

    R_x = np.interp(x_vec, x_wall, r_wall)
    f_1d = np.interp(x_vec, x_pts, field_map[hm_field])

    # 2D Masked Heatmap Grid
    y_grid = np.linspace(-0.55, 0.55, ny * 2)
    X2D, Y2D = np.meshgrid(x_vec, y_grid)
    R_2d = np.tile(R_x, (len(y_grid), 1))
    inside = np.abs(Y2D) <= R_2d
    eta_y = np.clip(Y2D / np.maximum(R_2d, 1e-6), -1, 1)
    C2D = np.where(inside, (1.0 - 0.16 * (eta_y ** 4)) * np.tile(f_1d, (len(y_grid), 1)), np.nan)

    fig = go.Figure()

    # Trace 0: 2D CFD Heatmap
    fig.add_trace(go.Heatmap(
        x=x_vec, y=y_grid, z=C2D,
        colorscale="Turbo",
        colorbar=dict(
            title=dict(text=hm_field, font=dict(color="white")),
            tickfont=dict(color="white")
        ),
        hovertemplate="x: %{x:.2f}<br>Value: %{z:.2f}<extra></extra>"
    ))

    # Duct Walls
    fig.add_trace(go.Scatter(x=x_vec, y=R_x, mode="lines", line=dict(color="white", width=3), showlegend=False))
    fig.add_trace(go.Scatter(x=x_vec, y=-R_x, mode="lines", line=dict(color="white", width=3), showlegend=False))

    # Flow Separation Pockets
    if r["has_separation"]:
        x_sep_start = min(0.82, x_sh + 0.04) if r["has_shock"] else 0.62
        xs = np.linspace(x_sep_start, 0.99, 18)
        rs = np.interp(xs, x_vec, R_x)
        depth = min(0.16, 0.014 * (r["diff_ang"] - 7.0)) * (np.sin(np.linspace(0, np.pi, 18)) ** 0.6)
        fig.add_trace(go.Scatter(
            x=np.concatenate([xs, xs[::-1]]), y=np.concatenate([rs, (rs - depth)[::-1]]),
            fill="toself", fillcolor="rgba(217, 25, 217, 0.55)", line=dict(color="magenta", width=1.5),
            name="Flow Separation", showlegend=False
        ))
        fig.add_trace(go.Scatter(
            x=np.concatenate([xs, xs[::-1]]), y=np.concatenate([-rs, (-rs + depth)[::-1]]),
            fill="toself", fillcolor="rgba(217, 25, 217, 0.55)", line=dict(color="magenta", width=1.5),
            showlegend=False
        ))
        fig.add_annotation(
            x=0.5 * (x_sep_start + 0.99), y=-0.56, text="FLOW SEPARATION & RECIRCULATION",
            showarrow=False, font=dict(color="#ff88ff", size=11, family="Arial Black")
        )

    # Dynamic Curved Lambda-Shock
    if r["has_shock"]:
        r_sh = float(np.interp(x_sh, x_vec, R_x))
        y_sh = np.linspace(-r_sh * 0.82, r_sh * 0.82, 25)
        x_curve = x_sh - 0.012 * (y_sh / r_sh) ** 2

        # Outer & Inner Glow Halos
        fig.add_trace(go.Scatter(
            x=np.concatenate([x_curve - 0.022, (x_curve + 0.028)[::-1]]),
            y=np.concatenate([y_sh, y_sh[::-1]]),
            fill="toself", fillcolor="rgba(255, 40, 15, 0.35)", line=dict(width=0), showlegend=False
        ))
        fig.add_trace(go.Scatter(
            x=np.concatenate([x_curve - 0.008, (x_curve + 0.010)[::-1]]),
            y=np.concatenate([y_sh, y_sh[::-1]]),
            fill="toself", fillcolor="rgba(255, 215, 40, 0.55)", line=dict(width=0), showlegend=False
        ))
        # Crisp White-Hot Shock Core
        fig.add_trace(go.Scatter(x=x_curve, y=y_sh, mode="lines", line=dict(color="white", width=2.8), showlegend=False))

        # Lambda-Shock Feet at Walls
        x_top, y_top = x_curve[-1], y_sh[-1]
        x_bot, y_bot = x_curve[0], y_sh[0]
        for (x0, y0, yw, col) in [
            (x_top, y_top, r_sh, "#ffe633"), (x_top, y_top, r_sh, "#ff801a"),
            (x_bot, y_bot, -r_sh, "#ffe633"), (x_bot, y_bot, -r_sh, "#ff801a")
        ]:
            dx = -0.028 if col == "#ffe633" else 0.022
            fig.add_trace(go.Scatter(x=[x0, x0 + dx], y=[y0, yw], mode="lines",
                                     line=dict(color=col, width=2), showlegend=False))

        fig.add_annotation(
            x=x_sh, y=r_sh + 0.11,
            text=f"<b>NORMAL SHOCK | M: {r['M'][1]:.2f} → {r['M2b']:.2f} | ΔP = +{r['dP_shock']:.0f} kPa</b>",
            showarrow=False, bgcolor="#bf0d0d", bordercolor="yellow", borderwidth=1.5,
            font=dict(color="white", size=11)
        )

    # --- Client-Side Animated Flow Particles (Cyan = Subsonic, Yellow = Supersonic) ---
    rng = np.random.default_rng(42)
    n_part = 40
    px = rng.random(n_part)
    py_norm = (rng.random(n_part) - 0.5) * 1.3

    def particle_state(px_arr):
        loc_r = np.interp(px_arr, x_vec, R_x)
        loc_m = np.interp(px_arr, x_pts, mach_pts)
        cols = ["#ffee1a" if m >= 1.0 else "#1af2ff" for m in loc_m]
        return px_arr, py_norm * (loc_r * 0.68), cols

    x0, y0, c0 = particle_state(px)
    particle_trace_idx = len(fig.data)
    fig.add_trace(go.Scatter(
        x=x0, y=y0, mode="markers",
        marker=dict(size=8, color=c0, line=dict(color="black", width=1)),
        showlegend=False
    ))

    # Generate 24 smooth animation frames
    frames = []
    px_sim = px.copy()
    v_max = max(r["V"])
    for k in range(24):
        loc_v = np.interp(px_sim, x_pts, vel_pts)
        px_sim = np.mod(px_sim + (loc_v / v_max) * 0.042, 1.0)
        xk, yk, ck = particle_state(px_sim)
        frames.append(go.Frame(
            data=[go.Scatter(x=xk, y=yk, marker=dict(color=ck))],
            traces=[particle_trace_idx],
            name=str(k)
        ))
    fig.frames = frames

    fig.add_annotation(
        x=0.01, y=-0.56, xanchor="left", showarrow=False,
        text="<b>Particles:</b> <span style='color:#1af2ff'>CYAN = Subsonic (M<1)</span> | <span style='color:#ffee1a'>YELLOW = Supersonic (M>1)</span>",
        font=dict(color="#dce6ff", size=11)
    )

    fig.update_layout(
        height=370,
        margin=dict(l=10, r=10, t=25, b=10),
        plot_bgcolor="#0d1017", paper_bgcolor="#0d1017",
        xaxis=dict(range=[-0.02, 1.02], visible=False),
        yaxis=dict(range=[-0.62, 0.65], visible=False),
        updatemenus=[dict(
            type="buttons", showactive=False, x=0.01, y=1.08, xanchor="left", direction="left",
            bgcolor="#1f2937", font=dict(color="white", size=11),
            buttons=[
                dict(label="▶ Animate Flow", method="animate",
                     args=[None, dict(frame=dict(duration=55, redraw=False), fromcurrent=True, mode="immediate")]),
                dict(label="⏸ Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])
            ]
        )]
    )
    return fig


def build_cad_figure(r):
    """Generates a 2D CAD parametric engineering drawing using Matplotlib."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=110)
    D1 = r["D"][0] * 100.0
    Dt = r["Dt"] * 100.0
    L_noz, L_diff = 18.0, 38.0
    L_tot = L_noz + L_diff
    D3_vis = Dt + 2.0 * L_diff * np.tan(np.deg2rad(r["diff_ang"]))

    x_pts = [0, L_noz, L_tot]
    y_top = [D1 / 2, Dt / 2, D3_vis / 2]
    y_bot = [-y for y in y_top]

    pad_x = 12.0
    pad_y = max(D1, D3_vis) * 0.85 + 8.0

    # Drawing Border & Centerline
    ax.add_patch(patches.Rectangle((-pad_x, -pad_y), L_tot + 2 * pad_x, 2 * pad_y,
                                   fill=False, edgecolor="#333333", linewidth=1.2))
    ax.plot([-6, L_tot + 6], [0, 0], linestyle="-.", color="#d9591a", linewidth=1.0)

    # Solid Duct Outline
    ax.plot(x_pts, y_top, color="#0033bf", linewidth=2.2)
    ax.plot(x_pts, y_bot, color="#0033bf", linewidth=2.2)
    ax.plot([0, 0], [y_bot[0], y_top[0]], color="#0033bf", linewidth=2.2)
    ax.plot([L_tot, L_tot], [y_bot[2], y_top[2]], color="#0033bf", linewidth=2.2)
    ax.plot([L_noz, L_noz], [y_bot[1], y_top[1]], linestyle=":", color="#666666", linewidth=1.0)

    # Vertical Diameter Callouts
    for (xd, y1, y2, val) in [(-5, y_bot[0], y_top[0], D1), (L_noz, y_bot[1], y_top[1], Dt), (L_tot + 5, y_bot[2], y_top[2], D3_vis)]:
        ax.plot([xd, xd], [y1, y2], "k-", linewidth=0.9)
        ax.plot([xd - 1, xd + 1], [y1, y1], "k-", linewidth=0.9)
        ax.plot([xd - 1, xd + 1], [y2, y2], "k-", linewidth=0.9)
        ax.text(xd, 0.5 * (y1 + y2), f"Ø {val:.1f}", rotation=90, ha="center", va="center",
                fontsize=8.5, family="monospace", bbox=dict(facecolor="white", edgecolor="none", pad=1))

    # Total Length Dimension
    y_dim = -max(D1, D3_vis) / 2.0 - 6.0
    ax.plot([0, L_tot], [y_dim, y_dim], "k-", linewidth=0.9)
    ax.plot([0, 0], [y_bot[0], y_dim - 1], "k:", linewidth=0.7)
    ax.plot([L_tot, L_tot], [y_bot[2], y_dim - 1], "k:", linewidth=0.7)
    ax.text(L_tot / 2.0, y_dim - 2.5, f"L = {L_tot:.0f} cm  (Nozzle {L_noz:.0f} | Diffuser {L_diff:.0f})",
            ha="center", fontsize=8.5, family="monospace")

    # Diffuser Half-Angle Arc
    arc_r = 12.0
    th = np.linspace(0, np.deg2rad(r["diff_ang"]), 25)
    ax.plot([L_noz, L_noz + arc_r + 3], [Dt / 2, Dt / 2], "k--", linewidth=0.8)
    ax.plot(L_noz + arc_r * np.cos(th), Dt / 2 + arc_r * np.sin(th), "r-", linewidth=1.4)
    ax.text(L_noz + arc_r + 1.8, Dt / 2 + arc_r * np.sin(np.deg2rad(r["diff_ang"] / 2)) + 1.2,
            f"θ = {r['diff_ang']:.1f}°", color="red", fontweight="bold", fontsize=9)

    ax.set_title("2D CAD PARAMETRIC DUCT DRAWING (UNITS: CM)", fontsize=10, family="monospace", fontweight="bold")
    ax.set_xlim(-pad_x - 1, L_tot + pad_x + 1)
    ax.set_ylim(-pad_y - 1, pad_y + 1)
    ax.axis("off")
    plt.tight_layout()
    return fig


def make_gauge(title, value, max_val, suffix="", color="green", invert_steps=False):
    steps = (
        [{"range": [0, 15], "color": "#dcfce7"}, {"range": [15, 35], "color": "#fef9c3"}, {"range": [35, max_val], "color": "#fee2e2"}]
        if invert_steps else
        [{"range": [0, max_val * 0.6], "color": "#fee2e2"}, {"range": [max_val * 0.6, max_val * 0.8], "color": "#fef9c3"}, {"range": [max_val * 0.8, max_val], "color": "#dcfce7"}]
    )
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": suffix, "font": {"size": 22}},
        title={"text": title, "font": {"size": 13}},
        gauge={"axis": {"range": [0, max_val]}, "bar": {"color": color}, "steps": steps}
    ))
    fig.update_layout(height=180, margin=dict(l=15, r=15, t=35, b=10))
    return fig


# ==============================================================================
# 3. STREAMLIT USER INTERFACE
# ==============================================================================
st.set_page_config(page_title="AME 310 Virtual Lab: Nozzle + Diffuser", layout="wide")
st.title("AME 310 Virtual Lab: Nozzle + Diffuser (2-SSSF System)")

if "case_a" not in st.session_state:
    st.session_state.case_a = None

# --- Sidebar Controls & Mission Locking ---
with st.sidebar:
    st.header("Operating Controls & Missions")
    mode = st.selectbox("Lab Mode / Mission", [
        "Free-Play Mode",
        "Mission 1: Target Velocity",
        "Mission 2: Max Pressure Recovery",
        "Mission 3: Shock-Free Jet",
        "Mission 4: Min Energy Loss",
        "Mission 5: Limited Parameters",
    ])

    # Parameter lock rules per mission
    locks = {
        "Free-Play Mode": set(),
        "Mission 1: Target Velocity": {"P1", "T1"},
        "Mission 2: Max Pressure Recovery": {"P1", "P2", "V1"},
        "Mission 3: Shock-Free Jet": {"P1", "T1"},
        "Mission 4: Min Energy Loss": {"P1", "P2"},
        "Mission 5: Limited Parameters": {"P1", "T1", "V1", "etaN", "V3", "etaD", "D1", "Dt"},
    }[mode]

    # Default values (adjusted when locked by a mission)
    def_P1 = 320.0 if mode in ("Mission 3: Shock-Free Jet", "Mission 5: Limited Parameters") else (350.0 if mode == "Mission 4: Min Energy Loss" else 300.0)
    def_T1 = 450.0 if mode == "Mission 3: Shock-Free Jet" else (420.0 if mode == "Mission 5: Limited Parameters" else 400.0)
    def_P2 = 160.0 if mode == "Mission 2: Max Pressure Recovery" else (180.0 if mode == "Mission 4: Min Energy Loss" else 120.0)
    def_etaN = 0.90 if mode == "Mission 5: Limited Parameters" else 0.92

    P1 = st.number_input("Inlet Pressure P1 (kPa)", 100.0, 1000.0, def_P1, step=10.0, disabled="P1" in locks)
    T1 = st.number_input("Inlet Temp T1 (K)", 250.0, 1200.0, def_T1, step=10.0, disabled="T1" in locks)
    V1 = st.number_input("Inlet Velocity V1 (m/s)", 5.0, 600.0, 50.0, step=5.0, disabled="V1" in locks)
    P2 = st.number_input("Nozzle Exit P2 (kPa)", 30.0, 900.0, def_P2, step=5.0, disabled="P2" in locks)
    etaN = st.number_input("Nozzle Efficiency (0–1)", 0.50, 1.00, def_etaN, step=0.01, disabled="etaN" in locks)
    V3 = st.number_input("Diffuser Exit V3 (m/s)", 5.0, 250.0, 40.0, step=5.0, disabled="V3" in locks)
    etaD = st.number_input("Diffuser Efficiency (0–1)", 0.50, 1.00, 0.85, step=0.01, disabled="etaD" in locks)

    st.divider()
    st.subheader("Geometry Parameters")
    D1_cm = st.slider("Inlet Diameter D1 (cm)", 4.0, 25.0, 12.0, 0.5, disabled="D1" in locks)
    Dt_ratio = st.slider("Throat Pinch Ratio (Dt / D1)", 0.35, 0.90, 0.55, 0.01, disabled="Dt" in locks)
    diff_ang = st.slider("Diffuser Half-Angle (deg)", 2.0, 22.0, 10.0, 0.5)

    c1, c2 = st.columns(2)
    save_btn = c1.button("Save as Case A", use_container_width=True)
    clear_btn = c2.button("Clear Case A", use_container_width=True, disabled=st.session_state.case_a is None)

# --- Solve System ---
r = solve_nozzle_diffuser(P1, T1, V1, D1_cm, Dt_ratio, diff_ang, P2, etaN, V3, etaD)

if not r["valid"]:
    for w in r["warnings"]:
        st.error(w)
    st.stop()

if save_btn:
    st.session_state.case_a = r.copy()
if clear_btn:
    st.session_state.case_a = None

# --- Sidebar Mission Feedback ---
with st.sidebar:
    st.divider()
    st.subheader("Mission & System Status")
    if mode == "Mission 1: Target Velocity":
        p1, p2 = r["V"][1] >= 340, r["PR"] >= 0.75
        st.markdown(f"- {'✅' if p1 else '❌'} V2 ≥ 340 m/s (Now: **{r['V'][1]:.1f}**)\n- {'✅' if p2 else '❌'} Recovery ≥ 75% (Now: **{r['PR']*100:.1f}%**)")
        if p1 and p2: st.success("MISSION ACCOMPLISHED!")
    elif mode == "Mission 2: Max Pressure Recovery":
        p1, p2 = r["PR"] >= 0.88, not r["has_separation"]
        st.markdown(f"- {'✅' if p1 else '❌'} Recovery ≥ 88% (Now: **{r['PR']*100:.1f}%**)\n- {'✅' if p2 else '❌'} Attached Flow (Angle ≤ 7.5°)")
        if p1 and p2: st.success("MISSION ACCOMPLISHED!")
    elif mode == "Mission 3: Shock-Free Jet":
        p1, p2 = r["V"][1] >= 320, not r["has_shock"]
        st.markdown(f"- {'✅' if p1 else '❌'} V2 ≥ 320 m/s (Now: **{r['V'][1]:.1f}**)\n- {'✅' if p2 else '❌'} Shock-Free (M2 ≤ 1.0, Now: **{r['M'][1]:.2f}**)")
        if p1 and p2: st.success("MISSION ACCOMPLISHED!")
    elif mode == "Mission 4: Min Energy Loss":
        p1, p2 = r["P0_loss"] <= 30, r["sGen"] <= 25
        st.markdown(f"- {'✅' if p1 else '❌'} P0 Loss ≤ 30 kPa (Now: **{r['P0_loss']:.1f}**)\n- {'✅' if p2 else '❌'} sGen ≤ 25 J/kgK (Now: **{r['sGen']:.1f}**)")
        if p1 and p2: st.success("MISSION ACCOMPLISHED!")
    elif mode == "Mission 5: Limited Parameters":
        st.caption("LOCKED: All inputs EXCEPT P2 & Diffuser Half-Angle!")
        p1, p2, p3 = r["V"][1] >= 310, not r["has_shock"], (not r["has_separation"] and r["PR"] >= 0.80)
        st.markdown(f"- {'✅' if p1 else '❌'} V2 ≥ 310 m/s (Now: **{r['V'][1]:.1f}**)\n- {'✅' if p2 else '❌'} Shock-Free (M2 ≤ 1.0, Now: **{r['M'][1]:.2f}**)\n- {'✅' if p3 else '❌'} Attached & Recovery ≥ 80% (Now: **{r['PR']*100:.1f}%**)")
        if p1 and p2 and p3: st.success("CHALLENGE COMPLETE!")
    else:
        st.info(f"Thrust: **{r['thrust']:.0f} N** | P03/P01: **{r['PR0']*100:.1f}%**")

    for w in r["warnings"]:
        st.warning(w)

# --- Top Section: Live CFD Heatmap ---
hm_col1, hm_col2, hm_col3 = st.columns([1.4, 1.3, 1.3])
hm_field = hm_col1.selectbox("CFD Heatmap Field", ["Mach Number", "Velocity (m/s)", "Pressure (kPa)", "Temperature (K)", "Density (kg/m^3)"])
if r["has_shock"]:
    hm_col2.error(f"⚡ NORMAL SHOCK (M: {r['M'][1]:.2f} → {r['M2b']:.2f})")
else:
    hm_col2.info(f"Subsonic Flow (M2 = {r['M'][1]:.2f})")

if r["has_separation"]:
    hm_col3.warning(f"🌀 FLOW SEPARATION ({r['diff_ang']:.1f}°)")
else:
    hm_col3.success("Boundary Layer: Attached")

st.plotly_chart(build_cfd_heatmap(r, hm_field, Dt_ratio), use_container_width=True)

# --- Bottom Tabs ---
tab_kpi, tab_cad, tab_prof, tab_sweep, tab_comp = st.tabs([
    "📊 KPI Dashboard", "📐 2D CAD Geometry", "📈 Property Profiles", "🚀 Sonic & Area Sweep", "📋 States & Compare"
])

# Tab 1: 5-Metric KPI Dashboard
with tab_kpi:
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        max_t = max(1000.0, np.ceil(r["thrust"] / 500.0) * 500.0)
        st.plotly_chart(make_gauge("1. Thrust Generated", r["thrust"], max_t, " N", "#2563eb"), use_container_width=True)
        st.caption(f"ṁ = {r['mdot']:.2f} kg/s")
    with k2:
        st.plotly_chart(make_gauge("2. Pressure Recovery", r["PR0"] * 100, 100, "%", "#16a34a"), use_container_width=True)
        st.caption(f"Static P3/P1: {r['PR']*100:.1f}%")
    with k3:
        st.plotly_chart(make_gauge("3. Total P Loss", r["P0_loss_pct"], 100, "%", "#dc2626", invert_steps=True), use_container_width=True)
        st.caption(f"ΔP0 = {r['P0_loss']:.1f} kPa | sGen = {r['sGen']:.1f}")
    with k4:
        st.plotly_chart(make_gauge("4. Isentropic Eff.", r["etaSys"] * 100, 100, "%", "#9333ea"), use_container_width=True)
        st.caption(f"ηN={r['etaN']*100:.0f}% | ηD,eff={r['etaD_eff']*100:.0f}%")
    with k5:
        st.markdown("#### 5. Mass Conservation")
        if r["mass_err"] < 1e-3:
            st.success("🟢 PASS (CONSERVED)")
        else:
            st.error("🔴 FAIL")
        st.metric("ṁ₁ = ṁ₂ = ṁ₃", f"{r['m1']:.3f} kg/s", delta=f"Err: {r['mass_err']:.1e}%")

# Tab 2: 2D CAD Geometry Editor
with tab_cad:
    st.pyplot(build_cad_figure(r))
    st.info(f"Adjust **D1**, **Throat Ratio**, and **Diffuser Half-Angle** in the left sidebar to update this CAD drawing live. "
            f"(Current: D1 = {r['D'][0]*100:.1f} cm, Dt = {r['Dt']*100:.1f} cm, θ = {r['diff_ang']:.1f}°)")

# Tab 3: Axial Property Profiles
with tab_prof:
    fig_p = make_subplots(rows=1, cols=3, subplot_titles=("Pressure (kPa)", "Temperature (K)", "Velocity (m/s)"))
    if r["has_shock"]:
        x_p = [1, 2, 2.02, 3]
        P_p = [r["P"][0], r["P"][1], r["P2b"], r["P"][2]]
        T_p = [r["T"][0], r["T"][1], r["T2b"], r["T"][2]]
        V_p = [r["V"][0], r["V"][1], r["V2b"], r["V"][2]]
    else:
        x_p, P_p, T_p, V_p = [1, 2, 3], r["P"], r["T"], r["V"]

    fig_p.add_trace(go.Scatter(x=x_p, y=P_p, mode="lines+markers", line=dict(color="#0072bd", width=3)), row=1, col=1)
    fig_p.add_trace(go.Scatter(x=x_p, y=T_p, mode="lines+markers", line=dict(color="#d95319", width=3)), row=1, col=2)
    fig_p.add_trace(go.Scatter(x=x_p, y=V_p, mode="lines+markers", line=dict(color="#77ac30", width=3)), row=1, col=3)
    if r["has_shock"]:
        fig_p.add_annotation(x=2.05, y=0.5 * (r["P"][1] + r["P2b"]), text=f"+{r['dP_shock']:.0f} kPa Shock",
                             showarrow=False, font=dict(color="red", size=11), row=1, col=1)
    fig_p.update_layout(height=320, showlegend=False, margin=dict(l=20, r=20, t=35, b=20))
    st.plotly_chart(fig_p, use_container_width=True)

# Tab 4: Sonic & Area Inversion Sweep
with tab_sweep:
    pr_vec = np.linspace(0.95, 0.15, 100)
    T2s_v = T1 * (pr_vec ** ((GAMMA - 1.0) / GAMMA))
    T2_v = T1 - etaN * (T1 - T2s_v)
    V2_v = np.sqrt(V1 ** 2 + 2.0 * CP * (T1 - T2_v))
    rho2_v = (P1 * pr_vec * 1000.0) / (R * T2_v)
    A2_v = (r["mdot"] / (rho2_v * V2_v)) * 1e4
    M2_v = V2_v / np.sqrt(GAMMA * R * T2_v)
    idx_s = int(np.argmin(np.abs(M2_v - 1.0)))

    fig_s = make_subplots(rows=1, cols=2, subplot_titles=("Area Inversion vs. P2/P1", "Converging (M<1) to Diverging (M>1)"))
    fig_s.add_trace(go.Scatter(x=pr_vec, y=A2_v, mode="lines", line=dict(color="#0072bd", width=2.5), name="A2"), row=1, col=1)
    fig_s.add_trace(go.Scatter(x=[r["P"][1]/r["P"][0]], y=[r["A"][1]*1e4], mode="markers",
                               marker=dict(size=10, color="yellow", line=dict(color="black", width=2)), name="Current"), row=1, col=1)
    fig_s.add_vline(x=pr_vec[idx_s], line_dash="dash", line_color="red", annotation_text=f"M=1 ({pr_vec[idx_s]:.2f})", row=1, col=1)
    fig_s.update_xaxes(autorange="reversed", title_text="P2 / P1", row=1, col=1)
    fig_s.update_yaxes(title_text="Nozzle Exit Area A2 (cm²)", row=1, col=1)

    fig_s.add_trace(go.Scatter(x=M2_v, y=A2_v, mode="lines", line=dict(color="#d95319", width=2.5), showlegend=False), row=1, col=2)
    fig_s.add_trace(go.Scatter(x=[r["M"][1]], y=[r["A"][1]*1e4], mode="markers",
                               marker=dict(size=10, color="yellow", line=dict(color="black", width=2)), showlegend=False), row=1, col=2)
    fig_s.add_vline(x=1.0, line_dash="dash", line_color="red", annotation_text="Sonic (M=1)", row=1, col=2)
    fig_s.update_xaxes(title_text="Mach Number M2", row=1, col=2)
    fig_s.update_layout(height=340, showlegend=False, margin=dict(l=20, r=20, t=35, b=20))
    st.plotly_chart(fig_s, use_container_width=True)

# Tab 5: States & Comparison
with tab_comp:
    col_s, col_c = st.columns(2)
    with col_s:
        st.subheader("State-Point Properties")
        df_states = pd.DataFrame({
            "Property": ["Pressure (kPa)", "Temp (K)", "Velocity (m/s)", "Mach Number", "Area (cm²)", "Mass Flow (kg/s)"],
            "State 1 (In)": [round(r["P"][0], 1), round(r["T"][0], 1), round(r["V"][0], 1), round(r["M"][0], 2), round(r["A"][0]*1e4, 1), round(r["m1"], 3)],
            "State 2 (Mid)": [round(r["P"][1], 1), round(r["T"][1], 1), round(r["V"][1], 1), round(r["M"][1], 2), round(r["A"][1]*1e4, 1), round(r["m2"], 3)],
            "State 3 (Out)": [round(r["P"][2], 1), round(r["T"][2], 1), round(r["V"][2], 1), round(r["M"][2], 2), round(r["A"][2]*1e4, 1), round(r["m3"], 3)],
        })
        st.dataframe(df_states, hide_index=True, use_container_width=True)
    with col_c:
        st.subheader("Comparison Mode (Case A vs. Current)")
        if st.session_state.case_a is None:
            st.info('Click **"Save as Case A"** in the sidebar to compare two operating points.')
        else:
            A = st.session_state.case_a
            df_comp = pd.DataFrame({
                "Metric": ["Thrust (N)", "P03/P01 (%)", "P0 Loss (kPa)", "Sys Eff (%)", "Mass Flow (kg/s)", "Shock ΔP (kPa)"],
                "Case A": [round(A["thrust"], 1), round(A["PR0"]*100, 1), round(A["P0_loss"], 1), round(A["etaSys"]*100, 1), round(A["mdot"], 3), round(A["dP_shock"], 1)],
                "Current": [round(r["thrust"], 1), round(r["PR0"]*100, 1), round(r["P0_loss"], 1), round(r["etaSys"]*100, 1), round(r["mdot"], 3), round(r["dP_shock"], 1)],
                "Diff": [round(r["thrust"]-A["thrust"], 1), round((r["PR0"]-A["PR0"])*100, 1), round(r["P0_loss"]-A["P0_loss"], 1), round((r["etaSys"]-A["etaSys"])*100, 1), round(r["mdot"]-A["mdot"], 3), round(r["dP_shock"]-A["dP_shock"], 1)],
            })
            st.dataframe(df_comp, hide_index=True, use_container_width=True)
