import math
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ============================================================
# RC vs PT FLAT SLAB | LIFE-CYCLE COST OPTIMIZER
# Preliminary economic comparison tool. Not a structural design program.
# ============================================================

st.set_page_config(page_title="RC vs PT | Life-Cycle Optimizer", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.35rem; padding-bottom: 2.5rem; max-width: 1500px;}
[data-testid="stMetric"] {background: linear-gradient(135deg, rgba(35,92,130,.10), rgba(35,92,130,.025)); border: 1px solid rgba(100,130,150,.20); padding: 14px 16px; border-radius: 13px;}
[data-testid="stTabs"] button {font-weight: 650;}
section[data-testid="stSidebar"] {background: rgba(100,130,150,.055);}
.hero {padding: 1.25rem 1.5rem; border-radius: 18px; background: linear-gradient(115deg,#102b46,#1d5675); color: white; margin-bottom: 1.1rem;}
.hero h1 {color:white; margin:0; font-size:2rem;}
.hero p {color:#d9e8f1; margin:.35rem 0 0 0;}
.small-note {color: #687887; font-size: .88rem;}
.section-intro {color:#687887; margin-top:-.55rem; margin-bottom:.8rem;}
</style>
<div class="hero"><h1>RC vs PT Flat Slab Optimizer</h1><p>Structural quantity assumptions • Construction cost • Life-cycle economics • Sensitivity analysis</p></div>
""", unsafe_allow_html=True)

# -------------------------- helpers --------------------------
def money(x):
    return f"EGP {x:,.0f}"

def pw_uniform(amount, rate, years):
    if years <= 0: return 0.0
    if abs(rate) < 1e-12: return amount * years
    return amount * (1 - (1 + rate) ** (-years)) / rate

def pw_flows(flows, rate):
    return sum(v / ((1 + rate) ** t) for t, v in enumerate(flows))

def aw_from_pw(pw, rate, years):
    if years <= 0: return 0.0
    if abs(rate) < 1e-12: return pw / years
    return pw * (rate * (1 + rate) ** years) / (((1 + rate) ** years) - 1)

def irr_bisection(flows):
    if not (any(v < 0 for v in flows) and any(v > 0 for v in flows)):
        return None
    def npv(r):
        if r <= -1: return float("inf")
        return pw_flows(flows, r)
    lo, hi = -0.999, 1.0
    f_lo, f_hi = npv(lo), npv(hi)
    while f_lo * f_hi > 0 and hi < 1e5:
        hi = hi * 2 + 1
        f_hi = npv(hi)
    if f_lo * f_hi > 0: return None
    for _ in range(300):
        mid = (lo + hi) / 2
        f_mid = npv(mid)
        if abs(f_mid) < 1e-5: return mid
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2

def payback(flows, rate=None):
    cum = 0.0
    for year, flow in enumerate(flows):
        val = flow if rate is None else flow / ((1 + rate) ** year)
        prev = cum
        cum += val
        if year > 0 and prev < 0 <= cum and val > 0:
            return (year - 1) + (-prev / val)
    return None

def discounted_incremental_payback(rc_costs, pt_costs, discount_rate):
    if len(rc_costs) != len(pt_costs):
        raise ValueError("RC and PT cost streams must have equal lengths.")

    initial_premium = pt_costs[0] - rc_costs[0]
    cumulative_balance = -initial_premium
    results = []

    if initial_premium <= 0:
        return 0.0, initial_premium, results

    for year in range(1, len(rc_costs)):
        annual_saving = rc_costs[year] - pt_costs[year]
        discounted_saving = annual_saving / ((1 + discount_rate) ** year)

        previous_balance = cumulative_balance
        cumulative_balance += discounted_saving

        results.append({
            "Year": year,
            "Annual Saving (EGP)": annual_saving,
            "Discounted Saving (EGP)": discounted_saving,
            "Cumulative Balance (EGP)": cumulative_balance
        })

        if previous_balance < 0 <= cumulative_balance:
            fraction = -previous_balance / discounted_saving
            payback_year = (year - 1) + fraction
            return payback_year, initial_premium, results

    return None, initial_premium, results

def load_prices():
    path = Path("prices.csv")
    if path.exists():
        df = pd.read_csv(path)
    else:
        df = pd.DataFrame(columns=["material", "unit", "price_egp", "source", "last_updated", "specification", "price_basis", "source_url", "price_notes"])
    cols = ["material", "unit", "price_egp", "source", "last_updated", "specification", "price_basis", "source_url", "price_notes"]
    for c in cols:
        if c not in df.columns: df[c] = None
    defaults = [
        ["Ready_mix_concrete", "m3", 3549, "Ministry of Housing bulletin", "October 2026", "Ready-mix concrete, 250 kg/m3", "Indicative; confirm VAT and delivery", "", "Do not add cement, sand and aggregates separately when using ready-mix rate."],
        ["Reinforcing_steel", "ton", 43500, "Ministry of Housing bulletin", "November 2026", "Reinforcing steel", "Indicative market reference", "", "Confirm grade, VAT and delivery."],
        ["PT_strands_12.7mm", "ton", 28882.67, "International FOB estimate", "December 2026", "12.7 mm prestressing strand", "FOB estimate; excludes freight, duties and local delivery", "", "Replace with Egyptian delivered quotation."],
        ["PT_strands_15.2mm", "ton", 28882.67, "International FOB estimate", "December 2026", "15.2 mm prestressing strand", "FOB estimate; excludes freight, duties and local delivery", "", "Replace with Egyptian delivered quotation."],
        ["PT_Anchorages", "set", 1600, "Preliminary BOQ allowance", "December 2026", "Indicative live-end anchorage set", "Unverified allowance; supplier quotation required", "", "Confirm number of strands per anchorage, active/passive end and accessories."],
        ["PT_Ducts", "m", 120, "Preliminary BOQ allowance", "December 2026", "Indicative corrugated galvanized flat duct", "Unverified allowance; supplier quotation required", "", "Confirm duct type, dimensions, thickness and local supplier price."],
        ["Cement", "ton", 4091, "IDSC via Arab Finance", "December 21, 2026", "Grey cement average", "Indicative market average", "https://www.arabfinance.com/en/news/newdetails/idsc-discloses-prices-of-building-materials-and-fertilizers-on-december-21", "Reference only; avoid double counting with ready-mix concrete."],
        ["Sand", "m3", 210, "Ministry bulletin via Tubali", "October 2026", "Coarse sand, Greater Cairo", "Indicative; transport not stated", "https://www.tubali.ai/materials/official/concrete-steel/coarse-sand", "Avoid double counting with ready-mix concrete."],
        ["Aggregates", "m3", 420, "Ministry bulletin via Tubali", "October 2026", "Ordinary gravel, Greater Cairo", "Indicative; transport not stated", "https://www.tubali.ai/materials/official/concrete-steel/ordinary-gravel", "Avoid double counting with ready-mix concrete."],
    ]
    for row in defaults:
        key = row[0]
        # Match material names without case sensitivity, so PT_anchorages and
        # PT_Anchorages are treated as the same database item.
        matches = df.index[df["material"].astype(str).str.strip().str.lower() == key.lower()].tolist()
        if not matches:
            new_row = {c: None for c in df.columns}
            for c, v in zip(cols, row):
                new_row[c] = v
            df.loc[len(df)] = new_row
        else:
            idx = matches[0]
            df.at[idx, "material"] = key
            # Fill blanks only; never overwrite user's entered values.
            for c, v in zip(cols, row):
                if pd.isna(df.at[idx, c]) or str(df.at[idx, c]).strip() == "": df.at[idx, c] = v
            # Remove duplicate case-variants after preserving any entered data.
            for duplicate_idx in matches[1:]:
                for c in cols:
                    if (pd.isna(df.at[idx, c]) or str(df.at[idx, c]).strip() == "") and not (pd.isna(df.at[duplicate_idx, c]) or str(df.at[duplicate_idx, c]).strip() == ""):
                        df.at[idx, c] = df.at[duplicate_idx, c]
                df = df.drop(index=duplicate_idx)
    return df.reset_index(drop=True)

prices = load_prices()
def price_of(key):
    rows = prices[prices.material.astype(str) == key]
    if rows.empty: return None
    val = pd.to_numeric(rows.iloc[0]["price_egp"], errors="coerce")
    return None if pd.isna(val) else float(val)

# -------------------------- sidebar --------------------------
with st.sidebar:
    st.markdown("### Project settings")
    project_name = st.text_input(
        "Project Name",
        placeholder="Enter your project name",
        value="My Project"
    )
    analysis_years = st.number_input("Analysis period (years)", 1, 100, 50)
    discount_pct = st.number_input("Discount rate / MARR (%)", 0.0, 100.0, 8.0, 0.5)
    discount = discount_pct / 100
    st.caption("All costs are in EGP. Automatic rates are editable preliminary assumptions.")

# -------------------------- tabs --------------------------
tab_build, tab_design, tab_cost, tab_lcca, tab_prices, tab_method = st.tabs([
    "Building & Plan", "Design & Quantities", "Construction Cost", "Life-Cycle & Results", "Price Database", "Methodology"
])

# -------------------------- building --------------------------
with tab_build:
    st.subheader("Building information")
    st.markdown('<p class="section-intro">Define the floor plate and grid. The plan preview updates automatically as you edit the dimensions.</p>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        floors = st.number_input("Number of floors", 1, 100, 5)
        length = st.number_input("Overall building length (X) – m", 1.0, 500.0, 30.0, 1.0)
    with b:
        width = st.number_input("Overall building width (Y) – m", 1.0, 500.0, 20.0, 1.0)
        span_x = st.number_input("Typical span in X direction – m", 1.0, 50.0, 7.0, 0.5)
    with c:
        span_y = st.number_input("Typical span in Y direction – m", 1.0, 50.0, 7.0, 0.5)
        floor_height = st.number_input("Floor-to-floor height – m", 2.0, 10.0, 3.0, 0.1)
    x_lines = [i * span_x for i in range(int(length // span_x) + 1)]
    y_lines = [i * span_y for i in range(int(width // span_y) + 1)]
    if not math.isclose(x_lines[-1], length): x_lines.append(float(length))
    if not math.isclose(y_lines[-1], width): y_lines.append(float(width))
    x_bays, y_bays = len(x_lines) - 1, len(y_lines) - 1
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Floor plate area", f"{length * width:,.0f} m²")
    k2.metric("Total floor area", f"{length * width * floors:,.0f} m²")
    k3.metric("Grid bays in X", str(x_bays))
    k4.metric("Grid bays in Y", str(y_bays))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for x in x_lines: ax.plot([x, x], [0, width], linewidth=1.1)
    for y in y_lines: ax.plot([0, length], [y, y], linewidth=1.1)
    xx, yy = [], []
    for x in x_lines:
        for y in y_lines: xx.append(x); yy.append(y)
    ax.scatter(xx, yy, s=28, zorder=4)
    for i, x in enumerate(x_lines): ax.text(x, -width * .045, f"X{i}", ha="center", va="top", fontsize=8)
    for j, y in enumerate(y_lines): ax.text(-length * .015, y, f"Y{j}", ha="right", va="center", fontsize=8)
    ax.set_xlim(-length*.07, length*1.03); ax.set_ylim(-width*.10, width*1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Length / X direction (m)"); ax.set_ylabel("Width / Y direction (m)")
    ax.set_title("Indicative column-grid / floor-plan preview")
    ax.grid(False)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    if (not math.isclose(length % span_x, 0, abs_tol=1e-6)) or (not math.isclose(width % span_y, 0, abs_tol=1e-6)):
        st.warning("The typical spans do not divide the floor dimensions exactly. The preview shows a shorter final bay in one or both directions. Confirm the actual structural grid before using design quantities.")
    st.info("The preview is a schematic grid, not an architectural floor plan. It shows column-grid intersections only; it does not design columns, beams, openings, edges, or slab reinforcement.")

# -------------------------- design / quantity inputs --------------------------
with tab_design:
    st.subheader("Structural comparison inputs")
    st.markdown('<p class="section-intro">Enter verified design quantities manually, or use transparent preliminary quantity allowances for early comparison.</p>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        concrete_grade = st.selectbox("Concrete strength f’c (MPa)", [25, 28, 30, 35, 40, 45, 50], index=2)
        rc_thk = st.number_input("RC slab thickness (mm)", 100, 1000, 250, 10)
    with b:
        pt_thk = st.number_input("PT slab thickness (mm)", 100, 1000, 220, 10)
        live_load = st.number_input("Imposed live load (kN/m²)", 0.0, 50.0, 2.0, 0.25)
    with c:
        strand_dia = st.selectbox("PT strand diameter", ["12.7 mm", "15.2 mm"])
        strand_kg_m = 0.780 if strand_dia == "12.7 mm" else 1.100
    st.divider()
    st.markdown("#### Reinforcement quantity method")
    quantity_mode = st.radio("Quantity mode", ["Automatic preliminary estimate", "Manual design quantities"], horizontal=True)
    total_area = length * width * floors
    if quantity_mode == "Automatic preliminary estimate":
        st.warning("Automatic reinforcement is a preliminary estimating allowance only. It is NOT an Egyptian Code / ACI structural design calculation and must not replace SAFE/ETABS design and detailing.")
        q1, q2, q3 = st.columns(3)
        with q1:
            rc_kg_m2 = st.number_input("RC reinforcement allowance (kg/m²)", 0.0, 100.0, 18.0, 0.5)
            pt_bar_kg_m2 = st.number_input("PT conventional bars (kg/m²)", 0.0, 100.0, 10.0, 0.5)
        with q2:
            pt_strand_kg_m2 = st.number_input("PT strand allowance (kg/m²)", 0.0, 30.0, 3.0, 0.25)
            duct_m_m2 = st.number_input("Duct length allowance (m/m²)", 0.0, 2.0, 0.12, 0.01)
        with q3:
            anchorage_per_100m2 = st.number_input("Anchorage sets per 100 m²", 0.0, 10.0, 0.8, 0.1)
            st.caption("These factors are editable. Replace them with quantities from the approved design / shop drawings.")
        rc_steel_kg = total_area * rc_kg_m2
        pt_bar_kg = total_area * pt_bar_kg_m2
        pt_strand_kg = total_area * pt_strand_kg_m2
        duct_m = total_area * duct_m_m2
        anchorage_sets = total_area / 100 * anchorage_per_100m2
    else:
        q1, q2 = st.columns(2)
        with q1:
            rc_steel_kg = st.number_input("Total RC reinforcement (kg)", 0.0, 1e9, 0.0, 100.0)
            pt_bar_kg = st.number_input("Total PT conventional reinforcement (kg)", 0.0, 1e9, 0.0, 100.0)
            pt_strand_kg = st.number_input("Total PT strands (kg)", 0.0, 1e9, 0.0, 50.0)
        with q2:
            duct_m = st.number_input("Total PT duct length (m)", 0.0, 1e9, 0.0, 10.0)
            anchorage_sets = st.number_input("Total anchorage sets", 0.0, 1e8, 0.0, 1.0)
            st.caption("Enter quantities from the structural design, tendon layout and shop drawings.")
    concrete_mode = st.radio("Concrete quantity method", ["Automatic from floor area and thickness", "Manual measured volumes"], horizontal=True)
    if concrete_mode == "Automatic from floor area and thickness":
        rc_conc_m3 = total_area * rc_thk / 1000
        pt_conc_m3 = total_area * pt_thk / 1000
    else:
        cv1, cv2 = st.columns(2)
        with cv1:
            rc_conc_m3 = st.number_input("Measured RC concrete volume (m³)", 0.0, 1e9, float(total_area * rc_thk / 1000), 1.0)
        with cv2:
            pt_conc_m3 = st.number_input("Measured PT concrete volume (m³)", 0.0, 1e9, float(total_area * pt_thk / 1000), 1.0)
    strand_length_m = pt_strand_kg / strand_kg_m
    qty_df = pd.DataFrame({"Quantity item": ["Concrete", "Reinforcement bars", "PT strands", "PT ducts", "PT anchorage sets"], "RC alternative": [f"{rc_conc_m3:,.2f} m³", f"{rc_steel_kg:,.0f} kg", "—", "—", "—"], "PT alternative": [f"{pt_conc_m3:,.2f} m³", f"{pt_bar_kg:,.0f} kg", f"{pt_strand_kg:,.0f} kg", f"{duct_m:,.1f} m", f"{anchorage_sets:,.1f} sets"]})
    st.dataframe(qty_df, use_container_width=True, hide_index=True)
    st.caption(f"Approximate PT strand length at {strand_dia}: {strand_length_m:,.0f} m. Actual tendon length, stressing tails and wastage must be checked against the tendon drawings.")

# -------------------------- construction costs --------------------------
with tab_cost:
    st.subheader("Construction cost model")
    st.markdown('<p class="section-intro">Automatic estimates use editable rates. Manual mode lets you enter project-specific quotations and measured costs.</p>', unsafe_allow_html=True)
    concrete_price = price_of("Ready_mix_concrete")
    rebar_price_t = price_of("Reinforcing_steel")
    strand_key = "PT_strands_12.7mm" if strand_dia == "12.7 mm" else "PT_strands_15.2mm"
    strand_price_t = price_of(strand_key)
    anch_price = price_of("PT_Anchorages")
    duct_price = price_of("PT_Ducts")
    st.markdown("#### Material prices currently loaded")
    pp1, pp2, pp3, pp4 = st.columns(4)
    pp1.metric("Ready-mix concrete", money(concrete_price) + "/m³" if concrete_price is not None else "Missing")
    pp2.metric("Reinforcing steel", money(rebar_price_t) + "/ton" if rebar_price_t is not None else "Missing")
    pp3.metric("PT strands", money(strand_price_t) + "/ton" if strand_price_t is not None else "Missing")
    pp4.metric("PT anchorage / duct", f"{money(anch_price)}/set · {money(duct_price)}/m" if anch_price is not None and duct_price is not None else "Check database")
    st.divider()
    st.markdown("#### Labour and equipment")
    labour_mode = st.radio("Labour and equipment cost method", ["Automatic rate per m²", "Manual total cost"], horizontal=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**RC construction**")
        if labour_mode == "Automatic rate per m²":
            rc_lab_rate = st.number_input("RC labour rate (EGP/m²)", 0.0, 100000.0, 650.0, 25.0, help="Editable allowance for conventional formwork, fixing reinforcement, concrete placing and finishing labour. Define inclusions in the report.")
            rc_equip_rate = st.number_input("RC equipment rate (EGP/m²)", 0.0, 100000.0, 150.0, 10.0)
            rc_labour_cost = total_area * rc_lab_rate
            rc_equipment_cost = total_area * rc_equip_rate
        else:
            rc_labour_cost = st.number_input("RC total labour cost (EGP)", 0.0, 1e12, 0.0, 1000.0)
            rc_equipment_cost = st.number_input("RC total equipment cost (EGP)", 0.0, 1e12, 0.0, 1000.0)
    with c2:
        st.markdown("**PT construction**")
        if labour_mode == "Automatic rate per m²":
            pt_lab_rate = st.number_input("PT specialist labour rate (EGP/m²)", 0.0, 100000.0, 950.0, 25.0, help="Higher allowance for specialist tendon installation, stressing technicians, grouting crew and supervision. Replace with contractor quotation or productivity build-up.")
            pt_equip_rate = st.number_input("PT equipment rate (EGP/m²)", 0.0, 100000.0, 300.0, 10.0, help="Allowance for stressing jacks, pumps, calibrated gauges and grouting equipment. Confirm rental / mobilization basis.")
            pt_labour_cost = total_area * pt_lab_rate
            pt_equipment_cost = total_area * pt_equip_rate
        else:
            pt_labour_cost = st.number_input("PT total specialist labour cost (EGP)", 0.0, 1e12, 0.0, 1000.0)
            pt_equipment_cost = st.number_input("PT total equipment cost (EGP)", 0.0, 1e12, 0.0, 1000.0)
    st.caption("PT labour and equipment defaults are deliberately higher than RC to reflect specialist installation and stressing. They are planning allowances, not sourced wage quotations. Edit them to match local contractor offers.")
    st.divider()
    st.markdown("#### Other construction costs")
    other_mode = st.radio("Formwork, accessories, overhead and other costs", ["Automatic percentage of direct materials", "Manual total cost"], horizontal=True)
    d1, d2 = st.columns(2)
    with d1:
        if other_mode == "Automatic percentage of direct materials":
            rc_other_pct = st.number_input("RC other-cost allowance (%)", 0.0, 200.0, 12.0, 1.0)
            rc_other_cost = None
        else:
            rc_other_cost = st.number_input("RC other construction costs (EGP)", 0.0, 1e12, 0.0, 1000.0)
            rc_other_pct = 0.0
    with d2:
        if other_mode == "Automatic percentage of direct materials":
            pt_other_pct = st.number_input("PT other-cost allowance (%)", 0.0, 200.0, 15.0, 1.0)
            pt_other_cost = None
        else:
            pt_other_cost = st.number_input("PT other construction costs (EGP)", 0.0, 1e12, 0.0, 1000.0)
            pt_other_pct = 0.0
    # Material calculations
    missing_prices = []
    if concrete_price is None: missing_prices.append("ready-mix concrete")
    if rebar_price_t is None: missing_prices.append("reinforcing steel")
    if strand_price_t is None: missing_prices.append("PT strands")
    if anch_price is None: missing_prices.append("PT anchorages")
    if duct_price is None: missing_prices.append("PT ducts")
    rc_conc_cost = rc_conc_m3 * (concrete_price or 0)
    pt_conc_cost = pt_conc_m3 * (concrete_price or 0)
    rc_rebar_cost = rc_steel_kg * (rebar_price_t or 0) / 1000
    pt_rebar_cost = pt_bar_kg * (rebar_price_t or 0) / 1000
    pt_strand_cost = pt_strand_kg * (strand_price_t or 0) / 1000
    pt_anc_cost = anchorage_sets * (anch_price or 0)
    pt_duct_cost = duct_m * (duct_price or 0)
    rc_direct_materials = rc_conc_cost + rc_rebar_cost
    pt_direct_materials = pt_conc_cost + pt_rebar_cost + pt_strand_cost + pt_anc_cost + pt_duct_cost
    if other_mode == "Automatic percentage of direct materials":
        rc_other_cost = rc_direct_materials * rc_other_pct / 100
        pt_other_cost = pt_direct_materials * pt_other_pct / 100
    rc_initial = rc_direct_materials + rc_labour_cost + rc_equipment_cost + rc_other_cost
    pt_initial = pt_direct_materials + pt_labour_cost + pt_equipment_cost + pt_other_cost
    cost_breakdown = pd.DataFrame({"Cost component": ["Concrete", "Reinforcing bars", "PT strands", "Anchorages", "Ducts", "Labour", "Equipment", "Other construction"], "RC Flat Slab (EGP)": [rc_conc_cost, rc_rebar_cost, 0, 0, 0, rc_labour_cost, rc_equipment_cost, rc_other_cost], "PT Flat Slab (EGP)": [pt_conc_cost, pt_rebar_cost, pt_strand_cost, pt_anc_cost, pt_duct_cost, pt_labour_cost, pt_equipment_cost, pt_other_cost]})
    st.markdown("#### Estimated initial construction cost")
    m1, m2, m3 = st.columns(3)
    m1.metric("RC initial cost", money(rc_initial))
    m2.metric("PT initial cost", money(pt_initial))
    m3.metric("Difference (RC − PT)", money(rc_initial - pt_initial), delta="PT lower" if pt_initial < rc_initial else "RC lower" if rc_initial < pt_initial else "Equal")
    st.dataframe(cost_breakdown, use_container_width=True, hide_index=True)
    st.bar_chart(cost_breakdown.set_index("Cost component"), y=["RC Flat Slab (EGP)", "PT Flat Slab (EGP)"], use_container_width=True)
    if missing_prices:
        st.warning("Missing material prices: " + ", ".join(missing_prices) + ". Missing prices are temporarily treated as zero in the displayed estimate. Complete the price database before using the total as a final result.")
    if quantity_mode == "Automatic preliminary estimate":
        st.warning("The initial cost currently uses preliminary reinforcement, tendon, duct and anchorage quantity factors. Replace these with final design quantities before presenting the result as a project estimate.")


# -------------------------- life-cycle --------------------------
with tab_lcca:
    st.subheader("Maintenance, repair and life-cycle assumptions")
    st.markdown(
        '<p class="section-intro">Choose automatic estimating rules or enter project-specific annual and periodic costs. Every default can be changed.</p>',
        unsafe_allow_html=True
    )

    maint_mode = st.radio(
        "Routine maintenance method",
        ["Automatic percentage of initial cost", "Manual annual amount"],
        horizontal=True
    )

    e1, e2 = st.columns(2)

    with e1:
        st.markdown("**RC maintenance**")
        if maint_mode == "Automatic percentage of initial cost":
            rc_maint_pct = st.number_input(
                "RC annual maintenance (% of initial cost)",
                0.0, 20.0, 0.50, 0.05
            )
            rc_maint = rc_initial * rc_maint_pct / 100
        else:
            rc_maint = st.number_input(
                "RC annual maintenance (EGP/year)",
                0.0, 1e10, 0.0, 1000.0
            )

    with e2:
        st.markdown("**PT maintenance**")
        if maint_mode == "Automatic percentage of initial cost":
            pt_maint_pct = st.number_input(
                "PT annual maintenance (% of initial cost)",
                0.0, 20.0, 0.45, 0.05,
                help="Illustrative assumption only. PT inspection and maintenance depend on exposure, detailing, waterproofing, corrosion protection and access."
            )
            pt_maint = pt_initial * pt_maint_pct / 100
        else:
            pt_maint = st.number_input(
                "PT annual maintenance (EGP/year)",
                0.0, 1e10, 0.0, 1000.0
            )

    st.caption(
        "The automatic maintenance percentages are editable study assumptions, not code-prescribed maintenance rates. They do not imply PT is maintenance-free or inherently cheaper to maintain."
    )

    st.divider()

    repair_mode = st.radio(
        "Major repair method",
        ["Automatic interval and percentage", "Manual year and amount"],
        horizontal=True
    )

    r1, r2 = st.columns(2)

    with r1:
        st.markdown("**RC major repair**")
        if repair_mode == "Automatic interval and percentage":
            rc_repair_interval = st.number_input(
                "RC repair interval (years; 0 = none)",
                0, int(analysis_years),
                min(25, int(analysis_years)), 1
            )
            rc_repair_pct = st.number_input(
                "RC repair allowance (% of initial cost)",
                0.0, 100.0, 5.0, 0.5
            )
            rc_repair_year = rc_repair_interval
            rc_repair_amount = rc_initial * rc_repair_pct / 100
        else:
            rc_repair_year = st.number_input(
                "RC repair year (0 = none)",
                0, int(analysis_years), 0, 1
            )
            rc_repair_amount = st.number_input(
                "RC repair cost (EGP)",
                0.0, 1e10, 0.0, 1000.0
            )

    with r2:
        st.markdown("**PT major repair**")
        if repair_mode == "Automatic interval and percentage":
            pt_repair_interval = st.number_input(
                "PT repair interval (years; 0 = none)",
                0, int(analysis_years),
                min(25, int(analysis_years)), 1
            )
            pt_repair_pct = st.number_input(
                "PT repair allowance (% of initial cost)",
                0.0, 100.0, 5.0, 0.5
            )
            pt_repair_year = pt_repair_interval
            pt_repair_amount = pt_initial * pt_repair_pct / 100
        else:
            pt_repair_year = st.number_input(
                "PT repair year (0 = none)",
                0, int(analysis_years), 0, 1
            )
            pt_repair_amount = st.number_input(
                "PT repair cost (EGP)",
                0.0, 1e10, 0.0, 1000.0
            )

    st.divider()

    terminal_mode = st.radio(
        "End-of-life and salvage method",
        ["Automatic percentage assumptions", "Manual amounts"],
        horizontal=True
    )

    z1, z2 = st.columns(2)

    with z1:
        st.markdown("**RC terminal values**")
        if terminal_mode == "Automatic percentage assumptions":
            rc_eol_pct = st.number_input(
                "RC demolition allowance (% of initial cost)",
                0.0, 50.0, 2.0, 0.5
            )
            rc_salvage_pct = st.number_input(
                "RC salvage allowance (% of initial cost)",
                0.0, 50.0, 0.0, 0.5
            )
            rc_eol = rc_initial * rc_eol_pct / 100
            rc_salvage = rc_initial * rc_salvage_pct / 100
        else:
            rc_eol = st.number_input(
                "RC end-of-life / demolition cost (EGP)",
                0.0, 1e10, 0.0, 1000.0
            )
            rc_salvage = st.number_input(
                "RC salvage value (EGP)",
                0.0, 1e10, 0.0, 1000.0
            )

    with z2:
        st.markdown("**PT terminal values**")
        if terminal_mode == "Automatic percentage assumptions":
            pt_eol_pct = st.number_input(
                "PT demolition allowance (% of initial cost)",
                0.0, 50.0, 2.0, 0.5
            )
            pt_salvage_pct = st.number_input(
                "PT salvage allowance (% of initial cost)",
                0.0, 50.0, 0.0, 0.5
            )
            pt_eol = pt_initial * pt_eol_pct / 100
            pt_salvage = pt_initial * pt_salvage_pct / 100
        else:
            pt_eol = st.number_input(
                "PT end-of-life / demolition cost (EGP)",
                0.0, 1e10, 0.0, 1000.0
            )
            pt_salvage = st.number_input(
                "PT salvage value (EGP)",
                0.0, 1e10, 0.0, 1000.0
            )

    if terminal_mode == "Automatic percentage assumptions":
        st.caption(
            "Terminal percentages are scenario assumptions only. Use zero salvage unless a defensible recoverable value is documented."
        )

    # Build cost streams, treating repeated interval repairs as recurring events.
    def make_cost_stream(initial, annual, repair_interval, repair_amount, eol, salvage, years):
        costs = [initial] + [annual for _ in range(years)]

        if repair_interval > 0:
            for y in range(repair_interval, years + 1, repair_interval):
                costs[y] += repair_amount

        costs[years] += eol - salvage
        return costs

    rc_stream = make_cost_stream(
        rc_initial, rc_maint, int(rc_repair_year),
        rc_repair_amount, rc_eol, rc_salvage,
        int(analysis_years)
    )

    pt_stream = make_cost_stream(
        pt_initial, pt_maint, int(pt_repair_year),
        pt_repair_amount, pt_eol, pt_salvage,
        int(analysis_years)
    )

    rc_pw = pw_flows(rc_stream, discount)
    pt_pw = pw_flows(pt_stream, discount)

    rc_aw = aw_from_pw(rc_pw, discount, int(analysis_years))
    pt_aw = aw_from_pw(pt_pw, discount, int(analysis_years))

    rc_fw = rc_pw * (1 + discount) ** int(analysis_years)
    pt_fw = pt_pw * (1 + discount) ** int(analysis_years)

    savings = rc_pw - pt_pw

    # Discounted incremental payback: PT compared with RC
    incremental_payback, pt_premium, incremental_results = (
        discounted_incremental_payback(
            rc_stream, pt_stream, discount
        )
    )

    st.markdown("#### Discounted incremental payback")

    p1, p2 = st.columns(2)

    p1.metric(
        "Additional initial PT investment",
        money(max(pt_premium, 0))
    )

    if incremental_payback is not None:
        p2.metric(
            "PT discounted payback period",
            f"{incremental_payback:.2f} years"
        )
        st.success(
            f"PT recovers its additional initial investment "
            f"after approximately {incremental_payback:.2f} years."
        )
    elif pt_premium <= 0:
        p2.metric("PT discounted payback period", "0 years")
        st.info("PT has no additional initial investment.")
    else:
        p2.metric(
            "PT discounted payback period",
            "Not achieved"
        )
        st.warning(
            "PT does not recover its additional initial investment "
            "within the analysis period."
        )

    if incremental_results:
        incremental_df = pd.DataFrame(incremental_results)

        st.markdown("**Cumulative discounted savings from choosing PT**")
        st.line_chart(
            incremental_df.set_index("Year")[
                ["Cumulative Balance (EGP)"]
            ],
            use_container_width=True
        )
        st.dataframe(
            incremental_df,
            use_container_width=True,
            hide_index=True
        )


    st.markdown("#### Life-cycle cost comparison")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("RC life-cycle PW", money(rc_pw))
    k2.metric("PT life-cycle PW", money(pt_pw))
    k3.metric(
        "PW advantage (RC − PT)",
        money(savings),
        delta="PT lower cost" if savings > 0 else "RC lower cost" if savings < 0 else "Equal"
    )
    k4.metric("Equivalent annual saving", money(rc_aw - pt_aw) + "/year")

    result_table = pd.DataFrame({
        "Indicator": [
            "Initial cost",
            "Annual maintenance",
            "PW of life-cycle cost",
            "Equivalent annual cost",
            "Equivalent future worth"
        ],
        "RC Flat Slab (EGP)": [
            rc_initial, rc_maint, rc_pw, rc_aw, rc_fw
        ],
        "PT Flat Slab (EGP)": [
            pt_initial, pt_maint, pt_pw, pt_aw, pt_fw
        ]
    })

    st.dataframe(result_table, use_container_width=True, hide_index=True)

    # Annual cash costs and cumulative discounted totals.
    years = list(range(int(analysis_years) + 1))

    rc_disc = [
        v / ((1 + discount) ** t)
        for t, v in enumerate(rc_stream)
    ]
    pt_disc = [
        v / ((1 + discount) ** t)
        for t, v in enumerate(pt_stream)
    ]

    cum_df = pd.DataFrame({
        "Year": years,
        "RC cumulative discounted cost": pd.Series(rc_disc).cumsum(),
        "PT cumulative discounted cost": pd.Series(pt_disc).cumsum()
    }).set_index("Year")

    annual_df = pd.DataFrame({
        "Year": years,
        "RC annual cost": rc_stream,
        "PT annual cost": pt_stream
    }).set_index("Year")

    g1, g2 = st.columns(2)

    with g1:
        st.markdown("**Cumulative discounted life-cycle cost**")
        st.line_chart(cum_df, use_container_width=True)

    with g2:
        st.markdown("**Annual cost profile**")
        st.line_chart(annual_df, use_container_width=True)

    st.markdown("#### Discount-rate sensitivity")

    sens_rows = []

    for rate_pct in range(4, 16):
        rate = rate_pct / 100
        rc_sensitivity_pw = pw_flows(rc_stream, rate)
        pt_sensitivity_pw = pw_flows(pt_stream, rate)

        sens_rows.append({
            "Discount rate (%)": rate_pct,
            "RC PW (EGP)": rc_sensitivity_pw,
            "PT PW (EGP)": pt_sensitivity_pw,
            "PT advantage (EGP)": rc_sensitivity_pw - pt_sensitivity_pw
        })

    sens = pd.DataFrame(sens_rows).set_index("Discount rate (%)")

    st.line_chart(
        sens[["RC PW (EGP)", "PT PW (EGP)"]],
        use_container_width=True
    )
    st.dataframe(sens.reset_index(), use_container_width=True, hide_index=True)

    st.markdown("#### Optional investment analysis")
    st.caption(
        "Only use this section when the alternatives generate measurable financial benefits or revenues. Cost-only comparisons belong in LCCA; do not interpret a cost-only IRR as meaningful."
    )

    benefit_mode = st.radio(
        "Annual benefit input",
        ["Manual annual benefit", "Assume no separate benefit"],
        horizontal=True
    )

    b1, b2 = st.columns(2)

    with b1:
        rc_benefit = (
            st.number_input(
                "RC annual benefit / revenue (EGP/year)",
                0.0, 1e10, 0.0, 1000.0
            )
            if benefit_mode == "Manual annual benefit" else 0.0
        )

    with b2:
        pt_benefit = (
            st.number_input(
                "PT annual benefit / revenue (EGP/year)",
                0.0, 1e10, 0.0, 1000.0
            )
            if benefit_mode == "Manual annual benefit" else 0.0
        )

    def investment_stream(costs, benefit):
        return [-costs[0]] + [
            benefit - costs[y] for y in range(1, len(costs))
        ]

    rc_inv = investment_stream(rc_stream, rc_benefit)
    pt_inv = investment_stream(pt_stream, pt_benefit)

    invest_rows = []

    for label, flow in [("RC", rc_inv), ("PT", pt_inv)]:
        ir = irr_bisection(flow)

        invest_rows.append({
            "Alternative": label,
            "NPV (EGP)": pw_flows(flow, discount),
            "IRR": f"{ir * 100:.2f}%" if ir is not None else "Not meaningful / no valid root",
            "Simple payback": (
                f"{payback(flow):.2f} years"
                if payback(flow) is not None else "Not achieved"
            ),
            "Discounted payback": (
                f"{payback(flow, discount):.2f} years"
                if payback(flow, discount) is not None else "Not achieved"
            )
        })

    st.dataframe(
        pd.DataFrame(invest_rows),
        use_container_width=True,
        hide_index=True
    )

    if savings > 0:
        st.success(
            "PT has the lower life-cycle present cost by " + money(abs(savings)) + "."
        )
    elif savings < 0:
        st.success(
            "RC has the lower life-cycle present cost by " + money(abs(savings)) + "."
        )
    else:
        st.success(
            "Both alternatives have equal life-cycle present cost under the current assumptions."
        )

    st.warning(
        "These results are only as reliable as the entered quantities and rates. "
        "Automatic rates are estimating assumptions; validate quantities against "
        "the structural model and document sources before drawing conclusions."
    )

# -------------------------- prices --------------------------
with tab_prices:
    st.subheader("Editable material price register")
    st.markdown('<p class="section-intro">Update rates, units, source details and price basis. Changes are saved to prices.csv in the same folder as app.py.</p>', unsafe_allow_html=True)
    edited = st.data_editor(prices, use_container_width=True, num_rows="dynamic", hide_index=True, key="price_editor")
    if st.button("Save price database", type="primary"):
        edited.to_csv("prices.csv", index=False)
        st.success("Price database saved. Reload the app to use the updated rates.")
    st.info("Do not double-count cement, sand and aggregates when the ready-mix concrete rate already includes them. PT anchorage and duct rates currently act as preliminary allowances until supplier quotations are obtained.")

# -------------------------- methodology --------------------------
with tab_method:
    st.subheader("Calculation basis and limitations")
    st.markdown("""
**What the application calculates**
- Concrete volume = total floor area × slab thickness.
- Reinforcement, strands, ducts and anchorage quantities are either entered manually or estimated using editable quantity factors.
- Initial construction cost = direct materials + labour + equipment + other construction allowances.
- Automatic labour and equipment costs = floor area × editable rate per square metre.
- Automatic routine maintenance = initial cost × editable annual percentage.
- Major repairs can be entered manually or estimated at an editable interval and percentage of initial cost.
- Life-cycle PW discounts all year-by-year costs to year zero; AW converts PW to an equivalent annual cost; FW converts PW to the end of the study period.
- NPV, IRR and payback are presented separately as investment indicators and require meaningful benefit / cash-flow assumptions.

**Important engineering controls**
- The floor plan is a grid visualization only; it does not design the structure.
- Automatic reinforcement and tendon quantities are estimating allowances, not code design. Final quantities must come from a checked structural analysis and detailing package.
- PT labour defaults include a higher allowance for specialist installation, stressing, grouting and supervision. Obtain contractor quotations for final pricing.
- Maintenance percentages are scenario assumptions, not code requirements. PT systems are not maintenance-free.
- Confirm anchorage type, strand count, duct geometry, grout, stressing equipment, stressing sequence and specialist contractor scope before finalizing the PT estimate.
- Ensure formwork, shoring, pumping, wastage, testing, supervision, taxes, transport, preliminaries and contingency are included once only.
- Keep the price basis consistent: date, currency, VAT, transport, location and specification.
    """)

    st.caption(f"Project: {project_name} | Currency: EGP | Analysis period: {analysis_years} years | Discount rate: {discount_pct:.2f}%")