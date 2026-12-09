
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

import abm_indonesia as A
import dashboard_engine as E


# ---------------------------------------------------------
# 1. Dashboard configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="ABM Indonesia Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Indonesian Economic ABM Dashboard")
st.caption(
    "Agent-Based Economic Model for Indonesia, "
    "adapted from Poledna et al. (2023)."
)


# ---------------------------------------------------------
# 2. Load Indonesian historical data
# ---------------------------------------------------------

@st.cache_data
def load_historical_data():
    return A.load_data()


df = load_historical_data()

# Use quarters with valid GDP and inflation observations.
valid_dates = df.dropna(subset=["Y", "pi"]).index

quarter_options = [
    f"{date.year}Q{date.quarter}"
    for date in valid_dates
]

quarter_to_date = {
    f"{date.year}Q{date.quarter}": date
    for date in valid_dates
}


# ---------------------------------------------------------
# 3. Sidebar: simulation settings
# ---------------------------------------------------------

st.sidebar.title("Simulation Settings")

origin_label = st.sidebar.selectbox(
    "Starting quarter",
    quarter_options,
    index=len(quarter_options) - 1
)

origin = quarter_to_date[origin_label]

horizon = st.sidebar.slider(
    "Forecast horizon (quarters)",
    min_value=1,
    max_value=12,
    value=8
)

n_mc = st.sidebar.slider(
    "Monte Carlo simulations",
    min_value=3,
    max_value=100,
    value=20
)

seed = st.sidebar.number_input(
    "Random seed",
    min_value=0,
    max_value=1000000,
    value=42
)


# ---------------------------------------------------------
# 4. Sidebar: Indonesian model parameters
# ---------------------------------------------------------

st.sidebar.subheader("Model Parameters")

with st.sidebar.expander("Production and labour"):

    capacity_util = st.slider(
        "Capacity utilisation",
        0.60, 1.00, float(E.BASE_PARAM["capacity_util"]),
        step=0.01
    )

    stock_adjust = st.slider(
        "Stock adjustment",
        0.0, 1.0, float(E.BASE_PARAM["stock_adjust"]),
        step=0.05
    )

    workers = st.number_input(
        "Number of workers",
        min_value=100,
        max_value=1000,
        value=int(E.BASE_PARAM["workers"]),
        step=50
    )

    inactive = st.number_input(
        "Inactive households",
        min_value=0,
        max_value=1000,
        value=int(E.BASE_PARAM["inactive"]),
        step=25
    )

    unemployment_rate = st.slider(
        "Initial unemployment rate",
        0.01, 0.20,
        float(E.BASE_PARAM["unemployment_rate"]),
        step=0.005
    )


with st.sidebar.expander("Taxes and households"):

    tau_VAT = st.slider(
        "VAT rate",
        0.0, 0.30, float(E.BASE_PARAM["tau_VAT"]),
        step=0.01
    )

    tau_FIRM = st.slider(
        "Corporate tax",
        0.0, 0.40, float(E.BASE_PARAM["tau_FIRM"]),
        step=0.01
    )

    tau_INC = st.slider(
        "Income tax",
        0.0, 0.30, float(E.BASE_PARAM["tau_INC"]),
        step=0.01
    )

    theta_DIV = st.slider(
        "Dividend distribution ratio",
        0.0, 1.0, float(E.BASE_PARAM["theta_DIV"]),
        step=0.05
    )

    theta_UB = st.slider(
        "Unemployment benefit ratio",
        0.0, 1.0, float(E.BASE_PARAM["theta_UB"]),
        step=0.05
    )


with st.sidebar.expander("Monetary policy"):

    mu = st.slider(
        "Credit risk premium",
        0.0, 0.05, float(E.BASE_PARAM["mu"]),
        step=0.001
    )

    pi_star = st.slider(
        "Inflation target (quarterly)",
        0.0, 0.02, float(E.BASE_PARAM["pi_star"]),
        step=0.001
    )


# Collect the parameters changed by the user.
param_over = {
    "capacity_util": capacity_util,
    "stock_adjust": stock_adjust,
    "workers": int(workers),
    "inactive": int(inactive),
    "unemployment_rate": unemployment_rate,
    "tau_VAT": tau_VAT,
    "tau_FIRM": tau_FIRM,
    "tau_INC": tau_INC,
    "theta_DIV": theta_DIV,
    "theta_UB": theta_UB,
    "mu": mu,
    "pi_star": pi_star
}


# ---------------------------------------------------------
# 5. Sidebar: economic shock scenario
# ---------------------------------------------------------

st.sidebar.subheader("Economic Shock Scenario")

shock_on = st.sidebar.toggle(
    "Activate shock scenario",
    value=False
)

consumption_drop = st.sidebar.slider(
    "Consumption reduction (%)",
    0, 50, 10
)

export_drop = st.sidebar.slider(
    "Export reduction (%)",
    0, 50, 10
)

shock_duration = st.sidebar.slider(
    "Shock duration (quarters)",
    1, 8, 2
)

shock_cfg = {
    "on": shock_on,
    "duration": shock_duration,
    "consumption_drop": consumption_drop / 100,
    "export_drop": export_drop / 100
}


# ---------------------------------------------------------
# 6. Run the Indonesian ABM
# ---------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=10)
def run_simulation(params, start_date, forecast_horizon,
                   simulations, random_seed, shock):

    return E.run(
        param_over=params,
        origin=start_date,
        horizon=forecast_horizon,
        n_mc=simulations,
        seed=random_seed,
        shock_cfg=shock
    )


with st.spinner("Running Indonesian ABM simulations..."):

    baseline = run_simulation(
        param_over,
        str(origin.date()),
        horizon,
        n_mc,
        int(seed),
        None
    )

    scenario = None

    if shock_on:
        scenario = run_simulation(
            param_over,
            str(origin.date()),
            horizon,
            n_mc,
            int(seed),
            shock_cfg
        )


# ---------------------------------------------------------
# 7. Prepare forecast results
# ---------------------------------------------------------

forecast_dates = pd.date_range(
    start=origin + pd.offsets.QuarterBegin(
        1, startingMonth=1
    ),
    periods=horizon,
    freq="QS"
)


def summarize_results(results):

    grouped = results.groupby("t")

    summary = pd.DataFrame(index=forecast_dates)

    # GDP_idx is a multiplier relative to the initial GDP.
    summary["GDP"] = grouped["GDP_idx"].mean().values * 100

    summary["GDP_P10"] = (
        grouped["GDP_idx"].quantile(0.10).values * 100
    )

    summary["GDP_P90"] = (
        grouped["GDP_idx"].quantile(0.90).values * 100
    )

    # Inflation is quarterly, displayed as percentage.
    summary["Inflation"] = grouped["pi"].mean().values * 100

    # Interest rate is converted to annual percentage.
    summary["Interest Rate"] = grouped["r"].mean().values * 400

    summary["Unemployment"] = grouped["unemp"].mean().values * 100

    return summary


baseline_summary = summarize_results(baseline)

scenario_summary = (
    summarize_results(scenario)
    if scenario is not None
    else None
)


# ---------------------------------------------------------
# 8. Dashboard tabs
# ---------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "Economic Forecast",
    "Shock Scenario",
    "Model Parameters",
    "Formulas and Calculations"
])


# =========================================================
# TAB 1: ECONOMIC FORECAST
# =========================================================

with tab1:

    st.header("Economic Forecast")

    st.write(
        f"Forecast starting from **{origin_label}**, "
        f"covering **{horizon} quarters**."
    )

    final_gdp = baseline_summary["GDP"].iloc[-1]

    first_gdp = 100.0

    gdp_growth = final_gdp - first_gdp

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Final GDP Index",
        f"{final_gdp:.2f}"
    )

    c2.metric(
        "GDP Change",
        f"{gdp_growth:+.2f}%"
    )

    c3.metric(
        "Average Inflation",
        f"{baseline_summary['Inflation'].mean():.2f}% / quarter"
    )

    c4.metric(
        "Average Unemployment",
        f"{baseline_summary['Unemployment'].mean():.2f}%"
    )

    st.subheader("GDP Forecast")

    historical = df.loc[:origin, "Y"].dropna()

    historical_index = historical / historical.iloc[-1] * 100

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=historical_index.index,
        y=historical_index.values,
        name="Historical GDP",
        mode="lines"
    ))

    fig.add_trace(go.Scatter(
        x=baseline_summary.index,
        y=baseline_summary["GDP"],
        name="Forecast GDP",
        mode="lines+markers"
    ))

    fig.add_trace(go.Scatter(
        x=baseline_summary.index,
        y=baseline_summary["GDP_P90"],
        name="P90",
        line=dict(width=0),
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=baseline_summary.index,
        y=baseline_summary["GDP_P10"],
        name="GDP simulation range (P10-P90)",
        fill="tonexty",
        line=dict(width=0)
    ))

    fig.update_layout(
        xaxis_title="Quarter",
        yaxis_title="GDP Index (starting GDP = 100)",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Other Economic Indicators")

    fig2 = go.Figure()

    for column in [
        "Inflation",
        "Interest Rate",
        "Unemployment"
    ]:

        fig2.add_trace(go.Scatter(
            x=baseline_summary.index,
            y=baseline_summary[column],
            name=column,
            mode="lines+markers"
        ))

    fig2.update_layout(
        xaxis_title="Quarter",
        yaxis_title="Percentage",
        hovermode="x unified"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Forecast Data")

    st.dataframe(
        baseline_summary.round(4),
        use_container_width=True
    )

    st.download_button(
        "Download Forecast CSV",
        baseline_summary.to_csv().encode("utf-8"),
        file_name="indonesia_abm_forecast.csv",
        mime="text/csv"
    )


# =========================================================
# TAB 2: SHOCK SCENARIO
# =========================================================

with tab2:

    st.header("Economic Shock Scenario")

    if scenario_summary is None:

        st.info(
            "Activate the shock scenario from the sidebar "
            "to compare baseline and shock results."
        )

    else:

        st.write(
            "This scenario reduces household consumption "
            "and exports for the selected number of quarters."
        )

        comparison = pd.DataFrame({
            "Baseline GDP": baseline_summary["GDP"],
            "Shock GDP": scenario_summary["GDP"]
        })

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=comparison.index,
            y=comparison["Baseline GDP"],
            name="Baseline"
        ))

        fig.add_trace(go.Scatter(
            x=comparison.index,
            y=comparison["Shock GDP"],
            name="Shock Scenario"
        ))

        fig.update_layout(
            title="GDP: Baseline vs Shock Scenario",
            xaxis_title="Quarter",
            yaxis_title="GDP Index (starting GDP = 100)"
        )

        st.plotly_chart(fig, use_container_width=True)

        difference = (
            scenario_summary["GDP"].iloc[-1]
            - baseline_summary["GDP"].iloc[-1]
        )

        st.metric(
            "Final GDP difference",
            f"{difference:+.2f} index points"
        )

        st.dataframe(
            comparison.round(4),
            use_container_width=True
        )


# =========================================================
# TAB 3: MODEL PARAMETERS
# =========================================================

with tab3:

    st.header("Indonesian ABM Parameters")

    st.write(
        "The table below displays the model's original "
        "parameter values. Values changed in the sidebar "
        "are applied to the current simulation."
    )

    parameter_table = pd.DataFrame([
        {
            "Parameter": key,
            "Original Value": str(value),
            "Current Dashboard Value": str(
                param_over.get(key, value)
            )
        }
        for key, value in E.BASE_PARAM.items()
    ])

    st.dataframe(
        parameter_table,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Economic Sectors")

    st.write(A.SECTORS)

    st.subheader("Historical Data")

    st.dataframe(
        df.tail(10),
        use_container_width=True
    )

    st.caption(
        "Note: Some model parameters, including the input-output "
        "matrix and sectoral demand shares, are illustrative "
        "starting assumptions and require further calibration "
        "against Indonesian statistical data."
    )


# =========================================================
# TAB 4: FORMULAS AND CALCULATIONS
# =========================================================

with tab4:

    st.header("Indonesian ABM: Formulas and Calculations")

    st.write(
        "This section explains the main mathematical relationships "
        "implemented in the Indonesian Agent-Based Model. "
        "The model operates quarterly and represents three sectors: "
        "Agriculture, Industry, and Services."
    )

    st.info(
        "The equations below describe the implemented model. "
        "Some parameters and sectoral coefficients are illustrative "
        "adaptations and require further calibration using Indonesian data."
    )

    # -----------------------------------------------------
    # 1. EXPECTATIONS
    # -----------------------------------------------------

    st.subheader("1. Economic Expectations")

    st.markdown(
        """
        The model estimates expectations of economic growth and inflation
        using autoregressive models of order one (AR(1)).
        """
    )

    st.markdown("**AR(1) estimation**")

    
    st.latex(
        r"x_t = \alpha x_{t-1} + \beta + \varepsilon_t"
    )

    st.latex(
        r"\widehat{\log Y_t} = "
        r"\alpha_Y \log Y_{t-1} + \beta_Y + \varepsilon_t^Y"
    )

    st.latex(
        r"\gamma_t^e = "
        r"\exp(\widehat{\log Y_t}-\log Y_{t-1})-1"
    )

    st.latex(
        r"\widehat{\pi_t} = "
        r"\alpha_\pi\pi_{t-1}+\beta_\pi+\varepsilon_t^\pi"
    )

    st.latex(
        r"\pi_t^e = \exp(\widehat{\pi_t})-1"
    )

    st.caption(
        "The model estimates AR(1) coefficients from historical observations "
        "and adds a random innovation drawn using the estimated residual "
        "standard deviation."
    )

    st.divider()

    # -----------------------------------------------------
    # 2. FIRM DECISIONS AND PRICING
    # -----------------------------------------------------

    st.subheader("2. Firm Decisions and Price Setting")

    st.markdown(
        """
        Firms adjust their desired output according to expected economic
        growth. They then calculate production costs and determine prices.
        """
    )

    st.markdown("**Desired output**")

    st.latex(
        r"Q_{s,t}^{s} = Q_{s,t-1}^{d}(1+\gamma_t^e)"
    )

    st.markdown("**Unit labour cost**")

    st.latex(
        r"UC_{s,t}^{L} = "
        r"\frac{\bar{w}_s(1+\tau_{SIF})P_{HH}(1+\pi_t^e)}"
        r"{\bar{\alpha}_s}"
    )

    st.markdown("**Unit intermediate-material cost**")

    st.latex(
        r"UC_{s,t}^{M} = "
        r"\frac{\sum_g a_{g,s}P_g(1+\pi_t^e)}{\beta_s}"
    )

    st.markdown("**Unit capital cost**")

    st.latex(
        r"UC_{s,t}^{K} = "
        r"\frac{\delta_s}{\kappa_s}P_{CF}(1+\pi_t^e)"
    )

    st.markdown("**Firm selling price**")

    st.latex(
        r"P_{s,t} = "
        r"UC_{s,t}^{L}+UC_{s,t}^{M}+UC_{s,t}^{K}"
        r"+(\tau_Y+\tau_K+\bar{\pi}_s)"
        r"P_{s,t-1}(1+\pi_t^e)"
    )

    st.caption(
        "The model uses labour, intermediate materials, capital, "
        "and a target operating margin to calculate firm prices."
    )

    st.divider()

    # -----------------------------------------------------
    # 3. LABOUR MARKET AND PRODUCTION
    # -----------------------------------------------------

    st.subheader("3. Labour Market and Production")

    st.markdown(
        """
        Firms determine their desired number of workers based on expected
        output and labour productivity. Workers are then allocated to
        vacancies, subject to the available labour force.
        """
    )

    st.markdown("**Desired employment**")

    st.latex(
        r"N_{s,t}^{d} = "
        r"\max\left(1,\operatorname{round}"
        r"\left(\frac{Q_{s,t}^{s}}{\bar{\alpha}_s}\right)\right)"
    )

    st.markdown("**Production constraints**")
    
    # Production capacity
    st.latex(
        r"Cap_{s,t} = "
        r"\min\left("
        r"Q_{s,t}^{s},"
        r"\beta_s M_{s,t},"
        r"\kappa_s K_{s,t}"
        r"\right)"
    )

    # Labour effort adjustment
    st.latex(
        r"Effort_{s,t} = "
        r"\min\left("
        r"1.5,"
        r"\frac{Cap_{s,t}}{\max(N_{s,t}\bar{\alpha}_s,10^{-9})}"
        r"\right)"
    )

    # Adjusted labour productivity
    st.latex(
        r"\alpha_{s,t} = "
        r"\bar{\alpha}_s \times Effort_{s,t}"
    )

    # Actual production
    st.latex(
        r"Y_{s,t} = "
        r"\min\left("
        r"Cap_{s,t},"
        r"\alpha_{s,t}N_{s,t}"
        r"\right)"
    )

    st.markdown("**Effective labour productivity**")

    st.latex(
            r"\alpha_{s,t} = "
            r"\bar{\alpha}_s \times \text{effort}_{s,t}"
    )

    st.markdown(
        """
        Production is constrained by desired output, intermediate-material
        availability, productive capital, and available labour. This is
        the model's Leontief-style production constraint.
        """
    )

    st.caption(
        "Production is constrained by desired output, available "
        "intermediate materials, and available capital. Labour "
        "productivity adjusts according to the effort required "
        "to utilize available production capacity."
    )

    st.divider()

    # -----------------------------------------------------
    # 4. HOUSEHOLD AND FINAL DEMAND
    # -----------------------------------------------------

    st.subheader("4. Household Income and Final Demand")

    st.markdown(
        """
        Household income comes from wages, transfers, and distributed
        firm profits. Expected disposable income determines household
        consumption and household investment demand.
        """
    )

    st.markdown("**Expected disposable household income**")

    # Expected income of workers
    st.latex(
        r"Y_{h,t}^{w,e} = "
        r"\left[w_{h,t}^{net}+sb_{other}\right]"
        r"P_{HH}(1+\pi_t^e)"
    )

    # Expected income of inactive households
    st.latex(
        r"Y_{h,t}^{inactive,e} = "
        r"(sb_{inact}+sb_{other})P_{HH}(1+\pi_t^e)"
    )

    # Expected income of investors
    st.latex(
        r"Y_{h,t}^{invest,e} = "
        r"\theta_{DIV}(1-\tau_{INC})(1-\tau_{FIRM})"
        r"\max(0,\Pi_{s,t}(1+\gamma_t^e)(1+\pi_t^e))"
        r"+sb_{other}P_{HH}(1+\pi_t^e)"
    )

    st.markdown("**Household consumption demand**")

    st.latex(
        r"C_{h,t}^{d} = "
        r"\frac{\psi Y_{h,t}^{e}}{1+\tau_{VAT}}"
    )

    st.markdown("**Household investment demand**")

    st.latex(
        r"I_{h,t}^{d} = "
        r"\frac{\psi_H Y_{h,t}^{e}}{1+\tau_{CF}}"
    )

    st.markdown("**Firm investment demand**")

    st.latex(
        r"I_{s,t}^{d} = "
        r"\frac{\delta_s}{\kappa_s}Q_{s,t}^{s}"
    )

    st.markdown("**Intermediate-material replenishment**")
    
    st.latex(
        r"D_{s,t}^{M} = "
        r"\frac{Q_{s,t}^{s}}{\beta_s}"
        r"+\lambda_M\max\left("
        r"0,"
        r"\frac{Q_{s,t}^{s}}{\beta_s u_{capacity}}"
        r"-M_{s,t}"
        r"\right)"
    )

    st.caption(
        "Expected household income is calculated separately for "
        "workers, inactive households, and investors. Consumption "
        "and household investment demand are determined using "
        "calibrated propensities. Firms also plan investment and "
        "intermediate-material purchases based on desired output "
        "and their existing inventories."
    )

    st.divider()

    # -----------------------------------------------------
    # 5. INVENTORY AND CAPITAL
    # -----------------------------------------------------

    st.subheader("5. Inventory and Capital Accumulation")

    st.markdown("**Intermediate-material inventory**")

    st.latex(
        r"M_{s,t+1} = "
        r"M_{s,t} - \frac{Y_{s,t}}{\beta_s}"
        r"+D_{s,t}^{M,actual}"
    )

    st.markdown("**Capital accumulation**")

    st.latex(
        r"K_{s,t+1} = "
        r"K_{s,t} - \delta_s K_{s,t}"
        r"+I_{s,t}^{actual}"
    )

    st.markdown("**Unsold output and inventory**")

    st.latex(
        r"S_{s,t} = "
        r"S_{s,t-1}+Y_{s,t}-Q_{s,t}^{sold}"
    )

    st.caption(
        "The model tracks intermediate-material inventories, productive "
        "capital, and finished-goods inventories. Actual purchases and "
        "sales may differ from planned demand because transactions depend "
        "on the availability of goods in the market."
    )

    st.divider()

    # -----------------------------------------------------
    # 6. PRICES AND INFLATION
    # -----------------------------------------------------

    st.markdown("### 6. Price Indices and Inflation")

    st.markdown("**Aggregate price level**")
    st.latex(
        r"P_t = \sum_s \omega_s P_{s,t}"
    )

    st.markdown("**Inflation rate**")
    st.latex(
        r"\pi_t = \frac{P_t-P_{t-1}}{P_{t-1}}"
    )

    st.markdown("**Expected inflation**")
    st.latex(
        r"\pi_t^e = \exp(\widehat{\pi_t})-1"
    )

    st.caption(
        "The aggregate price level combines sectoral prices using "
        "sector weights. Inflation measures the percentage change "
        "in the aggregate price level, while expected inflation "
        "is based on the model's inflation expectations."
    )

    st.divider()

    # -----------------------------------------------------
    # 7. FIRM PROFITS
    # -----------------------------------------------------

    st.markdown("### 7. Government and Foreign Sector")

    st.markdown("**Government demand**")
    st.latex(
        r"G_t^d = b_G Y_t^e"
    )

    st.markdown("**Export demand**")
    st.latex(
        r"X_t^d = b_X Y_t^{*}"
    )

    st.markdown("**Import demand**")
    st.latex(
        r"M_t^d = b_M Y_t^e"
    )

    st.markdown("**Net exports**")
    st.latex(
        r"NX_t = X_t - M_t"
    )

    st.markdown("**GDP expenditure identity**")
    st.latex(
        r"GDP_t = C_t + I_t + G_t + X_t - M_t"
    )

    st.caption(
        "The government and foreign sectors contribute to aggregate "
        "demand through public spending, exports, and imports. Net "
        "exports represent the difference between exports and imports. "
        "The expenditure identity summarizes the components of GDP."
    )

    st.divider()

    # -----------------------------------------------------
    # 8. MONETARY POLICY
    # -----------------------------------------------------

    st.subheader("8. Monetary Policy: Taylor Rule")

    st.markdown(
        """
        The Indonesian adaptation uses a domestic Taylor-rule specification.
        The policy rate responds to domestic inflation and real economic
        growth rather than euro-area variables.
        """
    )

    st.latex(
        r"""
        \begin{aligned}
        r_t = \max\Bigg(0,\;&
        \rho r_{t-1} + (1-\rho)\Big[
        r^* + \pi^* \
        &+ \xi_\pi(\pi_t-\pi^*)
        + \xi_g\gamma_t
        \Big]\Bigg)
        \end{aligned}
        """
    )

    st.markdown(
        """
        Where:
        - r is the policy interest rate.
        - r* is the estimated equilibrium real interest rate.
        - pi* is the quarterly inflation target.
        - xi_pi measures the response to deviations from the inflation target.
        - xi_g measures the response to domestic economic growth.
        - rho controls interest-rate smoothing.
        """
    )

    st.divider()

    # -----------------------------------------------------
    # 9. MONTE CARLO SIMULATION
    # -----------------------------------------------------

    st.subheader("9. Monte Carlo Simulation")

    st.markdown(
        """
        The dashboard runs multiple simulations using different random
        draws. The forecast displays the average outcome and the 10th
        and 90th percentiles of the simulated GDP index.
        """
    )

    st.latex(
        r"\overline{GDP}_t = "
        r"\frac{1}{N}\sum_{i=1}^{N}GDP_{i,t}"
    )

    st.latex(
        r"P_{10,t} = Q_{0.10}(GDP_{1,t},\ldots,GDP_{N,t})"
    )

    st.latex(
        r"P_{90,t} = Q_{0.90}(GDP_{1,t},\ldots,GDP_{N,t})"
    )

    st.caption(
        "The dashboard uses the mean GDP index and the 10th and 90th "
        "percentiles to summarize forecast uncertainty."
    )

    st.divider()

    st.subheader("Important Model Adaptations")

    st.markdown(
        """
        The Indonesian implementation differs from the original Austrian
        application in several important ways:

        1. It represents three sectors: Agriculture, Industry, and Services.
        2. It uses Indonesian historical macroeconomic data.
        3. It applies a domestic monetary-policy rule.
        4. It introduces a simplified labour-force growth mechanism.
        5. It uses representative agents rather than a one-to-one
           representation of every individual firm and household.
        6. Some input-output coefficients, demand shares, and effective
           tax rates are illustrative assumptions that still require
           empirical calibration.
        """
    )


# ---------------------------------------------------------
# 9. Footer
# ---------------------------------------------------------

st.divider()

st.caption(
    "Indonesian ABM Dashboard | Based on a simplified "
    "adaptation of Poledna et al. (2023)."
)
