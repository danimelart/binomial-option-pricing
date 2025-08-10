import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm

st.set_page_config(page_title="Binomial Tree Option Pricer", layout="wide")

# ------------------ Helper functions ------------------

def black_scholes_price(S, K, T, r, sigma, option_type='call'):
    """Simple Black-Scholes formula for comparison."""
    eps = 1e-12
    sigma = max(sigma, eps)
    T = max(T, eps)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'call':
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def build_binomial_tree(S0, u, d, steps):
    """Return stock price tree as list of lists: stock_tree[t][i]"""
    stock_tree = []
    for t in range(steps + 1):
        level = []
        for i in range(t + 1):
            price = S0 * (u ** i) * (d ** (t - i))
            level.append(price)
        stock_tree.append(level)
    return stock_tree


def price_option_binomial(S0, K, r, sigma, T, steps, option_type='call', american=False):
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    # risk-neutral probability
    disc = np.exp(-r * dt)
    p = (np.exp(r * dt) - d) / (u - d)

    # Build stock price tree
    stock = build_binomial_tree(S0, u, d, steps)

    # terminal option values
    option = [None] * (steps + 1)
    option_vals = []
    terminal = []
    for i, S_T in enumerate(stock[-1]):
        if option_type == 'call':
            terminal.append(max(0.0, S_T - K))
        else:
            terminal.append(max(0.0, K - S_T))
    option = terminal.copy()
    option_vals.append(option.copy())

    # Backward induction
    for t in range(steps - 1, -1, -1):
        next_option = []
        for i in range(t + 1):
            cont = disc * (p * option[i + 1] + (1 - p) * option[i])
            if american:
                exercise = (stock[t][i] - K) if option_type == 'call' else (K - stock[t][i])
                val = max(cont, exercise, 0.0)
            else:
                val = max(cont, 0.0)
            next_option.append(val)
        option = next_option
        option_vals.append(option.copy())

    # option_vals currently from terminal to root; reverse for convenience
    option_vals = option_vals[::-1]

    return {
        'S_tree': stock,
        'option_tree': option_vals,
        'price': option[0],
        'u': u,
        'd': d,
        'p': p,
        'dt': dt
    }


def tree_to_dataframe(tree):
    """Flatten tree (list of lists) to dataframe with columns: t, node, stock, option"""
    S_tree = tree['S_tree']
    O_tree = tree['option_tree']
    rows = []
    for t, (S_level, O_level) in enumerate(zip(S_tree, O_tree)):
        for i, (S_val, O_val) in enumerate(zip(S_level, O_level)):
            rows.append({'t': t, 'node': i, 'S': S_val, 'Option': O_val})
    return pd.DataFrame(rows)


def plot_tree(tree, show='option'):
    S_tree = tree['S_tree']
    O_tree = tree['option_tree']
    steps = len(S_tree) - 1

    # compute coordinates
    xs = []
    ys = []
    texts = []
    marker_vals = []
    for t in range(steps + 1):
        level = S_tree[t]
        n = len(level)
        for i, S_val in enumerate(level):
            xs.append(t)
            # center levels vertically
            ys.append(i - (n - 1) / 2)
            if show == 'option':
                texts.append(f"t={t}, node={i}<br>S={S_val:.2f}<br>Option={O_tree[t][i]:.2f}")
                marker_vals.append(O_tree[t][i])
            else:
                texts.append(f"t={t}, node={i}<br>S={S_val:.2f}")
                marker_vals.append(S_val)

    # edges
    edge_x = []
    edge_y = []
    for t in range(steps):
        for i in range(t + 1):
            x0, y0 = t, i - (t) / 2
            x1, y1 = t + 1, i - (t + 1) / 2
            x2, y2 = t + 1, (i + 1) - (t + 1) / 2
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]
            edge_x += [x0, x2, None]
            edge_y += [y0, y2, None]

    fig = go.Figure()
    # edges
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode='lines', line=dict(color='lightgrey'), hoverinfo='none'))
    # nodes
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode='markers+text', marker=dict(size=18, color=marker_vals, showscale=True),
        text=[f"{v:.2f}" for v in marker_vals], textposition='top center', hovertext=texts, hoverinfo='text'
    ))

    fig.update_layout(
        title='Binomial Tree (nodes show {})'.format('Option values' if show == 'option' else 'Stock prices'),
        xaxis=dict(title='Time step', tickmode='linear'),
        yaxis=dict(visible=False),
        height=600,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig


# ------------------ Streamlit UI ------------------
st.title("Binomial Option Pricing Tree — Interactive Visualiser")
st.markdown("""
This app builds a recombining binomial tree for the underlying stock and computes option prices by backward induction.
- Use the sliders and inputs to change parameters.
- Toggle between European and American style, and show either stock or option values on the nodes.
""")

with st.sidebar:
    st.header("Parameters")
    S0 = st.number_input("Current stock price S0", min_value=0.01, value=100.0, step=1.0)
    K = st.number_input("Strike price K", min_value=0.01, value=100.0, step=1.0)
    T = st.number_input("Time to maturity (years)", min_value=0.001, value=1.0, step=0.01)
    r = st.number_input("Risk-free rate (annual decimal)", min_value=0.0, max_value=1.0, value=0.01, step=0.001, format="%.3f")
    sigma = st.number_input("Volatility (annual decimal)", min_value=0.0001, max_value=5.0, value=0.2, step=0.01, format="%.2f")
    steps = st.slider("Number of binomial steps", min_value=1, max_value=200, value=20)
    option_type = st.radio("Option type", ["call", "put"]) 
    american = st.checkbox("American option (allow early exercise)", value=False)
    show = st.radio("Show on nodes", ["option", "stock"]) 
    compare_bs = st.checkbox("Show Black–Scholes price for comparison (European only)", value=True)

# compute
result = price_option_binomial(S0, K, r, sigma, T, steps, option_type=option_type, american=american)
price = result['price']

col1, col2 = st.columns([2, 1])
with col1:
    st.subheader(f"Binomial { 'American' if american else 'European' } {option_type.title()} Price: {price:.4f}")
    fig = plot_tree(result, show=show)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Model info")
    st.write(f"up factor u = {result['u']:.4f}")
    st.write(f"down factor d = {result['d']:.4f}")
    st.write(f"risk-neutral p = {result['p']:.4f}")
    st.write(f"dt = {result['dt']:.4f}")

    if compare_bs and not american:
        bs_price = black_scholes_price(S0, K, T, r, sigma, option_type=option_type)
        st.write(f"Black–Scholes price: {bs_price:.4f}")
        st.write(f"Difference (Binomial - BS): {price - bs_price:.4f}")

    st.markdown("---")
    st.markdown("### Export")
    df_tree = tree_to_dataframe(result)
    csv = df_tree.to_csv(index=False).encode('utf-8')
    st.download_button("Download tree as CSV", data=csv, file_name='binomial_tree.csv', mime='text/csv')

st.markdown("---")
st.caption("Built with Streamlit — Binomial tree visualiser. Adjust steps to see convergence toward Black–Scholes for European options.")
