"""
Visualization Module
====================
This module contains functions for generating interactive Plotly charts
for portfolio analytics visualization.

All charts use a dark theme for a modern, professional appearance.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import stats
from typing import Dict, Tuple


# ============================================================================
# THEME CONFIGURATION
# ============================================================================
# Dark theme color palette for consistent, professional appearance
COLORS = {
    "background": "#0e1117",
    "paper": "#1a1f2e",
    "text": "#fafafa",
    "grid": "#2d3748",
    "portfolio": "#00d4aa",      # Teal/cyan for portfolio
    "benchmark": "#ff6b6b",       # Coral red for benchmark
    "positive": "#00d4aa",
    "negative": "#ff6b6b",
    "accent1": "#667eea",         # Purple
    "accent2": "#f093fb",         # Pink
    "accent3": "#4fd1c5",         # Teal
    "accent4": "#ffd93d",         # Gold
}

# Plotly layout template for dark theme
LAYOUT_TEMPLATE = {
    "paper_bgcolor": COLORS["paper"],
    "plot_bgcolor": COLORS["background"],
    "font": {"color": COLORS["text"], "family": "Inter, sans-serif"},
    "xaxis": {
        "gridcolor": COLORS["grid"],
        "zerolinecolor": COLORS["grid"],
    },
    "yaxis": {
        "gridcolor": COLORS["grid"],
        "zerolinecolor": COLORS["grid"],
    },
    "margin": {"t": 50, "b": 50, "l": 60, "r": 30},
}


def apply_dark_theme(fig: go.Figure) -> go.Figure:
    """Apply consistent dark theme styling to any Plotly figure."""
    fig.update_layout(**LAYOUT_TEMPLATE)
    return fig


# ============================================================================
# CHART FUNCTIONS
# ============================================================================

def create_cumulative_returns_chart(cumulative_returns: pd.DataFrame) -> go.Figure:
    """
    Create an area chart showing cumulative returns over time.
    
    Args:
        cumulative_returns: DataFrame with 'Portfolio' and 'Benchmark' columns
        
    Financial Logic:
        This chart shows the growth of $1 invested at the start.
        Comparing to benchmark helps assess relative performance.
        Area fill makes it easy to see periods of outperformance/underperformance.
    """
    fig = go.Figure()
    
    # Portfolio line with gradient fill
    fig.add_trace(go.Scatter(
        x=cumulative_returns.index,
        y=cumulative_returns["Portfolio"] * 100,  # Convert to percentage
        mode="lines",
        name="Portfolio",
        line={"color": COLORS["portfolio"], "width": 2.5},
        fill="tozeroy",
        fillcolor=f"rgba(0, 212, 170, 0.15)",  # Semi-transparent teal
        hovertemplate="<b>Portfolio</b><br>Date: %{x}<br>Return: %{y:.2f}%<extra></extra>"
    ))
    
    # Benchmark line
    fig.add_trace(go.Scatter(
        x=cumulative_returns.index,
        y=cumulative_returns["Benchmark"] * 100,
        mode="lines",
        name="Benchmark",
        line={"color": COLORS["benchmark"], "width": 2, "dash": "dot"},
        hovertemplate="<b>Benchmark</b><br>Date: %{x}<br>Return: %{y:.2f}%<extra></extra>"
    ))
    
    # Zero line for reference
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["grid"], line_width=1)
    
    fig.update_layout(
        title={"text": "Cumulative Returns", "font": {"size": 18}},
        xaxis_title="Date",
        yaxis_title="Cumulative Return (%)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        hovermode="x unified"
    )
    
    return apply_dark_theme(fig)


def create_correlation_heatmap(correlation_matrix: pd.DataFrame) -> go.Figure:
    """
    Create an annotated heatmap showing asset correlations.
    
    Financial Logic:
        Correlation matrix is fundamental to portfolio construction.
        - High positive correlations (red) = assets move together, less diversification
        - Low/negative correlations (blue) = better diversification potential
        
        Diagonal is always 1.0 (asset correlates perfectly with itself).
    """
    # Create text annotations for the heatmap
    text_annotations = np.round(correlation_matrix.values, 2).astype(str)
    
    fig = go.Figure(data=go.Heatmap(
        z=correlation_matrix.values,
        x=correlation_matrix.columns,
        y=correlation_matrix.index,
        colorscale=[
            [0.0, "#667eea"],    # Low correlation: purple
            [0.5, "#1a1f2e"],    # Zero correlation: dark
            [1.0, "#ff6b6b"]     # High correlation: coral
        ],
        zmin=-1,
        zmax=1,
        text=text_annotations,
        texttemplate="%{text}",
        textfont={"size": 14, "color": COLORS["text"]},
        hovertemplate="<b>%{x} × %{y}</b><br>Correlation: %{z:.3f}<extra></extra>",
        colorbar={
            "title": {"text": "ρ", "font": {"size": 14}},
            "tickfont": {"size": 12}
        }
    ))
    
    fig.update_layout(
        title={"text": "Asset Correlation Matrix", "font": {"size": 18}},
        xaxis={"side": "bottom", "tickangle": -45},
        yaxis={"autorange": "reversed"},  # Flip so diagonal goes top-left to bottom-right
        height=400
    )
    
    return apply_dark_theme(fig)


def create_return_distribution_chart(
    returns: pd.Series,
    distribution_stats: Dict
) -> go.Figure:
    """
    Create a histogram of portfolio returns overlaid with a normal distribution curve.
    
    Financial Logic:
        This chart answers: "Are returns normally distributed?"
        
        - If histogram matches the bell curve: Normal distribution assumptions are valid
        - Fat tails (excess kurtosis): More extreme events than normal predicts
        - Skewness: Asymmetry in gains vs losses
        
        Important for VaR calculations - parametric VaR assumes normality.
        If returns have fat tails, historical VaR is more reliable.
    """
    # Create histogram of actual returns
    fig = go.Figure()
    
    # Histogram of actual returns
    fig.add_trace(go.Histogram(
        x=returns * 100,  # Convert to percentage
        nbinsx=50,
        name="Actual Returns",
        marker_color=COLORS["portfolio"],
        opacity=0.7,
        histnorm="probability density",
        hovertemplate="Return: %{x:.2f}%<br>Density: %{y:.4f}<extra></extra>"
    ))
    
    # Generate normal distribution curve for overlay
    mean = distribution_stats["mean"] * 100
    std = distribution_stats["std"] * 100
    x_range = np.linspace(returns.min() * 100, returns.max() * 100, 200)
    normal_curve = stats.norm.pdf(x_range, mean, std)
    
    # Normal distribution line
    fig.add_trace(go.Scatter(
        x=x_range,
        y=normal_curve,
        mode="lines",
        name="Normal Distribution",
        line={"color": COLORS["accent4"], "width": 3, "dash": "dash"},
        hovertemplate="Return: %{x:.2f}%<br>Normal Density: %{y:.4f}<extra></extra>"
    ))
    
    # Add vertical lines for mean and VaR threshold
    fig.add_vline(
        x=mean,
        line_dash="solid",
        line_color=COLORS["text"],
        line_width=2,
        annotation_text=f"Mean: {mean:.2f}%",
        annotation_position="top"
    )
    
    fig.update_layout(
        title={"text": "Distribution of Daily Returns", "font": {"size": 18}},
        xaxis_title="Daily Return (%)",
        yaxis_title="Probability Density",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        bargap=0.05
    )
    
    return apply_dark_theme(fig)


def create_monte_carlo_chart(simulation_paths: pd.DataFrame) -> go.Figure:
    """
    Create a fan chart showing Monte Carlo simulation results.
    
    Args:
        simulation_paths: DataFrame with simulation paths (rows=days, cols=simulations)
        
    Financial Logic:
        Monte Carlo simulation models uncertainty in future returns.
        
        - 5th percentile: Worst-case scenario (95% of outcomes are better)
        - 50th percentile: Median expected outcome
        - 95th percentile: Best-case scenario (only 5% outcomes are better)
        
        The "fan" shape shows how uncertainty grows over time.
        Useful for setting expectations and stress testing.
    """
    fig = go.Figure()
    
    num_days = len(simulation_paths)
    days = list(range(num_days))
    
    # Calculate percentiles at each time step
    p5 = simulation_paths.quantile(0.05, axis=1)
    p25 = simulation_paths.quantile(0.25, axis=1)
    p50 = simulation_paths.quantile(0.50, axis=1)  # Median
    p75 = simulation_paths.quantile(0.75, axis=1)
    p95 = simulation_paths.quantile(0.95, axis=1)
    
    # Plot a sample of individual paths (semi-transparent)
    sample_paths = simulation_paths.iloc[:, :100]  # First 100 paths
    for col in sample_paths.columns:
        fig.add_trace(go.Scatter(
            x=days,
            y=sample_paths[col],
            mode="lines",
            line={"color": COLORS["accent1"], "width": 0.3},
            opacity=0.1,
            showlegend=False,
            hoverinfo="skip"
        ))
    
    # 5th-95th percentile range (outer band)
    fig.add_trace(go.Scatter(
        x=days + days[::-1],
        y=list(p95) + list(p5)[::-1],
        fill="toself",
        fillcolor="rgba(102, 126, 234, 0.2)",
        line={"width": 0},
        name="5th-95th Percentile",
        hoverinfo="skip"
    ))
    
    # 25th-75th percentile range (inner band)
    fig.add_trace(go.Scatter(
        x=days + days[::-1],
        y=list(p75) + list(p25)[::-1],
        fill="toself",
        fillcolor="rgba(102, 126, 234, 0.3)",
        line={"width": 0},
        name="25th-75th Percentile",
        hoverinfo="skip"
    ))
    
    # Median line
    fig.add_trace(go.Scatter(
        x=days,
        y=p50,
        mode="lines",
        name="Median (50th Percentile)",
        line={"color": COLORS["portfolio"], "width": 3},
        hovertemplate="Day %{x}<br>Median Value: $%{y:.2f}<extra></extra>"
    ))
    
    # 5th percentile line (worst case)
    fig.add_trace(go.Scatter(
        x=days,
        y=p5,
        mode="lines",
        name="5th Percentile (Worst Case)",
        line={"color": COLORS["benchmark"], "width": 2, "dash": "dash"},
        hovertemplate="Day %{x}<br>5th Percentile: $%{y:.2f}<extra></extra>"
    ))
    
    # 95th percentile line (best case)
    fig.add_trace(go.Scatter(
        x=days,
        y=p95,
        mode="lines",
        name="95th Percentile (Best Case)",
        line={"color": COLORS["accent4"], "width": 2, "dash": "dash"},
        hovertemplate="Day %{x}<br>95th Percentile: $%{y:.2f}<extra></extra>"
    ))
    
    # Starting value reference line
    fig.add_hline(y=1.0, line_dash="dot", line_color=COLORS["grid"], line_width=1)
    
    fig.update_layout(
        title={"text": "Monte Carlo Simulation (1-Year Projection)", "font": {"size": 18}},
        xaxis_title="Trading Days",
        yaxis_title="Portfolio Value (Starting = $1.00)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        hovermode="x"
    )
    
    return apply_dark_theme(fig)


def create_efficient_frontier_chart(
    frontier_df: pd.DataFrame,
    optimal_portfolio: Dict,
    current_portfolio: Dict
) -> go.Figure:
    """
    Create a scatter plot of the Efficient Frontier with highlighted portfolios.
    
    Financial Logic:
        The Efficient Frontier shows all optimal risk-return combinations.
        
        - Each dot is a possible portfolio allocation
        - Color represents Sharpe Ratio (risk-adjusted return)
        - The "frontier" is the upper-left edge (max return for given risk)
        
        Key points:
        - Current Portfolio: Where you are now
        - Optimal Portfolio: Maximum Sharpe Ratio (best risk-adjusted)
        
        Portfolios below the frontier are suboptimal - you can get more
        return for the same risk, or same return for less risk.
    """
    fig = go.Figure()
    
    # All random portfolios colored by Sharpe ratio
    fig.add_trace(go.Scatter(
        x=frontier_df["Volatility"] * 100,
        y=frontier_df["Return"] * 100,
        mode="markers",
        marker={
            "size": 6,
            "color": frontier_df["Sharpe"],
            "colorscale": [
                [0.0, "#ff6b6b"],   # Low Sharpe: red
                [0.5, "#667eea"],   # Medium: purple
                [1.0, "#00d4aa"]    # High Sharpe: teal
            ],
            "colorbar": {
                "title": {"text": "Sharpe<br>Ratio", "font": {"size": 12}},
                "tickfont": {"size": 10}
            },
            "opacity": 0.6,
            "line": {"width": 0}
        },
        name="Random Portfolios",
        hovertemplate=(
            "<b>Portfolio</b><br>"
            "Return: %{y:.2f}%<br>"
            "Volatility: %{x:.2f}%<br>"
            "Sharpe: %{marker.color:.2f}<extra></extra>"
        )
    ))
    
    # Current portfolio (equal weight)
    fig.add_trace(go.Scatter(
        x=[current_portfolio["volatility"] * 100],
        y=[current_portfolio["return"] * 100],
        mode="markers",
        marker={
            "size": 20,
            "color": COLORS["accent4"],
            "symbol": "diamond",
            "line": {"width": 2, "color": COLORS["text"]}
        },
        name=f"Current Portfolio (Sharpe: {current_portfolio['sharpe']:.2f})",
        hovertemplate=(
            "<b>Current Portfolio</b><br>"
            f"Return: {current_portfolio['return']*100:.2f}%<br>"
            f"Volatility: {current_portfolio['volatility']*100:.2f}%<br>"
            f"Sharpe: {current_portfolio['sharpe']:.2f}<extra></extra>"
        )
    ))
    
    # Optimal portfolio (max Sharpe)
    fig.add_trace(go.Scatter(
        x=[optimal_portfolio["volatility"] * 100],
        y=[optimal_portfolio["return"] * 100],
        mode="markers",
        marker={
            "size": 22,
            "color": COLORS["portfolio"],
            "symbol": "star",
            "line": {"width": 2, "color": COLORS["text"]}
        },
        name=f"Optimal Portfolio (Sharpe: {optimal_portfolio['sharpe']:.2f})",
        hovertemplate=(
            "<b>Optimal Portfolio (Max Sharpe)</b><br>"
            f"Return: {optimal_portfolio['return']*100:.2f}%<br>"
            f"Volatility: {optimal_portfolio['volatility']*100:.2f}%<br>"
            f"Sharpe: {optimal_portfolio['sharpe']:.2f}<extra></extra>"
        )
    ))
    
    fig.update_layout(
        title={"text": "Efficient Frontier (Markowitz Portfolio Theory)", "font": {"size": 18}},
        xaxis_title="Annual Volatility (%)",
        yaxis_title="Annual Expected Return (%)",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": -0.25,
            "xanchor": "center",
            "x": 0.5
        },
        height=500
    )
    
    return apply_dark_theme(fig)


def create_drawdown_chart(returns: pd.Series, benchmark_returns: pd.Series) -> go.Figure:
    """
    Create a chart showing drawdown over time.
    
    Financial Logic:
        Drawdown measures the decline from a previous peak.
        It answers: "How much have I lost from my highest point?"
        
        - Maximum Drawdown is the worst peak-to-trough decline
        - Important for understanding downside risk
        - Helps set expectations for potential losses
    """
    # Calculate cumulative wealth
    portfolio_wealth = (1 + returns).cumprod()
    benchmark_wealth = (1 + benchmark_returns).cumprod()
    
    # Running maximum (high water mark)
    portfolio_peak = portfolio_wealth.cummax()
    benchmark_peak = benchmark_wealth.cummax()
    
    # Drawdown
    portfolio_dd = ((portfolio_wealth - portfolio_peak) / portfolio_peak) * 100
    benchmark_dd = ((benchmark_wealth - benchmark_peak) / benchmark_peak) * 100
    
    fig = go.Figure()
    
    # Portfolio drawdown
    fig.add_trace(go.Scatter(
        x=portfolio_dd.index,
        y=portfolio_dd,
        mode="lines",
        name="Portfolio",
        fill="tozeroy",
        line={"color": COLORS["portfolio"], "width": 2},
        fillcolor="rgba(0, 212, 170, 0.3)",
        hovertemplate="<b>Portfolio</b><br>Date: %{x}<br>Drawdown: %{y:.2f}%<extra></extra>"
    ))
    
    # Benchmark drawdown
    fig.add_trace(go.Scatter(
        x=benchmark_dd.index,
        y=benchmark_dd,
        mode="lines",
        name="Benchmark",
        line={"color": COLORS["benchmark"], "width": 2, "dash": "dot"},
        hovertemplate="<b>Benchmark</b><br>Date: %{x}<br>Drawdown: %{y:.2f}%<extra></extra>"
    ))
    
    fig.update_layout(
        title={"text": "Portfolio Drawdown", "font": {"size": 18}},
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        hovermode="x unified"
    )
    
    return apply_dark_theme(fig)


def create_weights_chart(weights: Dict[str, float], title: str = "Portfolio Weights") -> go.Figure:
    """
    Create a pie/donut chart showing portfolio allocation.
    
    Financial Logic:
        Visual representation of how capital is distributed across assets.
        Equal weighting (1/N) is a simple but often effective strategy.
    """
    labels = list(weights.keys())
    values = list(weights.values())
    
    # Color scale for assets
    colors = [COLORS["portfolio"], COLORS["accent1"], COLORS["accent2"], 
              COLORS["accent3"], COLORS["accent4"], COLORS["benchmark"]]
    colors = colors[:len(labels)]  # Trim to number of assets
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.4,  # Donut chart
        marker={"colors": colors, "line": {"color": COLORS["background"], "width": 2}},
        textinfo="label+percent",
        textfont={"size": 12, "color": COLORS["text"]},
        hovertemplate="<b>%{label}</b><br>Weight: %{percent}<br>Value: %{value:.2%}<extra></extra>"
    )])
    
    fig.update_layout(
        title={"text": title, "font": {"size": 16}},
        showlegend=False,
        height=300
    )
    
    return apply_dark_theme(fig)


# ============================================================================
# INDIVIDUAL STOCK ANALYSIS CHARTS
# ============================================================================

def create_candlestick_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Create a candlestick chart with volume and moving averages.
    
    Technical Analysis:
        Candlesticks show Open, High, Low, Close for each period.
        - Green candle: Close > Open (bullish day)
        - Red candle: Close < Open (bearish day)
        Moving averages help identify trend direction.
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=(f"{ticker} Price", "Volume")
    )
    
    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name="OHLC",
        increasing_line_color=COLORS["portfolio"],
        decreasing_line_color=COLORS["benchmark"]
    ), row=1, col=1)
    
    # Moving averages
    if 'SMA_20' in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df['SMA_20'],
            mode='lines', name='SMA 20',
            line=dict(color=COLORS["accent4"], width=1.5)
        ), row=1, col=1)
    
    if 'SMA_50' in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df['SMA_50'],
            mode='lines', name='SMA 50',
            line=dict(color=COLORS["accent1"], width=1.5)
        ), row=1, col=1)
    
    if 'SMA_200' in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df['SMA_200'],
            mode='lines', name='SMA 200',
            line=dict(color=COLORS["accent2"], width=1.5)
        ), row=1, col=1)
    
    # Volume bars
    colors = [COLORS["portfolio"] if c >= o else COLORS["benchmark"] 
              for c, o in zip(df['Close'], df['Open'])]
    
    fig.add_trace(go.Bar(
        x=df.index,
        y=df['Volume'],
        name='Volume',
        marker_color=colors,
        opacity=0.7
    ), row=2, col=1)
    
    fig.update_layout(
        title={"text": f"{ticker} Price Chart with Moving Averages", "font": {"size": 18}},
        xaxis_rangeslider_visible=False,
        height=600,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    fig.update_xaxes(gridcolor=COLORS["grid"])
    fig.update_yaxes(gridcolor=COLORS["grid"])
    
    return apply_dark_theme(fig)


def create_bollinger_bands_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Create a chart showing price with Bollinger Bands.
    
    Technical Analysis:
        Bollinger Bands measure volatility using standard deviations.
        - Price near upper band: Potentially overbought
        - Price near lower band: Potentially oversold
        - Band squeeze: Low volatility, potential breakout coming
    """
    fig = go.Figure()
    
    # Upper band
    fig.add_trace(go.Scatter(
        x=df.index, y=df['BB_Upper'],
        mode='lines', name='Upper Band',
        line=dict(color=COLORS["accent1"], width=1, dash='dash')
    ))
    
    # Lower band
    fig.add_trace(go.Scatter(
        x=df.index, y=df['BB_Lower'],
        mode='lines', name='Lower Band',
        line=dict(color=COLORS["accent1"], width=1, dash='dash'),
        fill='tonexty',
        fillcolor='rgba(102, 126, 234, 0.1)'
    ))
    
    # Middle band (SMA 20)
    fig.add_trace(go.Scatter(
        x=df.index, y=df['BB_Middle'],
        mode='lines', name='SMA 20',
        line=dict(color=COLORS["accent4"], width=1.5)
    ))
    
    # Price
    fig.add_trace(go.Scatter(
        x=df.index, y=df['Close'],
        mode='lines', name='Close Price',
        line=dict(color=COLORS["portfolio"], width=2)
    ))
    
    fig.update_layout(
        title={"text": f"{ticker} Bollinger Bands", "font": {"size": 18}},
        xaxis_title="Date",
        yaxis_title="Price ($)",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return apply_dark_theme(fig)


def create_rsi_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Create RSI (Relative Strength Index) chart.
    
    Technical Analysis:
        RSI oscillates between 0-100.
        - RSI > 70: Overbought, potential sell signal
        - RSI < 30: Oversold, potential buy signal
        - RSI divergence from price can signal reversals
    """
    fig = go.Figure()
    
    # RSI line
    fig.add_trace(go.Scatter(
        x=df.index, y=df['RSI'],
        mode='lines', name='RSI',
        line=dict(color=COLORS["portfolio"], width=2)
    ))
    
    # Overbought line (70)
    fig.add_hline(y=70, line_dash="dash", line_color=COLORS["benchmark"], 
                  annotation_text="Overbought (70)")
    
    # Oversold line (30)
    fig.add_hline(y=30, line_dash="dash", line_color=COLORS["accent3"],
                  annotation_text="Oversold (30)")
    
    # Neutral line (50)
    fig.add_hline(y=50, line_dash="dot", line_color=COLORS["grid"])
    
    # Shade overbought region
    fig.add_hrect(y0=70, y1=100, fillcolor=COLORS["benchmark"], opacity=0.1)
    
    # Shade oversold region
    fig.add_hrect(y0=0, y1=30, fillcolor=COLORS["accent3"], opacity=0.1)
    
    fig.update_layout(
        title={"text": f"{ticker} RSI (14-day)", "font": {"size": 18}},
        xaxis_title="Date",
        yaxis_title="RSI",
        yaxis=dict(range=[0, 100]),
        height=300
    )
    
    return apply_dark_theme(fig)


def create_macd_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Create MACD (Moving Average Convergence Divergence) chart.
    
    Technical Analysis:
        MACD shows momentum and trend direction.
        - MACD crosses above Signal: Bullish signal
        - MACD crosses below Signal: Bearish signal
        - Histogram shows strength of momentum
    """
    fig = make_subplots(rows=1, cols=1)
    
    # MACD Line
    fig.add_trace(go.Scatter(
        x=df.index, y=df['MACD'],
        mode='lines', name='MACD',
        line=dict(color=COLORS["portfolio"], width=2)
    ))
    
    # Signal Line
    fig.add_trace(go.Scatter(
        x=df.index, y=df['MACD_Signal'],
        mode='lines', name='Signal',
        line=dict(color=COLORS["accent4"], width=2)
    ))
    
    # Histogram
    colors = [COLORS["portfolio"] if v >= 0 else COLORS["benchmark"] 
              for v in df['MACD_Histogram']]
    
    fig.add_trace(go.Bar(
        x=df.index, y=df['MACD_Histogram'],
        name='Histogram',
        marker_color=colors,
        opacity=0.6
    ))
    
    # Zero line
    fig.add_hline(y=0, line_dash="solid", line_color=COLORS["grid"])
    
    fig.update_layout(
        title={"text": f"{ticker} MACD", "font": {"size": 18}},
        xaxis_title="Date",
        yaxis_title="MACD",
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return apply_dark_theme(fig)


def create_rolling_metrics_chart(rolling_df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Create chart showing rolling volatility, beta, and Sharpe ratio.
    
    Financial Logic:
        Rolling metrics help identify:
        - Volatility clustering (high vol follows high vol)
        - Beta regime changes
        - Sharpe ratio trends
    """
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Rolling Volatility (30-day)", "Rolling Beta", "Rolling Sharpe Ratio")
    )
    
    # Rolling Volatility
    fig.add_trace(go.Scatter(
        x=rolling_df.index, y=rolling_df['Rolling_Volatility'] * 100,
        mode='lines', name='Volatility',
        line=dict(color=COLORS["accent1"], width=2),
        fill='tozeroy',
        fillcolor='rgba(102, 126, 234, 0.2)'
    ), row=1, col=1)
    
    # Rolling Beta
    if 'Rolling_Beta' in rolling_df.columns:
        fig.add_trace(go.Scatter(
            x=rolling_df.index, y=rolling_df['Rolling_Beta'],
            mode='lines', name='Beta',
            line=dict(color=COLORS["accent4"], width=2)
        ), row=2, col=1)
        fig.add_hline(y=1.0, line_dash="dash", line_color=COLORS["grid"], row=2, col=1)
    
    # Rolling Sharpe
    fig.add_trace(go.Scatter(
        x=rolling_df.index, y=rolling_df['Rolling_Sharpe'],
        mode='lines', name='Sharpe',
        line=dict(color=COLORS["portfolio"], width=2)
    ), row=3, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["grid"], row=3, col=1)
    
    fig.update_layout(
        title={"text": f"{ticker} Rolling Risk Metrics", "font": {"size": 18}},
        height=600,
        showlegend=False
    )
    
    fig.update_xaxes(gridcolor=COLORS["grid"])
    fig.update_yaxes(gridcolor=COLORS["grid"])
    
    return apply_dark_theme(fig)


def create_returns_comparison_chart(stock_df: pd.DataFrame, benchmark_df: pd.DataFrame, 
                                     ticker: str, benchmark: str) -> go.Figure:
    """
    Create cumulative returns comparison between stock and benchmark.
    """
    stock_returns = stock_df['Close'].pct_change().fillna(0)
    benchmark_returns = benchmark_df['Close'].pct_change().fillna(0)
    
    stock_cumulative = (1 + stock_returns).cumprod() - 1
    benchmark_cumulative = (1 + benchmark_returns).cumprod() - 1
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=stock_cumulative.index, y=stock_cumulative * 100,
        mode='lines', name=ticker,
        line=dict(color=COLORS["portfolio"], width=2.5),
        fill='tozeroy',
        fillcolor='rgba(0, 212, 170, 0.15)'
    ))
    
    fig.add_trace(go.Scatter(
        x=benchmark_cumulative.index, y=benchmark_cumulative * 100,
        mode='lines', name=benchmark,
        line=dict(color=COLORS["benchmark"], width=2, dash='dot')
    ))
    
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["grid"])
    
    fig.update_layout(
        title={"text": f"{ticker} vs {benchmark} Cumulative Returns", "font": {"size": 18}},
        xaxis_title="Date",
        yaxis_title="Cumulative Return (%)",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return apply_dark_theme(fig)


# ============================================================================
# BACKTESTING CHARTS
# ============================================================================

def create_backtest_equity_chart(
    equity_curve: pd.Series,
    benchmark_curve: pd.Series,
    signals_df: pd.DataFrame,
    ticker: str
) -> go.Figure:
    """
    Create equity curve chart with buy/sell signals overlaid.
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.7, 0.3],
        subplot_titles=("Equity Curve", "Price with Signals")
    )
    
    # Equity curve
    fig.add_trace(go.Scatter(
        x=equity_curve.index,
        y=equity_curve,
        mode='lines',
        name='Strategy',
        line=dict(color=COLORS["portfolio"], width=2.5),
        fill='tozeroy',
        fillcolor='rgba(0, 212, 170, 0.15)'
    ), row=1, col=1)
    
    # Benchmark equity
    fig.add_trace(go.Scatter(
        x=benchmark_curve.index,
        y=benchmark_curve,
        mode='lines',
        name='Buy & Hold',
        line=dict(color=COLORS["benchmark"], width=2, dash='dot')
    ), row=1, col=1)
    
    # Price chart
    fig.add_trace(go.Scatter(
        x=signals_df.index,
        y=signals_df['Close'],
        mode='lines',
        name='Price',
        line=dict(color=COLORS["accent1"], width=1.5),
        showlegend=False
    ), row=2, col=1)
    
    # Buy signals
    buy_signals = signals_df[signals_df['Signal'] == 1]
    if len(buy_signals) > 0:
        fig.add_trace(go.Scatter(
            x=buy_signals.index,
            y=buy_signals['Close'],
            mode='markers',
            name='Buy',
            marker=dict(
                symbol='triangle-up',
                size=12,
                color=COLORS["portfolio"],
                line=dict(width=1, color='white')
            )
        ), row=2, col=1)
    
    # Sell signals
    sell_signals = signals_df[signals_df['Signal'] == -1]
    if len(sell_signals) > 0:
        fig.add_trace(go.Scatter(
            x=sell_signals.index,
            y=sell_signals['Close'],
            mode='markers',
            name='Sell',
            marker=dict(
                symbol='triangle-down',
                size=12,
                color=COLORS["benchmark"],
                line=dict(width=1, color='white')
            )
        ), row=2, col=1)
    
    fig.update_layout(
        title={"text": f"{ticker} Backtest Results", "font": {"size": 18}},
        height=600,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified"
    )
    
    fig.update_xaxes(gridcolor=COLORS["grid"])
    fig.update_yaxes(gridcolor=COLORS["grid"])
    fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1)
    fig.update_yaxes(title_text="Price ($)", row=2, col=1)
    
    return apply_dark_theme(fig)


def create_backtest_drawdown_chart(equity_curve: pd.Series) -> go.Figure:
    """
    Create drawdown chart for backtest results.
    """
    # Calculate drawdown
    cummax = equity_curve.cummax()
    drawdown = ((equity_curve - cummax) / cummax) * 100
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=drawdown.index,
        y=drawdown,
        mode='lines',
        name='Drawdown',
        fill='tozeroy',
        line=dict(color=COLORS["benchmark"], width=2),
        fillcolor='rgba(255, 107, 107, 0.3)'
    ))
    
    # Mark max drawdown point
    max_dd_idx = drawdown.idxmin()
    max_dd_val = drawdown.min()
    
    fig.add_trace(go.Scatter(
        x=[max_dd_idx],
        y=[max_dd_val],
        mode='markers+text',
        name='Max Drawdown',
        marker=dict(size=12, color=COLORS["benchmark"], symbol='x'),
        text=[f'{max_dd_val:.1f}%'],
        textposition='bottom center',
        textfont=dict(color=COLORS["text"])
    ))
    
    fig.update_layout(
        title={"text": "Strategy Drawdown", "font": {"size": 18}},
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        height=300
    )
    
    return apply_dark_theme(fig)


def create_trade_distribution_chart(trades: list) -> go.Figure:
    """
    Create histogram of trade P&L distribution.
    """
    if not trades:
        fig = go.Figure()
        fig.add_annotation(
            text="No trades to display",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color=COLORS["text"])
        )
        return apply_dark_theme(fig)
    
    pnl_pcts = [t.pnl_pct * 100 for t in trades if t.pnl_pct is not None]
    
    if not pnl_pcts:
        fig = go.Figure()
        fig.add_annotation(
            text="No completed trades",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color=COLORS["text"])
        )
        return apply_dark_theme(fig)
    
    # Create colors based on P&L
    colors = [COLORS["portfolio"] if p >= 0 else COLORS["benchmark"] for p in pnl_pcts]
    
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=pnl_pcts,
        nbinsx=20,
        name='Trade P&L',
        marker_color=COLORS["accent1"],
        opacity=0.7
    ))
    
    # Add vertical line at zero
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["grid"])
    
    # Add mean line
    mean_pnl = np.mean(pnl_pcts)
    fig.add_vline(
        x=mean_pnl, 
        line_dash="solid", 
        line_color=COLORS["accent4"],
        annotation_text=f"Mean: {mean_pnl:.2f}%"
    )
    
    fig.update_layout(
        title={"text": "Trade P&L Distribution", "font": {"size": 18}},
        xaxis_title="Return per Trade (%)",
        yaxis_title="Frequency",
        height=350
    )
    
    return apply_dark_theme(fig)


def create_monthly_returns_heatmap(equity_curve: pd.Series) -> go.Figure:
    """
    Create monthly returns heatmap.
    """
    # Calculate daily returns
    returns = equity_curve.pct_change().dropna()
    
    # Resample to monthly and calculate monthly returns
    monthly_returns = returns.resample('ME').apply(lambda x: (1 + x).prod() - 1) * 100
    
    if len(monthly_returns) < 2:
        fig = go.Figure()
        fig.add_annotation(
            text="Not enough data for monthly heatmap",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color=COLORS["text"])
        )
        return apply_dark_theme(fig)
    
    # Create pivot table (years x months)
    monthly_returns.index = pd.to_datetime(monthly_returns.index)
    df = pd.DataFrame({
        'Year': monthly_returns.index.year,
        'Month': monthly_returns.index.month,
        'Return': monthly_returns.values
    })
    
    pivot = df.pivot(index='Year', columns='Month', values='Return')
    
    # Month names
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=month_names[:len(pivot.columns)],
        y=pivot.index,
        colorscale=[
            [0.0, COLORS["benchmark"]],
            [0.5, COLORS["paper"]],
            [1.0, COLORS["portfolio"]]
        ],
        zmid=0,
        text=np.round(pivot.values, 1),
        texttemplate="%{text}%",
        textfont={"size": 10},
        colorbar=dict(
            title="Return %",
            tickfont=dict(size=10)
        )
    ))
    
    fig.update_layout(
        title={"text": "Monthly Returns Heatmap", "font": {"size": 18}},
        xaxis_title="Month",
        yaxis_title="Year",
        height=300
    )
    
    return apply_dark_theme(fig)


# ============================================================================
# OPTIONS ANALYTICS CHARTS
# ============================================================================

def create_options_chain_table(calls_df: pd.DataFrame, puts_df: pd.DataFrame, 
                                current_price: float) -> go.Figure:
    """
    Create a visual representation of the options chain.
    
    Financial Logic:
        Options chain shows all available strikes with key data:
        - ITM options highlighted differently
        - Volume and Open Interest indicate liquidity
        - Implied Volatility shows market expectations
    """
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Calls", "Puts"),
        horizontal_spacing=0.05
    )
    
    # Filter to reasonable strikes (within 20% of current price)
    strike_range = current_price * 0.20
    calls_filtered = calls_df[
        (calls_df['strike'] >= current_price - strike_range) &
        (calls_df['strike'] <= current_price + strike_range)
    ].copy()
    puts_filtered = puts_df[
        (puts_df['strike'] >= current_price - strike_range) &
        (puts_df['strike'] <= current_price + strike_range)
    ].copy()
    
    # Calls - Open Interest bars
    colors_calls = [COLORS["portfolio"] if itm else COLORS["accent1"] 
                    for itm in calls_filtered.get('ITM', [False]*len(calls_filtered))]
    
    fig.add_trace(go.Bar(
        y=calls_filtered['strike'],
        x=calls_filtered.get('openInterest', [0]*len(calls_filtered)),
        orientation='h',
        name='Calls OI',
        marker_color=colors_calls,
        opacity=0.7,
        hovertemplate=(
            "<b>Call Strike $%{y}</b><br>"
            "Open Interest: %{x:,.0f}<br>"
            "<extra></extra>"
        )
    ), row=1, col=1)
    
    # Puts - Open Interest bars
    colors_puts = [COLORS["benchmark"] if itm else COLORS["accent2"] 
                   for itm in puts_filtered.get('ITM', [False]*len(puts_filtered))]
    
    fig.add_trace(go.Bar(
        y=puts_filtered['strike'],
        x=puts_filtered.get('openInterest', [0]*len(puts_filtered)),
        orientation='h',
        name='Puts OI',
        marker_color=colors_puts,
        opacity=0.7,
        hovertemplate=(
            "<b>Put Strike $%{y}</b><br>"
            "Open Interest: %{x:,.0f}<br>"
            "<extra></extra>"
        )
    ), row=1, col=2)
    
    # Add current price line
    fig.add_hline(y=current_price, line_dash="dash", line_color=COLORS["accent4"],
                  annotation_text=f"Current: ${current_price:.2f}")
    
    fig.update_layout(
        title={"text": "Options Open Interest by Strike", "font": {"size": 18}},
        height=500,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    fig.update_xaxes(title_text="Open Interest", row=1, col=1, gridcolor=COLORS["grid"])
    fig.update_xaxes(title_text="Open Interest", row=1, col=2, gridcolor=COLORS["grid"])
    fig.update_yaxes(title_text="Strike Price", row=1, col=1, gridcolor=COLORS["grid"])
    fig.update_yaxes(gridcolor=COLORS["grid"], row=1, col=2)
    
    return apply_dark_theme(fig)


def create_iv_smile_chart(calls_df: pd.DataFrame, puts_df: pd.DataFrame,
                          current_price: float, expiration: str) -> go.Figure:
    """
    Create Implied Volatility Smile/Skew chart.
    
    Financial Logic:
        The IV Smile shows how implied volatility varies by strike:
        - Typically higher IV for OTM puts (downside protection demand)
        - Can indicate market expectations for large moves
        - "Smirk" or "Skew" often seen in equity options
    """
    fig = go.Figure()
    
    # Filter valid IV data
    calls_valid = calls_df[
        (calls_df['impliedVolatility'].notna()) & 
        (calls_df['impliedVolatility'] > 0) &
        (calls_df['impliedVolatility'] < 5)  # Filter outliers
    ].copy()
    
    puts_valid = puts_df[
        (puts_df['impliedVolatility'].notna()) & 
        (puts_df['impliedVolatility'] > 0) &
        (puts_df['impliedVolatility'] < 5)
    ].copy()
    
    if len(calls_valid) == 0 and len(puts_valid) == 0:
        fig.add_annotation(
            text="No implied volatility data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color=COLORS["text"])
        )
        return apply_dark_theme(fig)
    
    # Plot calls IV
    if len(calls_valid) > 0:
        fig.add_trace(go.Scatter(
            x=calls_valid['strike'],
            y=calls_valid['impliedVolatility'] * 100,
            mode='lines+markers',
            name='Calls IV',
            line=dict(color=COLORS["portfolio"], width=2),
            marker=dict(size=8),
            hovertemplate=(
                "<b>Call Strike $%{x}</b><br>"
                "IV: %{y:.1f}%<br>"
                "<extra></extra>"
            )
        ))
    
    # Plot puts IV
    if len(puts_valid) > 0:
        fig.add_trace(go.Scatter(
            x=puts_valid['strike'],
            y=puts_valid['impliedVolatility'] * 100,
            mode='lines+markers',
            name='Puts IV',
            line=dict(color=COLORS["benchmark"], width=2),
            marker=dict(size=8),
            hovertemplate=(
                "<b>Put Strike $%{x}</b><br>"
                "IV: %{y:.1f}%<br>"
                "<extra></extra>"
            )
        ))
    
    # Add current price line
    fig.add_vline(x=current_price, line_dash="dash", line_color=COLORS["accent4"],
                  annotation_text=f"${current_price:.2f}")
    
    fig.update_layout(
        title={"text": f"Implied Volatility Smile ({expiration})", "font": {"size": 18}},
        xaxis_title="Strike Price ($)",
        yaxis_title="Implied Volatility (%)",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return apply_dark_theme(fig)


def create_greeks_chart(options_df: pd.DataFrame, greek: str = 'delta',
                        current_price: float = 0) -> go.Figure:
    """
    Create chart showing Greek values across strikes.
    
    Financial Logic:
        Greeks measure option sensitivities:
        - Delta: How much option price changes per $1 stock move
        - Gamma: How much delta changes per $1 stock move
        - Theta: Daily time decay (negative for long options)
        - Vega: Sensitivity to 1% volatility change
    """
    fig = go.Figure()
    
    greek_col = f'calc_{greek}'
    
    if greek_col not in options_df.columns:
        fig.add_annotation(
            text=f"No {greek} data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color=COLORS["text"])
        )
        return apply_dark_theme(fig)
    
    # Separate calls and puts
    calls = options_df[options_df['optionType'] == 'call']
    puts = options_df[options_df['optionType'] == 'put']
    
    if len(calls) > 0:
        fig.add_trace(go.Scatter(
            x=calls['strike'],
            y=calls[greek_col],
            mode='lines+markers',
            name=f'Calls {greek.capitalize()}',
            line=dict(color=COLORS["portfolio"], width=2),
            marker=dict(size=6)
        ))
    
    if len(puts) > 0:
        fig.add_trace(go.Scatter(
            x=puts['strike'],
            y=puts[greek_col],
            mode='lines+markers',
            name=f'Puts {greek.capitalize()}',
            line=dict(color=COLORS["benchmark"], width=2),
            marker=dict(size=6)
        ))
    
    # Add current price line
    if current_price > 0:
        fig.add_vline(x=current_price, line_dash="dash", line_color=COLORS["accent4"])
    
    # Add reference lines based on Greek
    if greek == 'delta':
        fig.add_hline(y=0.5, line_dash="dot", line_color=COLORS["grid"], 
                      annotation_text="ATM Calls")
        fig.add_hline(y=-0.5, line_dash="dot", line_color=COLORS["grid"],
                      annotation_text="ATM Puts")
    elif greek == 'theta':
        fig.add_hline(y=0, line_dash="dot", line_color=COLORS["grid"])
    
    greek_titles = {
        'delta': 'Delta (Δ) - Price Sensitivity',
        'gamma': 'Gamma (Γ) - Delta Sensitivity', 
        'theta': 'Theta (Θ) - Daily Time Decay',
        'vega': 'Vega (ν) - Volatility Sensitivity',
        'rho': 'Rho (ρ) - Interest Rate Sensitivity'
    }
    
    fig.update_layout(
        title={"text": greek_titles.get(greek, greek.capitalize()), "font": {"size": 18}},
        xaxis_title="Strike Price ($)",
        yaxis_title=greek.capitalize(),
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return apply_dark_theme(fig)


def create_put_call_ratio_chart(pc_data: Dict, ticker: str) -> go.Figure:
    """
    Create Put/Call ratio visualization.
    
    Financial Logic:
        Put/Call ratio is a contrarian indicator:
        - High ratio (>1): Bearish sentiment, but can signal bottom
        - Low ratio (<0.7): Bullish sentiment, but can signal top
        - Extreme readings often precede reversals
    """
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "indicator"}, {"type": "bar"}]],
        column_widths=[0.4, 0.6]
    )
    
    # Put/Call ratio gauge
    ratio = pc_data.get('oi_ratio', 0)
    
    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=ratio,
        title={'text': "P/C Ratio (OI)", 'font': {'size': 16, 'color': COLORS["text"]}},
        number={'font': {'size': 32, 'color': COLORS["text"]}},
        gauge={
            'axis': {'range': [0, 2], 'tickcolor': COLORS["text"]},
            'bar': {'color': COLORS["portfolio"]},
            'bgcolor': COLORS["paper"],
            'borderwidth': 2,
            'bordercolor': COLORS["grid"],
            'steps': [
                {'range': [0, 0.7], 'color': 'rgba(0, 212, 170, 0.3)'},
                {'range': [0.7, 1.0], 'color': 'rgba(102, 126, 234, 0.3)'},
                {'range': [1.0, 2.0], 'color': 'rgba(255, 107, 107, 0.3)'}
            ],
            'threshold': {
                'line': {'color': COLORS["accent4"], 'width': 4},
                'thickness': 0.75,
                'value': 1.0
            }
        }
    ), row=1, col=1)
    
    # Volume/OI comparison bars
    categories = ['Calls', 'Puts']
    volumes = [pc_data.get('call_volume', 0), pc_data.get('put_volume', 0)]
    ois = [pc_data.get('call_oi', 0), pc_data.get('put_oi', 0)]
    
    fig.add_trace(go.Bar(
        x=categories,
        y=volumes,
        name='Volume',
        marker_color=COLORS["portfolio"],
        opacity=0.8
    ), row=1, col=2)
    
    fig.add_trace(go.Bar(
        x=categories,
        y=ois,
        name='Open Interest',
        marker_color=COLORS["accent1"],
        opacity=0.8
    ), row=1, col=2)
    
    fig.update_layout(
        title={"text": f"{ticker} Put/Call Analysis", "font": {"size": 18}},
        height=350,
        barmode='group',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    fig.update_yaxes(title_text="Count", row=1, col=2, gridcolor=COLORS["grid"])
    
    return apply_dark_theme(fig)


def create_max_pain_chart(calls_df: pd.DataFrame, puts_df: pd.DataFrame,
                          max_pain_data: Dict, ticker: str) -> go.Figure:
    """
    Create Max Pain visualization.
    
    Financial Logic:
        Max Pain theory suggests that stocks tend to gravitate toward
        the strike price where option buyers lose the most money.
        This is the strike where total open interest pain is minimized.
    """
    fig = go.Figure()
    
    current_price = max_pain_data.get('current_price', 0)
    max_pain_strike = max_pain_data.get('max_pain_strike', 0)
    
    # Calculate cumulative pain at each strike
    all_strikes = sorted(set(
        calls_df['strike'].tolist() + puts_df['strike'].tolist()
    ))
    
    pain_data = []
    for strike in all_strikes:
        call_pain = 0
        put_pain = 0
        
        for _, row in calls_df.iterrows():
            if row['strike'] < strike:
                call_pain += (strike - row['strike']) * row.get('openInterest', 0)
        
        for _, row in puts_df.iterrows():
            if row['strike'] > strike:
                put_pain += (row['strike'] - strike) * row.get('openInterest', 0)
        
        pain_data.append({
            'strike': strike,
            'call_pain': call_pain,
            'put_pain': put_pain,
            'total_pain': call_pain + put_pain
        })
    
    pain_df = pd.DataFrame(pain_data)
    
    # Stacked area for call/put pain
    fig.add_trace(go.Bar(
        x=pain_df['strike'],
        y=pain_df['call_pain'],
        name='Call Holder Pain',
        marker_color=COLORS["portfolio"],
        opacity=0.7
    ))
    
    fig.add_trace(go.Bar(
        x=pain_df['strike'],
        y=pain_df['put_pain'],
        name='Put Holder Pain',
        marker_color=COLORS["benchmark"],
        opacity=0.7
    ))
    
    # Current price line
    fig.add_vline(x=current_price, line_dash="solid", line_color=COLORS["accent4"],
                  line_width=3, annotation_text=f"Current: ${current_price:.2f}",
                  annotation_position="top")
    
    # Max pain strike line
    fig.add_vline(x=max_pain_strike, line_dash="dash", line_color=COLORS["accent2"],
                  line_width=3, annotation_text=f"Max Pain: ${max_pain_strike:.2f}",
                  annotation_position="bottom")
    
    fig.update_layout(
        title={"text": f"{ticker} Max Pain Analysis", "font": {"size": 18}},
        xaxis_title="Strike Price ($)",
        yaxis_title="Total Pain ($)",
        height=400,
        barmode='stack',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return apply_dark_theme(fig)


def create_iv_surface_chart(iv_data: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Create 3D Implied Volatility Surface.
    
    Financial Logic:
        The IV surface shows how implied volatility varies across
        both strike prices and expiration dates. Key patterns:
        - Term structure: How IV changes with time to expiration
        - Smile/Skew: How IV changes across strikes
        - Surface helps identify relative value opportunities
    """
    if iv_data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No IV surface data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color=COLORS["text"])
        )
        return apply_dark_theme(fig)
    
    # Filter to calls only for cleaner surface
    calls_data = iv_data[iv_data['type'] == 'call'].copy()
    
    if calls_data.empty:
        calls_data = iv_data.copy()
    
    # Create pivot for surface
    try:
        pivot = calls_data.pivot_table(
            index='strike',
            columns='days_to_expiry',
            values='iv',
            aggfunc='mean'
        )
        
        fig = go.Figure(data=[go.Surface(
            x=pivot.columns.values,  # Days to expiry
            y=pivot.index.values,    # Strikes
            z=pivot.values * 100,    # IV in percentage
            colorscale=[
                [0.0, COLORS["accent1"]],
                [0.5, COLORS["portfolio"]],
                [1.0, COLORS["benchmark"]]
            ],
            colorbar=dict(title="IV %", tickfont=dict(color=COLORS["text"]))
        )])
        
        fig.update_layout(
            title={"text": f"{ticker} Implied Volatility Surface", "font": {"size": 18}},
            scene=dict(
                xaxis=dict(title="Days to Expiry", backgroundcolor=COLORS["background"],
                          gridcolor=COLORS["grid"], color=COLORS["text"]),
                yaxis=dict(title="Strike ($)", backgroundcolor=COLORS["background"],
                          gridcolor=COLORS["grid"], color=COLORS["text"]),
                zaxis=dict(title="IV (%)", backgroundcolor=COLORS["background"],
                          gridcolor=COLORS["grid"], color=COLORS["text"]),
                bgcolor=COLORS["background"]
            ),
            height=500
        )
        
    except Exception:
        # Fallback to 2D heatmap if 3D fails
        fig = go.Figure(data=go.Heatmap(
            x=calls_data['days_to_expiry'],
            y=calls_data['strike'],
            z=calls_data['iv'] * 100,
            colorscale=[
                [0.0, COLORS["accent1"]],
                [0.5, COLORS["portfolio"]],
                [1.0, COLORS["benchmark"]]
            ],
            colorbar=dict(title="IV %")
        ))
        
        fig.update_layout(
            title={"text": f"{ticker} IV Heatmap", "font": {"size": 18}},
            xaxis_title="Days to Expiry",
            yaxis_title="Strike ($)",
            height=400
        )
    
    return apply_dark_theme(fig)


def create_unusual_activity_chart(unusual_df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Create chart showing unusual options activity.
    
    Financial Logic:
        Unusual activity (high volume relative to open interest)
        can signal informed trading or hedging activity.
        Large volume spikes may precede significant price moves.
    """
    if unusual_df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No unusual activity detected",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color=COLORS["text"])
        )
        return apply_dark_theme(fig)
    
    # Take top 15 by volume
    top_unusual = unusual_df.head(15).copy()
    
    # Create labels
    top_unusual['label'] = top_unusual.apply(
        lambda x: f"${x['strike']:.0f} {x['optionType'].upper()[0]}", axis=1
    )
    
    # Color by option type
    colors = [COLORS["portfolio"] if t == 'call' else COLORS["benchmark"] 
              for t in top_unusual['optionType']]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=top_unusual['label'],
        y=top_unusual['volume'],
        name='Volume',
        marker_color=colors,
        text=top_unusual['vol_oi_ratio'].apply(lambda x: f'{x:.1f}x'),
        textposition='outside',
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Volume: %{y:,.0f}<br>"
            "Vol/OI Ratio: %{text}<br>"
            "<extra></extra>"
        )
    ))
    
    fig.update_layout(
        title={"text": f"{ticker} Unusual Options Activity", "font": {"size": 18}},
        xaxis_title="Strike & Type",
        yaxis_title="Volume",
        height=350
    )
    
    return apply_dark_theme(fig)