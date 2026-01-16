"""
SharpeView - Quantitative Portfolio Analytics
=============================

Author: Hani Syed
Stack: Streamlit, Plotly, yfinance, NumPy, SciPy, Pandas
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Local modules
from portfolio_analyzer import PortfolioAnalyzer, StockAnalyzer, OptionsAnalyzer
from backtesting import BacktestEngine, StrategyType
from visualization import (
    create_cumulative_returns_chart,
    create_correlation_heatmap,
    create_return_distribution_chart,
    create_monte_carlo_chart,
    create_efficient_frontier_chart,
    create_drawdown_chart,
    create_weights_chart,
    create_candlestick_chart,
    create_bollinger_bands_chart,
    create_rsi_chart,
    create_macd_chart,
    create_rolling_metrics_chart,
    create_returns_comparison_chart,
    create_backtest_equity_chart,
    create_backtest_drawdown_chart,
    create_trade_distribution_chart,
    create_monthly_returns_heatmap,
    create_options_chain_table,
    create_iv_smile_chart,
    create_greeks_chart,
    create_put_call_ratio_chart,
    create_max_pain_chart,
    create_iv_surface_chart,
    create_unusual_activity_chart,
    COLORS
)


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="SharpeView - Quantitative Portfolio Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS FOR DARK THEME AND STYLING
# ============================================================================
st.markdown("""
<style>
    /* Import modern font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global dark theme */
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #1a1f2e 50%, #0e1117 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1f2e 0%, #141820 100%);
        border-right: 1px solid #2d3748;
    }
    
    [data-testid="stSidebar"] .stMarkdown h1 {
        color: #00d4aa;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    /* Metric cards styling */
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #1e2433 0%, #252d3d 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }
    
    [data-testid="stMetricLabel"] {
        color: #a0aec0 !important;
        font-weight: 500;
        font-size: 0.9rem !important;
    }
    
    [data-testid="stMetricValue"] {
        color: #fafafa !important;
        font-weight: 700;
        font-size: 1.8rem !important;
    }
    
    [data-testid="stMetricDelta"] > div {
        font-weight: 600;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #fafafa !important;
        font-weight: 600;
    }
    
    h2 {
        border-bottom: 2px solid #00d4aa;
        padding-bottom: 10px;
        margin-top: 2rem;
    }
    
    /* Divider styling */
    hr {
        border-color: #2d3748;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #00d4aa 0%, #00b894 100%);
        color: #0e1117;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #00e6b8 0%, #00cca3 100%);
        box-shadow: 0 4px 15px rgba(0, 212, 170, 0.4);
        transform: translateY(-2px);
    }
    
    /* Input fields */
    .stTextInput > div > div > input,
    .stSelectbox > div > div > div,
    .stDateInput > div > div > input {
        background-color: #1e2433 !important;
        border: 1px solid #2d3748 !important;
        border-radius: 8px !important;
        color: #fafafa !important;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #1e2433;
        border-radius: 8px;
    }
    
    /* Custom info boxes */
    .info-box {
        background: linear-gradient(145deg, #1e2433 0%, #252d3d 100%);
        border-left: 4px solid #00d4aa;
        padding: 1rem 1.5rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
    }
    
    .warning-box {
        background: linear-gradient(145deg, #2d2517 0%, #3d3320 100%);
        border-left: 4px solid #ffd93d;
        padding: 1rem 1.5rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
    }
    
    /* Table styling */
    .dataframe {
        background-color: #1e2433 !important;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #1e2433;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #00d4aa !important;
        color: #0e1117 !important;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SIDEBAR INPUTS
# ============================================================================
with st.sidebar:
    st.markdown("# 📊 SharpeView")
    st.markdown("---")
    
    # Ticker input
    st.markdown("### 📈 Portfolio Assets")
    tickers_input = st.text_input(
        "Enter Tickers (comma-separated)",
        value="AAPL, MSFT, GOOGL, JPM, V",
        help="Enter stock symbols separated by commas (e.g., AAPL, MSFT, SPY)"
    )
    
    st.markdown("### 📅 Date Range")
    col1, col2 = st.columns(2)
    
    with col1:
        start_date = st.date_input(
            "Start Date",
            value=datetime.now() - timedelta(days=365*2),
            max_value=datetime.now() - timedelta(days=30)
        )
    
    with col2:
        end_date = st.date_input(
            "End Date",
            value=datetime.now(),
            max_value=datetime.now()
        )
    
    st.markdown("### 🎯 Benchmark")
    benchmark = st.selectbox(
        "Select Benchmark",
        options=["SPY", "QQQ", "IWM", "DIA", "VTI"],
        index=0,
        help="SPY=S&P 500, QQQ=Nasdaq 100, IWM=Russell 2000, DIA=Dow Jones, VTI=Total Market"
    )
    
    st.markdown("### ⚙️ Parameters")
    risk_free_rate = st.slider(
        "Risk-Free Rate (%)",
        min_value=0.0,
        max_value=10.0,
        value=5.0,
        step=0.25,
        help="Current T-Bill rate for Sharpe Ratio calculation"
    ) / 100
    
    st.markdown("---")
    
    # Run button
    run_analysis = st.button("🚀 Run Analysis", use_container_width=True)
    
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #a0aec0; font-size: 0.8rem;'>
            Built with Streamlit & Plotly<br>
            Powered by Yahoo Finance
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================================
# MAIN DASHBOARD
# ============================================================================
st.markdown(
    """
    <h1 style='text-align: center; color: #fafafa; margin-bottom: 0;'>
        SharpeView - Quantitative Portfolio Analytics
    </h1>
    <p style='text-align: center; color: #a0aec0; font-size: 1.1rem; margin-top: 5px;'>
        Advanced Risk Analysis & Stock Performance Metrics
    </p>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# Initialize session state for analysis results
if "analyzer" not in st.session_state:
    st.session_state.analyzer = None
    st.session_state.analysis_complete = False


def run_portfolio_analysis():
    """Execute the portfolio analysis and store results in session state."""
    # Parse tickers
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    
    if len(tickers) < 2:
        st.error("⚠️ Please enter at least 2 tickers for portfolio analysis.")
        return False
    
    # Create analyzer instance
    analyzer = PortfolioAnalyzer(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        benchmark=benchmark,
        risk_free_rate=risk_free_rate
    )
    
    # Fetch data with progress indicator
    with st.spinner("📡 Fetching market data from Yahoo Finance..."):
        success, message = analyzer.fetch_data()
    
    if not success:
        st.error(f"❌ {message}")
        return False
    
    st.success(f"✅ {message}")
    
    # Store in session state
    st.session_state.analyzer = analyzer
    st.session_state.analysis_complete = True
    return True


# ============================================================================
# INDIVIDUAL STOCK ANALYSIS FUNCTION (Standalone)
# ============================================================================
def render_stock_analysis():
    """Render the individual stock analysis section - works independently."""
    st.markdown("## 🔍 Individual Stock Analysis")
    
    st.markdown(
        """
        <div class='info-box'>
            <strong>Analyze Any Stock:</strong> Enter any ticker symbol for detailed technical 
            and fundamental analysis, including price charts, indicators, and risk metrics.
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Stock input - any ticker
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        stock_ticker = st.text_input(
            "Enter Ticker Symbol",
            value="AAPL",
            key="single_stock_input",
            help="Enter any valid stock ticker (e.g., AAPL, TSLA, NVDA)"
        ).strip().upper()
    
    with col2:
        stock_benchmark = st.selectbox(
            "Benchmark",
            options=["SPY", "QQQ", "IWM", "DIA", "VTI"],
            index=0,
            key="stock_benchmark"
        )
    
    with col3:
        stock_period = st.selectbox(
            "Analysis Period",
            options=["6mo", "1y", "2y", "5y"],
            index=1,
            key="stock_period"
        )
    
    analyze_button = st.button("🔍 Analyze Stock", key="analyze_stock_btn", use_container_width=True)
    
    # Store in session state to persist analysis
    if "stock_analysis_data" not in st.session_state:
        st.session_state.stock_analysis_data = None
        st.session_state.stock_ticker_analyzed = None
    
    if analyze_button and stock_ticker:
        stock_analyzer = StockAnalyzer(
            ticker=stock_ticker,
            benchmark=stock_benchmark,
            risk_free_rate=risk_free_rate
        )
        
        with st.spinner(f"Analyzing {stock_ticker}..."):
            success, message = stock_analyzer.fetch_data(period=stock_period)
        
        if success:
            st.session_state.stock_analysis_data = stock_analyzer
            st.session_state.stock_ticker_analyzed = stock_ticker
            st.success(f"✅ {message}")
        else:
            st.error(f"❌ {message}")
            st.session_state.stock_analysis_data = None
    
    # Display analysis if we have data
    if st.session_state.stock_analysis_data is not None:
        stock_analyzer = st.session_state.stock_analysis_data
        selected_stock = st.session_state.stock_ticker_analyzed
        
        # Get all data
        fundamentals = stock_analyzer.get_fundamental_info()
        tech_df = stock_analyzer.calculate_technical_indicators()
        summary_stats = stock_analyzer.get_summary_stats()
        rolling_df = stock_analyzer.calculate_rolling_metrics(window=30)
        support_resistance = stock_analyzer.calculate_support_resistance()
        
        st.markdown("---")
        
        # Company Info Header
        st.markdown(f"### {fundamentals.get('name', selected_stock)}")
        
        if fundamentals.get('sector'):
            st.markdown(
                f"<p style='color: #a0aec0;'>{fundamentals.get('sector', '')} | {fundamentals.get('industry', '')}</p>",
                unsafe_allow_html=True
            )
        
        # Key Metrics Row
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric(
                "Current Price",
                f"${summary_stats['current_price']:.2f}",
                delta=f"{summary_stats['price_change_1d']*100:+.2f}% today"
            )
        
        with col2:
            st.metric(
                "Total Return",
                f"{summary_stats['total_return']*100:.1f}%"
            )
        
        with col3:
            st.metric(
                "Beta",
                f"{summary_stats['beta']:.2f}",
                delta="vs " + stock_analyzer.benchmark
            )
        
        with col4:
            st.metric(
                "Sharpe Ratio",
                f"{summary_stats['sharpe_ratio']:.2f}"
            )
        
        with col5:
            st.metric(
                "Max Drawdown",
                f"{summary_stats['max_drawdown']*100:.1f}%"
            )
        
        # Fundamental metrics (if available)
        if fundamentals.get('market_cap'):
            st.markdown("#### Fundamental Metrics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                market_cap = fundamentals.get('market_cap', 0)
                if market_cap:
                    if market_cap >= 1e12:
                        cap_str = f"${market_cap/1e12:.2f}T"
                    elif market_cap >= 1e9:
                        cap_str = f"${market_cap/1e9:.2f}B"
                    else:
                        cap_str = f"${market_cap/1e6:.2f}M"
                    st.metric("Market Cap", cap_str)
            
            with col2:
                pe = fundamentals.get('pe_ratio')
                st.metric("P/E Ratio", f"{pe:.2f}" if pe else "N/A")
            
            with col3:
                div_yield = fundamentals.get('dividend_yield')
                st.metric("Dividend Yield", f"{div_yield*100:.2f}%" if div_yield else "N/A")
            
            with col4:
                st.metric(
                    "52W Range",
                    f"${fundamentals.get('52_week_low', 0):.0f} - ${fundamentals.get('52_week_high', 0):.0f}"
                )
        
        # CAPM Analysis
        st.markdown("#### CAPM Analysis")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(
                f"""
                <div style='background: linear-gradient(145deg, #1e2433, #252d3d); 
                            border-radius: 12px; padding: 15px; border: 1px solid #2d3748;'>
                    <p style='color: #a0aec0; margin-bottom: 5px; font-size: 0.85rem;'>Expected Return (CAPM)</p>
                    <p style='color: #00d4aa; font-size: 1.5rem; font-weight: 700; margin: 0;'>
                        {summary_stats['capm_expected_return']*100:.2f}%
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        with col2:
            alpha_color = "#00d4aa" if summary_stats['alpha'] > 0 else "#ff6b6b"
            st.markdown(
                f"""
                <div style='background: linear-gradient(145deg, #1e2433, #252d3d); 
                            border-radius: 12px; padding: 15px; border: 1px solid #2d3748;'>
                    <p style='color: #a0aec0; margin-bottom: 5px; font-size: 0.85rem;'>Jensen's Alpha</p>
                    <p style='color: {alpha_color}; font-size: 1.5rem; font-weight: 700; margin: 0;'>
                        {summary_stats['alpha']*100:+.2f}%
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        with col3:
            st.markdown(
                f"""
                <div style='background: linear-gradient(145deg, #1e2433, #252d3d); 
                            border-radius: 12px; padding: 15px; border: 1px solid #2d3748;'>
                    <p style='color: #a0aec0; margin-bottom: 5px; font-size: 0.85rem;'>Actual Return</p>
                    <p style='color: #667eea; font-size: 1.5rem; font-weight: 700; margin: 0;'>
                        {summary_stats['annualized_return']*100:.2f}%
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        st.markdown(
            """
            <div style='color: #718096; font-size: 0.85rem; margin-top: 10px;'>
                <strong>Alpha</strong> measures excess return vs what CAPM predicts. 
                Positive alpha = stock outperformed risk-adjusted expectations.
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Technical Analysis Charts
        st.markdown("#### Technical Analysis")
        
        # Create tabs for different chart types
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Price & Volume", "📊 Bollinger Bands", "⚡ RSI", "📉 MACD"])
        
        with tab1:
            fig_candle = create_candlestick_chart(tech_df.tail(180), selected_stock)
            st.plotly_chart(fig_candle, use_container_width=True)
        
        with tab2:
            fig_bb = create_bollinger_bands_chart(tech_df.tail(180), selected_stock)
            st.plotly_chart(fig_bb, use_container_width=True)
            st.markdown(
                """
                <div style='color: #718096; font-size: 0.85rem;'>
                    <strong>Bollinger Bands</strong> show volatility. Price near upper band may indicate 
                    overbought conditions; near lower band may indicate oversold.
                </div>
                """,
                unsafe_allow_html=True
            )
        
        with tab3:
            fig_rsi = create_rsi_chart(tech_df.tail(180), selected_stock)
            st.plotly_chart(fig_rsi, use_container_width=True)
            
            current_rsi = tech_df['RSI'].iloc[-1]
            if current_rsi > 70:
                rsi_status = "🔴 Overbought"
            elif current_rsi < 30:
                rsi_status = "🟢 Oversold"
            else:
                rsi_status = "⚪ Neutral"
            
            st.markdown(f"**Current RSI:** {current_rsi:.1f} — {rsi_status}")
        
        with tab4:
            fig_macd = create_macd_chart(tech_df.tail(180), selected_stock)
            st.plotly_chart(fig_macd, use_container_width=True)
            
            macd_val = tech_df['MACD'].iloc[-1]
            signal_val = tech_df['MACD_Signal'].iloc[-1]
            if macd_val > signal_val:
                macd_status = "🟢 Bullish (MACD above Signal)"
            else:
                macd_status = "🔴 Bearish (MACD below Signal)"
            
            st.markdown(f"**MACD Status:** {macd_status}")
        
        # Support & Resistance Levels
        st.markdown("#### Support & Resistance Levels")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Resistance 1", f"${support_resistance['resistance_1']:.2f}")
        with col2:
            st.metric("Current Price", f"${support_resistance['current_price']:.2f}")
        with col3:
            st.metric("Support 1", f"${support_resistance['support_1']:.2f}")
        
        # Rolling Metrics
        st.markdown("#### Rolling Risk Metrics (30-Day Window)")
        fig_rolling = create_rolling_metrics_chart(rolling_df, selected_stock)
        st.plotly_chart(fig_rolling, use_container_width=True)
        
        # Stock vs Benchmark comparison
        st.markdown(f"#### {selected_stock} vs {stock_analyzer.benchmark} Performance")
        fig_comparison = create_returns_comparison_chart(
            stock_analyzer.stock_data,
            stock_analyzer.benchmark_data,
            selected_stock,
            stock_analyzer.benchmark
        )
        st.plotly_chart(fig_comparison, use_container_width=True)


# ============================================================================
# MAIN TABS - Portfolio Analysis, Stock Analysis, Options & Backtesting
# ============================================================================
main_tab1, main_tab2, main_tab3, main_tab4 = st.tabs(["📊 Portfolio Analysis", "🔍 Stock Analysis", "📈 Options Analytics", "⚡ Backtesting"])

# ============================================================================
# TAB 1: PORTFOLIO ANALYSIS
# ============================================================================
with main_tab1:
    # Run analysis when button clicked
    if run_analysis:
        run_portfolio_analysis()
    
    # Display dashboard if analysis is complete
    if st.session_state.analysis_complete and st.session_state.analyzer is not None:
        analyzer = st.session_state.analyzer
        
        # ========================================================================
        # EXECUTIVE SUMMARY SECTION
        # ========================================================================
        st.markdown("## 📋 Executive Summary")
        
        summary = analyzer.get_executive_summary()
        port = summary["portfolio"]
        bench = summary["benchmark"]
        
        # Create 4 columns for key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            delta = port["cumulative_return"] - bench["cumulative_return"]
            st.metric(
                label="Cumulative Return",
                value=f"{port['cumulative_return']*100:.2f}%",
                delta=f"{delta*100:+.2f}% vs Benchmark"
            )
        
        with col2:
            delta = port["volatility"] - bench["volatility"]
            st.metric(
                label="Annual Volatility",
                value=f"{port['volatility']*100:.2f}%",
                delta=f"{delta*100:+.2f}% vs Benchmark",
                delta_color="inverse"
            )
        
        with col3:
            delta = port["sharpe_ratio"] - bench["sharpe_ratio"]
            st.metric(
                label="Sharpe Ratio",
                value=f"{port['sharpe_ratio']:.2f}",
                delta=f"{delta:+.2f} vs Benchmark"
            )
        
        with col4:
            delta = port["max_drawdown"] - bench["max_drawdown"]
            st.metric(
                label="Maximum Drawdown",
                value=f"{port['max_drawdown']*100:.2f}%",
                delta=f"{delta*100:+.2f}% vs Benchmark",
                delta_color="inverse"
            )
        
        # Cumulative returns chart
        st.markdown("### Performance vs Benchmark")
        cumulative_returns = analyzer.calculate_cumulative_returns()
        fig_cumulative = create_cumulative_returns_chart(cumulative_returns)
        st.plotly_chart(fig_cumulative, use_container_width=True)
        
        # Drawdown chart
        st.markdown("### Drawdown Analysis")
        portfolio_returns = analyzer.get_portfolio_returns()
        fig_drawdown = create_drawdown_chart(portfolio_returns, analyzer.benchmark_returns)
        st.plotly_chart(fig_drawdown, use_container_width=True)
        
        # ========================================================================
        # STATISTICAL RISK SECTION
        # ========================================================================
        st.markdown("## 📊 Statistical Risk Analysis")
        
        st.markdown(
            """
            <div class='info-box'>
                <strong>Why This Matters:</strong> Understanding the statistical properties of returns 
                is crucial for risk management. This section demonstrates expertise in 
                correlation analysis, VaR calculations, and distribution analysis.
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Two columns: Correlation and VaR
        col1, col2 = st.columns([1.2, 0.8])
        
        with col1:
            st.markdown("### Asset Correlation Matrix")
            corr_matrix = analyzer.calculate_correlation_matrix()
            fig_corr = create_correlation_heatmap(corr_matrix)
            st.plotly_chart(fig_corr, use_container_width=True)
            
            st.markdown(
                """
                <div style='color: #a0aec0; font-size: 0.9rem;'>
                    <strong>Interpretation:</strong> Values close to 1 indicate assets move together (less diversification).
                    Values near 0 or negative provide diversification benefits.
                </div>
                """,
                unsafe_allow_html=True
            )
        
        with col2:
            st.markdown("### Value at Risk (VaR)")
            var_results = analyzer.calculate_var(confidence=0.95)
            
            st.markdown(
                f"""
                <div style='background: linear-gradient(145deg, #1e2433, #252d3d); 
                            border-radius: 12px; padding: 20px; margin-bottom: 15px;
                            border: 1px solid #2d3748;'>
                    <p style='color: #a0aec0; margin-bottom: 5px; font-size: 0.9rem;'>
                        Historical VaR (95%)
                    </p>
                    <p style='color: #ff6b6b; font-size: 2rem; font-weight: 700; margin: 0;'>
                        {var_results['historical']*100:.2f}%
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            st.markdown(
                f"""
                <div style='background: linear-gradient(145deg, #1e2433, #252d3d); 
                            border-radius: 12px; padding: 20px; margin-bottom: 15px;
                            border: 1px solid #2d3748;'>
                    <p style='color: #a0aec0; margin-bottom: 5px; font-size: 0.9rem;'>
                        Parametric VaR (95%)
                    </p>
                    <p style='color: #667eea; font-size: 2rem; font-weight: 700; margin: 0;'>
                        {var_results['parametric']*100:.2f}%
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            st.markdown(
                f"""
                <div class='warning-box'>
                    <strong>What does this mean?</strong><br>
                    With 95% confidence, you will <strong>not lose more than 
                    {abs(var_results['historical'])*100:.2f}%</strong> in a single day.<br><br>
                    <em>Historical VaR uses actual returns; Parametric VaR assumes normal distribution.</em>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        # Distribution of Returns
        st.markdown("### Distribution of Portfolio Returns")
        dist_stats = analyzer.calculate_distribution_stats()
        fig_dist = create_return_distribution_chart(portfolio_returns, dist_stats)
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Distribution statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Mean Daily Return", f"{dist_stats['mean']*100:.4f}%")
        with col2:
            st.metric("Daily Volatility", f"{dist_stats['std']*100:.4f}%")
        with col3:
            skew_label = "Negative (More downside)" if dist_stats['skewness'] < 0 else "Positive (More upside)"
            st.metric("Skewness", f"{dist_stats['skewness']:.3f}", delta=skew_label, delta_color="off")
        with col4:
            kurt_label = "Fat tails" if dist_stats['kurtosis'] > 0 else "Thin tails"
            st.metric("Excess Kurtosis", f"{dist_stats['kurtosis']:.3f}", delta=kurt_label, delta_color="off")
        
        st.markdown(
            """
            <div class='info-box'>
                <strong>Statistical Insight:</strong> If skewness is negative, extreme losses are more likely 
                than extreme gains. If kurtosis is positive (fat tails), extreme events occur more frequently 
                than a normal distribution predicts—this is why parametric VaR may underestimate risk.
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # ========================================================================
        # MONTE CARLO SIMULATION
        # ========================================================================
        st.markdown("## 🎲 Monte Carlo Simulation")
        
        st.markdown(
            """
            <div class='info-box'>
                <strong>Method:</strong> We simulate 1,000 possible future paths for your portfolio 
                over the next year (252 trading days) using Geometric Brownian Motion. 
                This models the uncertainty in future returns based on historical parameters.
            </div>
            """,
            unsafe_allow_html=True
        )
        
        with st.spinner("Running Monte Carlo simulation (1,000 iterations)..."):
            simulation_paths = analyzer.run_monte_carlo_simulation(
                num_simulations=1000,
                num_days=252
            )
        
        fig_mc = create_monte_carlo_chart(simulation_paths)
        st.plotly_chart(fig_mc, use_container_width=True)
        
        # Monte Carlo summary stats
        final_values = simulation_paths.iloc[-1]
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Median Outcome (50th %ile)",
                f"${final_values.quantile(0.50):.2f}",
                delta=f"{(final_values.quantile(0.50)-1)*100:+.1f}% return"
            )
        with col2:
            st.metric(
                "Best Case (95th %ile)",
                f"${final_values.quantile(0.95):.2f}",
                delta=f"{(final_values.quantile(0.95)-1)*100:+.1f}% return"
            )
        with col3:
            st.metric(
                "Worst Case (5th %ile)",
                f"${final_values.quantile(0.05):.2f}",
                delta=f"{(final_values.quantile(0.05)-1)*100:+.1f}% return"
            )
        with col4:
            prob_positive = (final_values > 1.0).mean() * 100
            st.metric(
                "Probability of Profit",
                f"{prob_positive:.1f}%"
            )
        
        # ========================================================================
        # EFFICIENT FRONTIER
        # ========================================================================
        st.markdown("## 📈 Markowitz Efficient Frontier")
        
        st.markdown(
            """
            <div class='info-box'>
                <strong>Modern Portfolio Theory:</strong> The Efficient Frontier represents all optimal 
                portfolios that offer the highest expected return for a given level of risk. 
                Points below the frontier are suboptimal—you can achieve better risk-adjusted returns.
            </div>
            """,
            unsafe_allow_html=True
        )
        
        with st.spinner("Generating 5,000 random portfolios..."):
            frontier_df, optimal_portfolio, current_portfolio = analyzer.calculate_efficient_frontier(
                num_portfolios=5000
            )
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig_frontier = create_efficient_frontier_chart(frontier_df, optimal_portfolio, current_portfolio)
            st.plotly_chart(fig_frontier, use_container_width=True)
        
        with col2:
            st.markdown("### Current Portfolio (Equal Weight)")
            fig_current_weights = create_weights_chart(
                current_portfolio["weights"],
                "Current Allocation"
            )
            st.plotly_chart(fig_current_weights, use_container_width=True)
            
            st.markdown("### Optimal Portfolio (Max Sharpe)")
            fig_optimal_weights = create_weights_chart(
                optimal_portfolio["weights"],
                "Optimal Allocation"
            )
            st.plotly_chart(fig_optimal_weights, use_container_width=True)
        
        # Optimal portfolio details table
        st.markdown("### Optimal Portfolio Weights")
        weights_df = pd.DataFrame({
            "Ticker": list(optimal_portfolio["weights"].keys()),
            "Current Weight": [f"{v*100:.1f}%" for v in current_portfolio["weights"].values()],
            "Optimal Weight": [f"{v*100:.1f}%" for v in optimal_portfolio["weights"].values()],
            "Change": [
                f"{(o-c)*100:+.1f}%" 
                for c, o in zip(current_portfolio["weights"].values(), optimal_portfolio["weights"].values())
            ]
        })
        st.dataframe(weights_df, use_container_width=True, hide_index=True)
        
        # Comparison metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(
                f"""
                <div style='background: linear-gradient(145deg, #1e2433, #252d3d); 
                            border-radius: 12px; padding: 20px; border: 1px solid #2d3748;'>
                    <h4 style='color: #ffd93d; margin-bottom: 15px;'>Current Portfolio</h4>
                    <p>Expected Return: <strong>{current_portfolio['return']*100:.2f}%</strong></p>
                    <p>Volatility: <strong>{current_portfolio['volatility']*100:.2f}%</strong></p>
                    <p>Sharpe Ratio: <strong>{current_portfolio['sharpe']:.2f}</strong></p>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        with col2:
            st.markdown(
                f"""
                <div style='background: linear-gradient(145deg, #1e2433, #252d3d); 
                            border-radius: 12px; padding: 20px; border: 1px solid #00d4aa;'>
                    <h4 style='color: #00d4aa; margin-bottom: 15px;'>Optimal Portfolio</h4>
                    <p>Expected Return: <strong>{optimal_portfolio['return']*100:.2f}%</strong></p>
                    <p>Volatility: <strong>{optimal_portfolio['volatility']*100:.2f}%</strong></p>
                    <p>Sharpe Ratio: <strong>{optimal_portfolio['sharpe']:.2f}</strong></p>
                </div>
                """,
                unsafe_allow_html=True
            )

    else:
        # Show prompt when no portfolio analysis has been run yet
        st.markdown(
            """
            <div style='text-align: center; padding: 40px 20px;'>
                <h3 style='color: #a0aec0;'>Run Portfolio Analysis</h3>
                <p style='color: #718096; font-size: 1rem;'>
                    Enter your portfolio tickers in the sidebar and click <strong>Run Analysis</strong> 
                    to generate comprehensive risk metrics, Monte Carlo simulations, and portfolio optimization.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

# ============================================================================
# TAB 2: INDIVIDUAL STOCK ANALYSIS (Standalone)
# ============================================================================
with main_tab2:
    render_stock_analysis()

# ============================================================================
# TAB 3: OPTIONS ANALYTICS
# ============================================================================
with main_tab3:
    st.markdown("## 📈 Options Analytics")
    
    st.markdown(
        """
        <div class='info-box'>
            <strong>Options Analysis:</strong> Analyze options chains, implied volatility, 
            Greeks, and market sentiment indicators. Data sourced from Yahoo Finance.
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Options input
    col1, col2 = st.columns([1, 2])
    
    with col1:
        options_ticker = st.text_input(
            "Enter Ticker Symbol",
            value="AAPL",
            key="options_ticker_input",
            help="Enter a stock symbol with available options"
        ).strip().upper()
    
    with col2:
        st.markdown("")  # Spacing
    
    analyze_options_btn = st.button("🔍 Load Options Data", key="analyze_options_btn", use_container_width=True)
    
    # Session state for options
    if "options_analyzer" not in st.session_state:
        st.session_state.options_analyzer = None
        st.session_state.options_ticker = None
    
    if analyze_options_btn and options_ticker:
        options_analyzer = OptionsAnalyzer(
            ticker=options_ticker,
            risk_free_rate=risk_free_rate
        )
        
        with st.spinner(f"Loading options data for {options_ticker}..."):
            success, message = options_analyzer.fetch_data()
        
        if success:
            st.session_state.options_analyzer = options_analyzer
            st.session_state.options_ticker = options_ticker
            st.success(f"✅ {message}")
        else:
            st.error(f"❌ {message}")
            st.session_state.options_analyzer = None
    
    # Display options analysis if data is loaded
    if st.session_state.options_analyzer is not None:
        analyzer = st.session_state.options_analyzer
        ticker = st.session_state.options_ticker
        
        st.markdown("---")
        
        # Current price and expiration selector
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            st.metric("Current Price", f"${analyzer.current_price:.2f}")
        
        with col2:
            selected_expiration = st.selectbox(
                "Select Expiration",
                options=analyzer.expirations,
                key="options_expiration"
            )
        
        with col3:
            st.metric("Available Expirations", len(analyzer.expirations))
        
        if selected_expiration:
            # Get options chain for selected expiration
            calls, puts = analyzer.get_option_chain(selected_expiration)
            
            if calls is not None and puts is not None:
                # Add Greeks to chains
                calls_with_greeks = analyzer.add_greeks_to_chain(calls, selected_expiration)
                puts_with_greeks = analyzer.add_greeks_to_chain(puts, selected_expiration)
                
                # Put/Call Ratio Analysis
                st.markdown("### 📊 Put/Call Ratio & Market Sentiment")
                
                pc_data = analyzer.get_put_call_ratio(selected_expiration)
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    ratio = pc_data.get('oi_ratio', 0)
                    sentiment = "Bearish" if ratio > 1 else "Bullish" if ratio < 0.7 else "Neutral"
                    st.metric("P/C Ratio (OI)", f"{ratio:.2f}", delta=sentiment, delta_color="off")
                
                with col2:
                    st.metric("Call Volume", f"{pc_data.get('call_volume', 0):,.0f}")
                
                with col3:
                    st.metric("Put Volume", f"{pc_data.get('put_volume', 0):,.0f}")
                
                with col4:
                    st.metric("Total Open Interest", f"{pc_data.get('total_oi', 0):,.0f}")
                
                # Put/Call ratio chart
                fig_pc = create_put_call_ratio_chart(pc_data, ticker)
                st.plotly_chart(fig_pc, use_container_width=True)
                
                # Max Pain Analysis
                st.markdown("### 🎯 Max Pain Analysis")
                
                max_pain_data = analyzer.get_max_pain(selected_expiration)
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Max Pain Strike", f"${max_pain_data.get('max_pain_strike', 0):.2f}")
                
                with col2:
                    st.metric("Current Price", f"${max_pain_data.get('current_price', 0):.2f}")
                
                with col3:
                    distance = max_pain_data.get('distance_pct', 0)
                    st.metric("Distance to Max Pain", f"{distance:+.2f}%")
                
                fig_maxpain = create_max_pain_chart(calls, puts, max_pain_data, ticker)
                st.plotly_chart(fig_maxpain, use_container_width=True)
                
                st.markdown(
                    """
                    <div style='color: #718096; font-size: 0.85rem;'>
                        <strong>Max Pain Theory:</strong> Options tend to expire at the strike price where 
                        the most option holders lose money. This can act as a magnet for price near expiration.
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
                # Open Interest Chart
                st.markdown("### 📊 Open Interest Distribution")
                fig_oi = create_options_chain_table(calls, puts, analyzer.current_price)
                st.plotly_chart(fig_oi, use_container_width=True)
                
                # Implied Volatility Analysis
                st.markdown("### 📈 Implied Volatility Analysis")
                
                # IV Smile
                fig_smile = create_iv_smile_chart(calls, puts, analyzer.current_price, selected_expiration)
                st.plotly_chart(fig_smile, use_container_width=True)
                
                st.markdown(
                    """
                    <div style='color: #718096; font-size: 0.85rem;'>
                        <strong>IV Smile:</strong> The pattern of implied volatility across strikes. 
                        Higher IV for OTM puts typically reflects demand for downside protection.
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
                # IV Surface (3D)
                st.markdown("### 🌐 Implied Volatility Surface")
                iv_surface_data = analyzer.get_iv_surface_data(analyzer.expirations[:6])
                fig_surface = create_iv_surface_chart(iv_surface_data, ticker)
                st.plotly_chart(fig_surface, use_container_width=True)
                
                # Greeks Analysis
                st.markdown("### 🔢 Options Greeks")
                
                st.markdown(
                    """
                    <div class='info-box'>
                        <strong>Greeks</strong> measure option sensitivity to various factors:
                        <ul>
                            <li><strong>Delta (Δ):</strong> Price change per $1 move in underlying</li>
                            <li><strong>Gamma (Γ):</strong> Rate of delta change</li>
                            <li><strong>Theta (Θ):</strong> Daily time decay</li>
                            <li><strong>Vega (ν):</strong> Sensitivity to 1% volatility change</li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
                # Combine calls and puts for Greeks charts
                all_options = pd.concat([calls_with_greeks, puts_with_greeks], ignore_index=True)
                
                # Greeks tabs
                greek_tab1, greek_tab2, greek_tab3, greek_tab4 = st.tabs(["Delta", "Gamma", "Theta", "Vega"])
                
                with greek_tab1:
                    fig_delta = create_greeks_chart(all_options, 'delta', analyzer.current_price)
                    st.plotly_chart(fig_delta, use_container_width=True)
                    st.markdown(
                        """
                        <div style='color: #718096; font-size: 0.85rem;'>
                            <strong>Delta</strong> ranges from 0 to 1 for calls, -1 to 0 for puts. 
                            ATM options have ~0.5/-0.5 delta. Also approximates probability of expiring ITM.
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                with greek_tab2:
                    fig_gamma = create_greeks_chart(all_options, 'gamma', analyzer.current_price)
                    st.plotly_chart(fig_gamma, use_container_width=True)
                    st.markdown(
                        """
                        <div style='color: #718096; font-size: 0.85rem;'>
                            <strong>Gamma</strong> is highest for ATM options and increases as expiration approaches. 
                            High gamma means delta changes rapidly with price movement.
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                with greek_tab3:
                    fig_theta = create_greeks_chart(all_options, 'theta', analyzer.current_price)
                    st.plotly_chart(fig_theta, use_container_width=True)
                    st.markdown(
                        """
                        <div style='color: #718096; font-size: 0.85rem;'>
                            <strong>Theta</strong> is the daily time decay. Always negative for long options.
                            Accelerates as expiration approaches, especially for ATM options.
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                with greek_tab4:
                    fig_vega = create_greeks_chart(all_options, 'vega', analyzer.current_price)
                    st.plotly_chart(fig_vega, use_container_width=True)
                    st.markdown(
                        """
                        <div style='color: #718096; font-size: 0.85rem;'>
                            <strong>Vega</strong> shows sensitivity to implied volatility changes.
                            Higher for longer-dated and ATM options.
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                # Unusual Activity
                st.markdown("### 🚨 Unusual Options Activity")
                
                unusual = analyzer.get_unusual_activity(selected_expiration, volume_threshold=2.0)
                
                if not unusual.empty:
                    fig_unusual = create_unusual_activity_chart(unusual, ticker)
                    st.plotly_chart(fig_unusual, use_container_width=True)
                    
                    st.markdown(
                        """
                        <div style='color: #718096; font-size: 0.85rem;'>
                            <strong>Unusual Activity:</strong> Options with volume significantly higher than 
                            open interest may indicate new positions being opened, potentially by informed traders.
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    st.info("No unusual activity detected for this expiration (Volume/OI ratio < 2.0)")
                
                # Options Chain Tables
                st.markdown("### 📋 Options Chain Data")
                
                chain_tab1, chain_tab2 = st.tabs(["📈 Calls", "📉 Puts"])
                
                with chain_tab1:
                    # Display calls table
                    display_cols = ['strike', 'lastPrice', 'bid', 'ask', 'volume', 
                                   'openInterest', 'impliedVolatility', 'ITM', 
                                   'calc_delta', 'calc_gamma', 'calc_theta']
                    available_cols = [c for c in display_cols if c in calls_with_greeks.columns]
                    
                    calls_display = calls_with_greeks[available_cols].copy()
                    calls_display.columns = ['Strike', 'Last', 'Bid', 'Ask', 'Volume', 
                                            'OI', 'IV', 'ITM', 'Delta', 'Gamma', 'Theta'][:len(available_cols)]
                    
                    # Format columns
                    if 'IV' in calls_display.columns:
                        calls_display['IV'] = calls_display['IV'].apply(lambda x: f"{x*100:.1f}%" if pd.notna(x) else "N/A")
                    
                    st.dataframe(calls_display, use_container_width=True, hide_index=True)
                
                with chain_tab2:
                    # Display puts table
                    available_cols = [c for c in display_cols if c in puts_with_greeks.columns]
                    
                    puts_display = puts_with_greeks[available_cols].copy()
                    puts_display.columns = ['Strike', 'Last', 'Bid', 'Ask', 'Volume', 
                                           'OI', 'IV', 'ITM', 'Delta', 'Gamma', 'Theta'][:len(available_cols)]
                    
                    if 'IV' in puts_display.columns:
                        puts_display['IV'] = puts_display['IV'].apply(lambda x: f"{x*100:.1f}%" if pd.notna(x) else "N/A")
                    
                    st.dataframe(puts_display, use_container_width=True, hide_index=True)
            else:
                st.error("Could not load options chain data for this expiration.")
    
    else:
        # Show instructions when no options data is loaded
        st.markdown(
            """
            <div style='text-align: center; padding: 40px 20px;'>
                <h3 style='color: #a0aec0;'>Load Options Data</h3>
                <p style='color: #718096; font-size: 1rem;'>
                    Enter a ticker symbol above and click <strong>Load Options Data</strong> 
                    to analyze options chains, implied volatility, and Greeks.
                </p>
                <p style='color: #718096; font-size: 0.9rem; margin-top: 20px;'>
                    <strong>Features include:</strong><br>
                    • Options chain with calculated Greeks<br>
                    • Implied Volatility smile and surface<br>
                    • Put/Call ratio analysis<br>
                    • Max Pain calculation<br>
                    • Unusual activity detection
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

# ============================================================================
# TAB 4: BACKTESTING ENGINE
# ============================================================================
with main_tab4:
    st.markdown("## ⚡ Strategy Backtesting")
    
    st.markdown(
        """
        <div class='info-box'>
            <strong>Backtesting Engine:</strong> Test trading strategies on historical data.
            Compare strategy performance against buy & hold, analyze trade statistics,
            and evaluate risk-adjusted returns.
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Backtesting inputs
    col1, col2, col3 = st.columns(3)
    
    with col1:
        bt_ticker = st.text_input(
            "Ticker Symbol",
            value="AAPL",
            key="bt_ticker",
            help="Stock to backtest strategy on"
        ).strip().upper()
    
    with col2:
        bt_strategy = st.selectbox(
            "Trading Strategy",
            options=[s.value for s in StrategyType],
            index=0,
            key="bt_strategy",
            help="Select a trading strategy to test"
        )
    
    with col3:
        bt_initial_capital = st.number_input(
            "Initial Capital ($)",
            min_value=1000,
            max_value=1000000,
            value=10000,
            step=1000,
            key="bt_capital"
        )
    
    # Date range
    col1, col2, col3 = st.columns(3)
    
    with col1:
        bt_start = st.date_input(
            "Start Date",
            value=datetime.now() - timedelta(days=365*3),
            key="bt_start"
        )
    
    with col2:
        bt_end = st.date_input(
            "End Date",
            value=datetime.now(),
            key="bt_end"
        )
    
    with col3:
        bt_transaction_cost = st.slider(
            "Transaction Cost (%)",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.05,
            key="bt_cost",
            help="Cost per trade as percentage"
        ) / 100
    
    # Strategy parameters expander
    with st.expander("⚙️ Strategy Parameters", expanded=False):
        st.markdown("Adjust parameters for the selected strategy:")
        
        param_col1, param_col2, param_col3 = st.columns(3)
        
        with param_col1:
            st.markdown("**SMA Crossover**")
            sma_fast = st.number_input("Fast SMA Period", 5, 50, 20, key="sma_fast")
            sma_slow = st.number_input("Slow SMA Period", 20, 200, 50, key="sma_slow")
        
        with param_col2:
            st.markdown("**RSI**")
            rsi_period = st.number_input("RSI Period", 5, 30, 14, key="rsi_period")
            rsi_oversold = st.number_input("Oversold Level", 10, 40, 30, key="rsi_oversold")
            rsi_overbought = st.number_input("Overbought Level", 60, 90, 70, key="rsi_overbought")
        
        with param_col3:
            st.markdown("**MACD**")
            macd_fast = st.number_input("Fast EMA", 5, 20, 12, key="macd_fast")
            macd_slow = st.number_input("Slow EMA", 15, 50, 26, key="macd_slow")
            macd_signal = st.number_input("Signal Line", 5, 15, 9, key="macd_signal")
    
    # Run backtest button
    run_backtest = st.button("🚀 Run Backtest", key="run_backtest", use_container_width=True)
    
    # Session state for backtest results
    if "backtest_result" not in st.session_state:
        st.session_state.backtest_result = None
        st.session_state.backtest_ticker = None
    
    if run_backtest:
        # Map strategy name to enum
        strategy_map = {s.value: s for s in StrategyType}
        selected_strategy = strategy_map.get(bt_strategy, StrategyType.SMA_CROSSOVER)
        
        # Build parameters
        params = {
            'sma_fast': sma_fast,
            'sma_slow': sma_slow,
            'rsi_period': rsi_period,
            'rsi_oversold': rsi_oversold,
            'rsi_overbought': rsi_overbought,
            'macd_fast': macd_fast,
            'macd_slow': macd_slow,
            'macd_signal': macd_signal,
        }
        
        # Create engine
        engine = BacktestEngine(
            ticker=bt_ticker,
            start_date=bt_start,
            end_date=bt_end,
            initial_capital=bt_initial_capital,
            transaction_cost=bt_transaction_cost,
            benchmark="SPY"
        )
        
        with st.spinner(f"Fetching data and running backtest for {bt_ticker}..."):
            success, message = engine.fetch_data()
        
        if success:
            with st.spinner("Executing strategy..."):
                result = engine.run_backtest(selected_strategy, params)
            
            st.session_state.backtest_result = result
            st.session_state.backtest_ticker = bt_ticker
            st.success(f"✅ Backtest completed: {len(result.trades)} trades executed")
        else:
            st.error(f"❌ {message}")
    
    # Display results
    if st.session_state.backtest_result is not None:
        result = st.session_state.backtest_result
        ticker = st.session_state.backtest_ticker
        
        st.markdown("---")
        
        # Performance Summary
        st.markdown("### 📈 Performance Summary")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            delta = result.total_return - result.benchmark_return
            st.metric(
                "Total Return",
                f"{result.total_return*100:.2f}%",
                delta=f"{delta*100:+.2f}% vs Buy & Hold"
            )
        
        with col2:
            st.metric(
                "Annualized Return",
                f"{result.annualized_return*100:.2f}%"
            )
        
        with col3:
            st.metric(
                "Sharpe Ratio",
                f"{result.sharpe_ratio:.2f}"
            )
        
        with col4:
            st.metric(
                "Max Drawdown",
                f"{result.max_drawdown*100:.2f}%"
            )
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Volatility", f"{result.volatility*100:.2f}%")
        
        with col2:
            st.metric("Sortino Ratio", f"{result.sortino_ratio:.2f}")
        
        with col3:
            st.metric("Calmar Ratio", f"{result.calmar_ratio:.2f}")
        
        with col4:
            st.metric("VaR (95%)", f"{result.var_95*100:.2f}%")
        
        # Equity curve chart
        st.markdown("### 💰 Equity Curve")
        fig_equity = create_backtest_equity_chart(
            result.equity_curve,
            result.benchmark_curve,
            result.signals,
            ticker
        )
        st.plotly_chart(fig_equity, use_container_width=True)
        
        # Drawdown chart
        fig_dd = create_backtest_drawdown_chart(result.equity_curve)
        st.plotly_chart(fig_dd, use_container_width=True)
        
        # Trade Statistics
        st.markdown("### 📊 Trade Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Trades", result.total_trades)
        
        with col2:
            st.metric("Win Rate", f"{result.win_rate*100:.1f}%")
        
        with col3:
            st.metric("Profit Factor", f"{result.profit_factor:.2f}" if result.profit_factor < 999 else "∞")
        
        with col4:
            st.metric("Avg Trade Duration", f"{result.avg_trade_duration:.1f} days")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Winning Trades", result.winning_trades)
        
        with col2:
            st.metric("Losing Trades", result.losing_trades)
        
        with col3:
            st.metric("Avg Win", f"${result.avg_win:.2f}")
        
        with col4:
            st.metric("Avg Loss", f"${result.avg_loss:.2f}")
        
        # Charts row
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📉 Trade Distribution")
            fig_trades = create_trade_distribution_chart(result.trades)
            st.plotly_chart(fig_trades, use_container_width=True)
        
        with col2:
            st.markdown("### 📅 Monthly Returns")
            fig_monthly = create_monthly_returns_heatmap(result.equity_curve)
            st.plotly_chart(fig_monthly, use_container_width=True)
        
        # Risk Metrics
        st.markdown("### ⚠️ Risk Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            alpha_color = "#00d4aa" if result.alpha > 0 else "#ff6b6b"
            st.markdown(
                f"""
                <div style='background: linear-gradient(145deg, #1e2433, #252d3d); 
                            border-radius: 12px; padding: 15px; border: 1px solid #2d3748;'>
                    <p style='color: #a0aec0; margin-bottom: 5px; font-size: 0.85rem;'>Alpha (Jensen's)</p>
                    <p style='color: {alpha_color}; font-size: 1.5rem; font-weight: 700; margin: 0;'>
                        {result.alpha*100:+.2f}%
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        with col2:
            st.markdown(
                f"""
                <div style='background: linear-gradient(145deg, #1e2433, #252d3d); 
                            border-radius: 12px; padding: 15px; border: 1px solid #2d3748;'>
                    <p style='color: #a0aec0; margin-bottom: 5px; font-size: 0.85rem;'>Beta</p>
                    <p style='color: #667eea; font-size: 1.5rem; font-weight: 700; margin: 0;'>
                        {result.beta:.2f}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        with col3:
            st.markdown(
                f"""
                <div style='background: linear-gradient(145deg, #1e2433, #252d3d); 
                            border-radius: 12px; padding: 15px; border: 1px solid #2d3748;'>
                    <p style='color: #a0aec0; margin-bottom: 5px; font-size: 0.85rem;'>Max DD Duration</p>
                    <p style='color: #ffd93d; font-size: 1.5rem; font-weight: 700; margin: 0;'>
                        {result.max_drawdown_duration} days
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        with col4:
            strategy_won = result.total_return > result.benchmark_return
            verdict = "✅ Strategy Wins" if strategy_won else "❌ Buy & Hold Wins"
            st.markdown(
                f"""
                <div style='background: linear-gradient(145deg, #1e2433, #252d3d); 
                            border-radius: 12px; padding: 15px; border: 1px solid #2d3748;'>
                    <p style='color: #a0aec0; margin-bottom: 5px; font-size: 0.85rem;'>Verdict</p>
                    <p style='font-size: 1.2rem; font-weight: 700; margin: 0;'>
                        {verdict}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        # Trade log
        if result.trades:
            with st.expander("📋 Trade Log", expanded=False):
                trade_data = []
                for i, t in enumerate(result.trades, 1):
                    if t.exit_date:
                        trade_data.append({
                            "#": i,
                            "Entry Date": t.entry_date.strftime("%Y-%m-%d"),
                            "Entry Price": f"${t.entry_price:.2f}",
                            "Exit Date": t.exit_date.strftime("%Y-%m-%d"),
                            "Exit Price": f"${t.exit_price:.2f}",
                            "P&L": f"${t.pnl:.2f}",
                            "Return": f"{t.pnl_pct*100:.2f}%"
                        })
                
                if trade_data:
                    trade_df = pd.DataFrame(trade_data)
                    st.dataframe(trade_df, use_container_width=True, hide_index=True)
    
    else:
        # Show instructions when no backtest has been run
        st.markdown(
            """
            <div style='text-align: center; padding: 40px 20px;'>
                <h3 style='color: #a0aec0;'>Configure and Run a Backtest</h3>
                <p style='color: #718096; font-size: 1rem;'>
                    Select a ticker, strategy, and parameters above, then click <strong>Run Backtest</strong> 
                    to test your trading strategy on historical data.
                </p>
                <p style='color: #718096; font-size: 0.9rem; margin-top: 20px;'>
                    <strong>Available Strategies:</strong><br>
                    • <strong>SMA Crossover:</strong> Buy when fast SMA crosses above slow SMA<br>
                    • <strong>RSI:</strong> Buy on oversold, sell on overbought<br>
                    • <strong>MACD:</strong> Buy when MACD crosses above signal line<br>
                    • <strong>Bollinger Bands:</strong> Buy at lower band, sell at upper band<br>
                    • <strong>Buy & Hold:</strong> Baseline comparison
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #a0aec0; padding: 20px;'>
        <p style='font-size: 0.9rem;'>
            <strong>SharpeView</strong> | Quantitative Portfolio Analytics & Stock Analysis
        </p>
        <p style='font-size: 0.8rem;'>
            Data provided by Yahoo Finance | Built with Streamlit & Plotly
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
