"""
Portfolio Analyzer Module
=========================
This module contains the PortfolioAnalyzer class which handles all financial
data fetching, metric calculations, and statistical analysis.

"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
from scipy.optimize import minimize
from typing import Tuple, Dict, List, Optional
from datetime import datetime, timedelta


class PortfolioAnalyzer:
    """
    A comprehensive portfolio analytics engine that calculates key risk metrics,
    performs Monte Carlo simulations, and optimizes portfolio weights using
    Modern Portfolio Theory (Markowitz).
    
    Attributes:
        tickers (List[str]): List of stock ticker symbols
        start_date (datetime): Analysis start date
        end_date (datetime): Analysis end date
        benchmark (str): Benchmark ticker for comparison (default: SPY)
        risk_free_rate (float): Annual risk-free rate for Sharpe calculations
    """
    
    # Annualization factor: ~252 trading days per year
    TRADING_DAYS_PER_YEAR = 252
    
    def __init__(
        self,
        tickers: List[str],
        start_date: datetime,
        end_date: datetime,
        benchmark: str = "SPY",
        risk_free_rate: float = 0.05
    ):
        """
        Initialize the PortfolioAnalyzer with user-specified parameters.
        
        Args:
            tickers: Stock symbols to analyze (e.g., ["AAPL", "MSFT", "JPM"])
            start_date: Beginning of analysis period
            end_date: End of analysis period
            benchmark: Market benchmark for relative performance (default SPY = S&P 500)
            risk_free_rate: Current risk-free rate (T-bill rate) for excess return calcs
        """
        self.tickers = [t.strip().upper() for t in tickers]
        self.start_date = start_date
        self.end_date = end_date
        self.benchmark = benchmark.strip().upper()
        self.risk_free_rate = risk_free_rate
        
        # Data containers - populated by fetch_data()
        self.prices: Optional[pd.DataFrame] = None
        self.returns: Optional[pd.DataFrame] = None
        self.benchmark_prices: Optional[pd.Series] = None
        self.benchmark_returns: Optional[pd.Series] = None
        
        # Equal-weight portfolio by default
        self.weights = np.array([1.0 / len(self.tickers)] * len(self.tickers))
    
    def fetch_data(self) -> Tuple[bool, str]:
        """
        Fetch OHLCV data from Yahoo Finance for all tickers and benchmark.
        
        Returns:
            Tuple of (success: bool, message: str)
            
        Financial Logic:
            We use Adjusted Close prices which account for dividends and stock splits.
            This gives us the true total return an investor would have received.
        """
        try:
            # Combine all tickers for single bulk download (more efficient)
            all_tickers = list(set(self.tickers + [self.benchmark]))
            
            # yfinance 1.0 bulk download - simpler and handles rate limits better
            data = yf.download(
                tickers=all_tickers,
                start=self.start_date,
                end=self.end_date,
                progress=False,
                auto_adjust=True,
                group_by='ticker'  # Group by ticker for easier extraction
            )
            
            if data.empty:
                return False, "No data returned. Check ticker symbols and date range, or wait if rate limited."
            
            # Extract Close prices from the grouped data
            prices_dict = {}
            
            if len(all_tickers) == 1:
                # Single ticker: columns are just ['Open', 'High', 'Low', 'Close', 'Volume']
                ticker = all_tickers[0]
                if 'Close' in data.columns:
                    prices_dict[ticker] = data['Close']
            else:
                # Multiple tickers: columns are MultiIndex (ticker, field)
                for ticker in all_tickers:
                    try:
                        if ticker in data.columns.get_level_values(0):
                            prices_dict[ticker] = data[ticker]['Close']
                    except (KeyError, TypeError):
                        # Try alternative column structure
                        if ('Close', ticker) in data.columns:
                            prices_dict[ticker] = data[('Close', ticker)]
            
            if not prices_dict:
                return False, "Could not extract price data. The data format may have changed."
            
            # Combine into DataFrame
            prices = pd.DataFrame(prices_dict)
            
            # Check for missing tickers
            missing = [t for t in self.tickers if t not in prices.columns or prices[t].isna().all()]
            if missing:
                return False, f"No data for tickers: {', '.join(missing)}. Check symbols or try again later."
            
            # Check benchmark
            if self.benchmark not in prices.columns or prices[self.benchmark].isna().all():
                return False, f"No data for benchmark: {self.benchmark}"
            
            # Separate portfolio prices from benchmark and drop NaN rows
            self.prices = prices[self.tickers].dropna()
            self.benchmark_prices = prices[self.benchmark].dropna()
            
            # Align dates between portfolio and benchmark
            common_dates = self.prices.index.intersection(self.benchmark_prices.index)
            if len(common_dates) < 10:
                return False, "Not enough overlapping data between portfolio and benchmark."
            
            self.prices = self.prices.loc[common_dates]
            self.benchmark_prices = self.benchmark_prices.loc[common_dates]
            
            # Calculate daily log returns
            # Log returns are additive over time and approximate normal distribution better
            # Formula: r_t = ln(P_t / P_{t-1})
            self.returns = np.log(self.prices / self.prices.shift(1)).dropna()
            self.benchmark_returns = np.log(
                self.benchmark_prices / self.benchmark_prices.shift(1)
            ).dropna()
            
            # Align returns
            common_dates = self.returns.index.intersection(self.benchmark_returns.index)
            self.returns = self.returns.loc[common_dates]
            self.benchmark_returns = self.benchmark_returns.loc[common_dates]
            
            return True, f"Successfully loaded {len(self.prices)} days of data."
            
        except Exception as e:
            error_str = str(e).lower()
            if "rate" in error_str or "limit" in error_str or "too many" in error_str:
                return False, "Rate limited by Yahoo Finance. Please wait 1-2 minutes and try again."
            return False, f"Error fetching data: {str(e)}"
    
    def get_portfolio_returns(self) -> pd.Series:
        """
        Calculate weighted portfolio returns.
        
        Financial Logic:
            Portfolio return = sum of (weight_i * return_i) for all assets
            This is a linear combination assuming no rebalancing within periods.
        """
        # Dot product of returns matrix with weight vector
        portfolio_returns = self.returns.dot(self.weights)
        portfolio_returns.name = "Portfolio"
        return portfolio_returns
    
    def calculate_cumulative_returns(self) -> pd.DataFrame:
        """
        Calculate cumulative returns for portfolio and benchmark.
        
        Financial Logic:
            Cumulative return shows growth of $1 invested at the start.
            For log returns: cumulative = exp(sum of log returns)
            We use cumsum() for log returns, then exp() to get price levels.
        """
        portfolio_returns = self.get_portfolio_returns()
        
        # Cumulative sum of log returns, then exponentiate
        portfolio_cumulative = np.exp(portfolio_returns.cumsum()) - 1
        benchmark_cumulative = np.exp(self.benchmark_returns.cumsum()) - 1
        
        return pd.DataFrame({
            "Portfolio": portfolio_cumulative,
            "Benchmark": benchmark_cumulative
        })
    
    def calculate_volatility(self, annualize: bool = True) -> Tuple[float, float]:
        """
        Calculate portfolio and benchmark volatility (standard deviation of returns).
        
        Args:
            annualize: If True, scale to annual volatility
            
        Returns:
            Tuple of (portfolio_volatility, benchmark_volatility)
            
        Financial Logic:
            Volatility = standard deviation of returns
            Annualized volatility = daily_vol * sqrt(252)
            This scaling assumes returns are independent (not always true, but standard practice)
        """
        portfolio_returns = self.get_portfolio_returns()
        
        portfolio_vol = portfolio_returns.std()
        benchmark_vol = self.benchmark_returns.std()
        
        if annualize:
            # Annualize using square root of time rule
            factor = np.sqrt(self.TRADING_DAYS_PER_YEAR)
            portfolio_vol *= factor
            benchmark_vol *= factor
        
        return portfolio_vol, benchmark_vol
    
    def calculate_sharpe_ratio(self) -> Tuple[float, float]:
        """
        Calculate Sharpe Ratio for portfolio and benchmark.
        
        Returns:
            Tuple of (portfolio_sharpe, benchmark_sharpe)
            
        Financial Logic:
            Sharpe Ratio = (Return - Risk_Free_Rate) / Volatility
            It measures risk-adjusted return, i.e., excess return per unit of risk.
            Higher Sharpe = better risk-adjusted performance.
            Typically: < 1.0 = suboptimal, 1.0-2.0 = good, > 2.0 = excellent
        """
        portfolio_returns = self.get_portfolio_returns()
        
        # Annualized returns
        ann_portfolio_return = portfolio_returns.mean() * self.TRADING_DAYS_PER_YEAR
        ann_benchmark_return = self.benchmark_returns.mean() * self.TRADING_DAYS_PER_YEAR
        
        # Annualized volatility
        port_vol, bench_vol = self.calculate_volatility(annualize=True)
        
        # Sharpe calculation: (return - risk_free) / volatility
        portfolio_sharpe = (ann_portfolio_return - self.risk_free_rate) / port_vol
        benchmark_sharpe = (ann_benchmark_return - self.risk_free_rate) / bench_vol
        
        return portfolio_sharpe, benchmark_sharpe
    
    def calculate_max_drawdown(self) -> Tuple[float, float]:
        """
        Calculate Maximum Drawdown for portfolio and benchmark.
        
        Returns:
            Tuple of (portfolio_max_dd, benchmark_max_dd) as negative percentages
            
        Financial Logic:
            Maximum Drawdown = largest peak-to-trough decline
            It measures the worst loss from a peak before recovering.
            Critical risk metric: tells you the worst historical loss scenario.
            Formula: (Trough - Peak) / Peak
        """
        portfolio_returns = self.get_portfolio_returns()
        
        # Calculate cumulative wealth (growth of $1)
        portfolio_wealth = (1 + portfolio_returns).cumprod()
        benchmark_wealth = (1 + self.benchmark_returns).cumprod()
        
        # Running maximum (high water mark)
        portfolio_peak = portfolio_wealth.cummax()
        benchmark_peak = benchmark_wealth.cummax()
        
        # Drawdown = (current - peak) / peak
        portfolio_dd = (portfolio_wealth - portfolio_peak) / portfolio_peak
        benchmark_dd = (benchmark_wealth - benchmark_peak) / benchmark_peak
        
        return portfolio_dd.min(), benchmark_dd.min()
    
    def calculate_correlation_matrix(self) -> pd.DataFrame:
        """
        Calculate correlation matrix between all assets.
        
        Financial Logic:
            Correlation measures how assets move together (-1 to +1).
            - Correlation = 1: Perfect positive relationship (move together)
            - Correlation = 0: No linear relationship
            - Correlation = -1: Perfect negative relationship (move opposite)
            
            Diversification benefit comes from low/negative correlations.
            If all assets are highly correlated, portfolio risk reduction is minimal.
        """
        return self.returns.corr()
    
    def calculate_var(self, confidence: float = 0.95) -> Dict[str, float]:
        """
        Calculate Value at Risk using Historical and Parametric methods.
        
        Args:
            confidence: Confidence level (e.g., 0.95 for 95%)
            
        Returns:
            Dictionary with 'historical' and 'parametric' VaR values
            
        Financial Logic:
            VaR answers: "What is the maximum loss over a given period with X% confidence?"
            
            Historical VaR: Uses actual return distribution
                - Sort returns, find the (1-confidence) percentile
                - Non-parametric, captures fat tails
            
            Parametric VaR: Assumes normal distribution
                - VaR = mean - z_score * std_dev
                - Faster but assumes normality (may underestimate tail risk)
        """
        portfolio_returns = self.get_portfolio_returns()
        
        # Historical VaR: actual percentile of returns
        # For 95% confidence, we want the 5th percentile (worst 5% of days)
        historical_var = np.percentile(portfolio_returns, (1 - confidence) * 100)
        
        # Parametric VaR: assumes normal distribution
        # z-score for 95% confidence is ~1.645 (one-tailed)
        mean = portfolio_returns.mean()
        std = portfolio_returns.std()
        z_score = stats.norm.ppf(1 - confidence)  # Negative value
        parametric_var = mean + z_score * std  # Note: z_score is negative
        
        return {
            "historical": historical_var,
            "parametric": parametric_var,
            "confidence": confidence
        }
    
    def calculate_distribution_stats(self) -> Dict[str, float]:
        """
        Calculate distribution statistics (skewness, kurtosis) for returns.
        
        Returns:
            Dictionary with mean, std, skewness, kurtosis
            
        Financial Logic:
            Skewness: Measures asymmetry of the distribution
                - Negative skew = more extreme losses than gains (bad for investors)
                - Positive skew = more extreme gains than losses (good)
            
            Kurtosis: Measures "fat tails" (excess kurtosis, normal = 0)
                - High kurtosis = more extreme events than normal distribution
                - Financial returns typically have positive excess kurtosis
                
            These stats help assess whether normal distribution assumptions are valid.
        """
        portfolio_returns = self.get_portfolio_returns()
        
        return {
            "mean": portfolio_returns.mean(),
            "std": portfolio_returns.std(),
            "skewness": stats.skew(portfolio_returns),
            "kurtosis": stats.kurtosis(portfolio_returns),  # Excess kurtosis
            "min": portfolio_returns.min(),
            "max": portfolio_returns.max()
        }
    
    def run_monte_carlo_simulation(
        self,
        num_simulations: int = 1000,
        num_days: int = 252
    ) -> pd.DataFrame:
        """
        Run Monte Carlo simulation to project future portfolio values.
        
        Args:
            num_simulations: Number of simulation paths
            num_days: Projection horizon in trading days (252 = 1 year)
            
        Returns:
            DataFrame with simulation paths (columns = simulations, rows = days)
            
        Financial Logic:
            Monte Carlo uses random sampling to model uncertainty.
            
            Method: Geometric Brownian Motion (GBM)
            - Assumes returns follow: dS/S = μdt + σdW
            - μ (drift) = expected return, σ = volatility, dW = random shock
            
            For each simulation:
            1. Generate random daily returns from historical distribution
            2. Compound them forward to get price path
            
            Result shows range of possible outcomes, useful for risk planning.
        """
        portfolio_returns = self.get_portfolio_returns()
        
        # Historical parameters for simulation
        daily_mean = portfolio_returns.mean()
        daily_std = portfolio_returns.std()
        
        # Starting value (normalized to 1)
        initial_value = 1.0
        
        # Generate random returns matrix
        # Shape: (num_days, num_simulations)
        random_returns = np.random.normal(
            loc=daily_mean,
            scale=daily_std,
            size=(num_days, num_simulations)
        )
        
        # Convert to price paths using cumulative product
        # Each path starts at initial_value and compounds forward
        price_paths = initial_value * np.exp(np.cumsum(random_returns, axis=0))
        
        # Add initial value as first row
        price_paths = np.vstack([np.ones(num_simulations) * initial_value, price_paths])
        
        return pd.DataFrame(price_paths)
    
    def calculate_efficient_frontier(
        self,
        num_portfolios: int = 5000
    ) -> Tuple[pd.DataFrame, Dict, Dict]:
        """
        Generate random portfolios to plot the Efficient Frontier.
        Also find the Maximum Sharpe Ratio (optimal) portfolio.
        
        Args:
            num_portfolios: Number of random portfolios to generate
            
        Returns:
            Tuple of:
                - DataFrame with portfolio returns, volatilities, Sharpe ratios
                - Dict with optimal portfolio weights and metrics
                - Dict with current portfolio metrics
                
        Financial Logic:
            Modern Portfolio Theory (Markowitz, 1952):
            - Investors want maximum return for given risk, or minimum risk for given return
            - The "Efficient Frontier" is the set of optimal portfolios
            - Portfolios below the frontier are suboptimal (can get more return for same risk)
            
            Maximum Sharpe Ratio portfolio:
            - The tangent point from risk-free rate to the frontier
            - Represents the best risk-adjusted portfolio
        """
        num_assets = len(self.tickers)
        
        # Storage for results
        results = {
            "returns": [],
            "volatility": [],
            "sharpe": [],
            "weights": []
        }
        
        # Annual covariance matrix (needed for portfolio variance calculation)
        # Cov matrix captures how assets move together
        cov_matrix = self.returns.cov() * self.TRADING_DAYS_PER_YEAR
        mean_returns = self.returns.mean() * self.TRADING_DAYS_PER_YEAR
        
        # Generate random portfolios
        for _ in range(num_portfolios):
            # Random weights that sum to 1 (no short selling)
            weights = np.random.random(num_assets)
            weights /= weights.sum()
            
            # Portfolio return = weighted average of asset returns
            port_return = np.dot(weights, mean_returns)
            
            # Portfolio variance = w' * Σ * w (quadratic form)
            # This is where diversification benefit comes from
            port_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
            port_volatility = np.sqrt(port_variance)
            
            # Sharpe Ratio
            sharpe = (port_return - self.risk_free_rate) / port_volatility
            
            results["returns"].append(port_return)
            results["volatility"].append(port_volatility)
            results["sharpe"].append(sharpe)
            results["weights"].append(weights)
        
        # Convert to DataFrame
        frontier_df = pd.DataFrame({
            "Return": results["returns"],
            "Volatility": results["volatility"],
            "Sharpe": results["sharpe"]
        })
        
        # Find optimal portfolio (max Sharpe)
        optimal_idx = frontier_df["Sharpe"].idxmax()
        optimal_weights = results["weights"][optimal_idx]
        optimal_portfolio = {
            "weights": dict(zip(self.tickers, optimal_weights)),
            "return": frontier_df.loc[optimal_idx, "Return"],
            "volatility": frontier_df.loc[optimal_idx, "Volatility"],
            "sharpe": frontier_df.loc[optimal_idx, "Sharpe"]
        }
        
        # Current portfolio metrics (equal weight)
        current_return = np.dot(self.weights, mean_returns)
        current_variance = np.dot(self.weights.T, np.dot(cov_matrix, self.weights))
        current_volatility = np.sqrt(current_variance)
        current_sharpe = (current_return - self.risk_free_rate) / current_volatility
        
        current_portfolio = {
            "weights": dict(zip(self.tickers, self.weights)),
            "return": current_return,
            "volatility": current_volatility,
            "sharpe": current_sharpe
        }
        
        return frontier_df, optimal_portfolio, current_portfolio
    
    def get_executive_summary(self) -> Dict:
        """
        Generate executive summary with all key metrics.
        
        Returns:
            Dictionary containing all portfolio and benchmark metrics
        """
        cumulative = self.calculate_cumulative_returns()
        port_vol, bench_vol = self.calculate_volatility(annualize=True)
        port_sharpe, bench_sharpe = self.calculate_sharpe_ratio()
        port_dd, bench_dd = self.calculate_max_drawdown()
        
        return {
            "portfolio": {
                "cumulative_return": cumulative["Portfolio"].iloc[-1],
                "volatility": port_vol,
                "sharpe_ratio": port_sharpe,
                "max_drawdown": port_dd
            },
            "benchmark": {
                "cumulative_return": cumulative["Benchmark"].iloc[-1],
                "volatility": bench_vol,
                "sharpe_ratio": bench_sharpe,
                "max_drawdown": bench_dd
            }
        }


class StockAnalyzer:
    """
    Individual stock analysis engine with technical indicators,
    fundamental data, and risk metrics.
    
    Provides deeper analysis for a single stock including:
    - Technical indicators (SMA, EMA, Bollinger Bands, RSI, MACD)
    - Beta calculation relative to benchmark
    - Rolling volatility and Sharpe ratio
    - Fundamental company data
    """
    
    TRADING_DAYS_PER_YEAR = 252
    
    def __init__(self, ticker: str, benchmark: str = "SPY", risk_free_rate: float = 0.05):
        """
        Initialize StockAnalyzer for a single stock.
        
        Args:
            ticker: Stock symbol to analyze
            benchmark: Market benchmark for beta calculation
            risk_free_rate: Annual risk-free rate
        """
        self.ticker = ticker.upper()
        self.benchmark = benchmark.upper()
        self.risk_free_rate = risk_free_rate
        
        self.stock_data: Optional[pd.DataFrame] = None
        self.benchmark_data: Optional[pd.DataFrame] = None
        self.info: Optional[Dict] = None
    
    def fetch_data(self, period: str = "2y") -> Tuple[bool, str]:
        """
        Fetch stock and benchmark data from Yahoo Finance.
        
        Args:
            period: Data period (e.g., "1y", "2y", "5y", "max")
            
        Returns:
            Tuple of (success, message)
        """
        try:
            # Fetch stock data with all OHLCV
            stock = yf.Ticker(self.ticker)
            self.stock_data = stock.history(period=period, auto_adjust=True)
            
            if self.stock_data.empty:
                return False, f"No data found for {self.ticker}"
            
            # Fetch company info
            try:
                self.info = stock.info
            except Exception:
                self.info = {}
            
            # Fetch benchmark
            benchmark_ticker = yf.Ticker(self.benchmark)
            self.benchmark_data = benchmark_ticker.history(period=period, auto_adjust=True)
            
            # Align dates
            common_dates = self.stock_data.index.intersection(self.benchmark_data.index)
            self.stock_data = self.stock_data.loc[common_dates]
            self.benchmark_data = self.benchmark_data.loc[common_dates]
            
            return True, f"Loaded {len(self.stock_data)} days of data for {self.ticker}"
            
        except Exception as e:
            return False, f"Error fetching data: {str(e)}"
    
    def get_fundamental_info(self) -> Dict:
        """
        Extract key fundamental data from stock info.
        
        Financial Logic:
            These metrics help assess company valuation and financial health:
            - P/E Ratio: Price relative to earnings (lower = potentially undervalued)
            - Market Cap: Company size
            - Beta: Sensitivity to market movements
            - Dividend Yield: Income return for investors
        """
        if not self.info:
            return {}
        
        return {
            "name": self.info.get("longName", self.ticker),
            "sector": self.info.get("sector", "N/A"),
            "industry": self.info.get("industry", "N/A"),
            "market_cap": self.info.get("marketCap", None),
            "pe_ratio": self.info.get("trailingPE", None),
            "forward_pe": self.info.get("forwardPE", None),
            "peg_ratio": self.info.get("pegRatio", None),
            "price_to_book": self.info.get("priceToBook", None),
            "dividend_yield": self.info.get("dividendYield", None),
            "beta": self.info.get("beta", None),
            "52_week_high": self.info.get("fiftyTwoWeekHigh", None),
            "52_week_low": self.info.get("fiftyTwoWeekLow", None),
            "avg_volume": self.info.get("averageVolume", None),
            "description": self.info.get("longBusinessSummary", ""),
        }
    
    def calculate_technical_indicators(self) -> pd.DataFrame:
        """
        Calculate common technical indicators.
        
        Technical Analysis Logic:
            - SMA (Simple Moving Average): Average price over N days, shows trend
            - EMA (Exponential Moving Average): Weighted average, more responsive
            - Bollinger Bands: Volatility bands around SMA (2 std devs)
            - RSI (Relative Strength Index): Momentum oscillator (0-100)
            - MACD: Trend-following momentum indicator
            
        Returns:
            DataFrame with price data and all technical indicators
        """
        df = self.stock_data.copy()
        close = df['Close']
        
        # Simple Moving Averages
        # SMA20: Short-term trend, SMA50: Medium-term, SMA200: Long-term
        df['SMA_20'] = close.rolling(window=20).mean()
        df['SMA_50'] = close.rolling(window=50).mean()
        df['SMA_200'] = close.rolling(window=200).mean()
        
        # Exponential Moving Averages (more weight on recent prices)
        df['EMA_12'] = close.ewm(span=12, adjust=False).mean()
        df['EMA_26'] = close.ewm(span=26, adjust=False).mean()
        
        # Bollinger Bands
        # Upper/Lower bands at 2 standard deviations from 20-day SMA
        # Price touching upper band = overbought, lower = oversold
        df['BB_Middle'] = df['SMA_20']
        rolling_std = close.rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (rolling_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (rolling_std * 2)
        
        # RSI (Relative Strength Index)
        # Measures speed and magnitude of price changes
        # RSI > 70 = overbought, RSI < 30 = oversold
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD (Moving Average Convergence Divergence)
        # MACD Line = 12-day EMA - 26-day EMA
        # Signal Line = 9-day EMA of MACD Line
        # Histogram = MACD - Signal (positive = bullish momentum)
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
        
        # Daily returns for other calculations
        df['Daily_Return'] = close.pct_change()
        
        return df
    
    def calculate_beta(self) -> float:
        """
        Calculate Beta relative to benchmark.
        
        Financial Logic (CAPM):
            Beta measures systematic risk - how much the stock moves relative to market.
            Beta = Covariance(stock, market) / Variance(market)
            
            - Beta = 1.0: Moves with market
            - Beta > 1.0: More volatile than market (higher risk/reward)
            - Beta < 1.0: Less volatile than market (defensive)
            - Beta < 0: Moves opposite to market (rare)
        """
        stock_returns = self.stock_data['Close'].pct_change().dropna()
        benchmark_returns = self.benchmark_data['Close'].pct_change().dropna()
        
        # Align the series
        aligned = pd.concat([stock_returns, benchmark_returns], axis=1).dropna()
        aligned.columns = ['stock', 'benchmark']
        
        # Beta = Cov(stock, market) / Var(market)
        covariance = aligned['stock'].cov(aligned['benchmark'])
        variance = aligned['benchmark'].var()
        
        beta = covariance / variance if variance != 0 else 1.0
        return beta
    
    def calculate_rolling_metrics(self, window: int = 30) -> pd.DataFrame:
        """
        Calculate rolling volatility, beta, and Sharpe ratio.
        
        Args:
            window: Rolling window in days (default 30)
            
        Financial Logic:
            Rolling metrics show how risk characteristics change over time.
            Useful for identifying regime changes and volatility clustering.
        """
        stock_returns = self.stock_data['Close'].pct_change()
        benchmark_returns = self.benchmark_data['Close'].pct_change()
        
        df = pd.DataFrame(index=self.stock_data.index)
        
        # Rolling volatility (annualized)
        df['Rolling_Volatility'] = stock_returns.rolling(window=window).std() * np.sqrt(252)
        
        # Rolling Sharpe Ratio
        rolling_mean = stock_returns.rolling(window=window).mean() * 252
        rolling_std = stock_returns.rolling(window=window).std() * np.sqrt(252)
        df['Rolling_Sharpe'] = (rolling_mean - self.risk_free_rate) / rolling_std
        
        # Rolling Beta
        def calc_rolling_beta(window_data):
            if len(window_data) < window:
                return np.nan
            stock_ret = stock_returns.loc[window_data.index]
            bench_ret = benchmark_returns.loc[window_data.index]
            cov = stock_ret.cov(bench_ret)
            var = bench_ret.var()
            return cov / var if var != 0 else np.nan
        
        df['Rolling_Beta'] = stock_returns.rolling(window=window).apply(
            lambda x: stock_returns.loc[x.index].cov(benchmark_returns.loc[x.index]) / 
                      benchmark_returns.loc[x.index].var() if benchmark_returns.loc[x.index].var() != 0 else np.nan,
            raw=False
        )
        
        return df
    
    def calculate_support_resistance(self, window: int = 20) -> Dict:
        """
        Calculate support and resistance levels using pivot points.
        
        Technical Logic:
            Support: Price level where buying pressure exceeds selling
            Resistance: Price level where selling pressure exceeds buying
            These are key levels for trading decisions.
        """
        high = self.stock_data['High'].tail(window)
        low = self.stock_data['Low'].tail(window)
        close = self.stock_data['Close'].iloc[-1]
        
        # Recent highs and lows
        resistance_1 = high.max()
        support_1 = low.min()
        
        # Pivot point (classic)
        pivot = (high.iloc[-1] + low.iloc[-1] + close) / 3
        
        return {
            "current_price": close,
            "support_1": support_1,
            "resistance_1": resistance_1,
            "pivot": pivot,
            "support_2": pivot - (resistance_1 - support_1),
            "resistance_2": pivot + (resistance_1 - support_1)
        }
    
    def get_summary_stats(self) -> Dict:
        """
        Calculate comprehensive summary statistics for the stock.
        
        Returns:
            Dictionary with all key metrics
        """
        returns = self.stock_data['Close'].pct_change().dropna()
        
        # Annualized metrics
        ann_return = returns.mean() * 252
        ann_volatility = returns.std() * np.sqrt(252)
        sharpe = (ann_return - self.risk_free_rate) / ann_volatility
        
        # Calculate max drawdown
        cum_returns = (1 + returns).cumprod()
        running_max = cum_returns.cummax()
        drawdown = (cum_returns - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Beta
        beta = self.calculate_beta()
        
        # CAPM Expected Return
        # E(R) = Rf + Beta * (Rm - Rf)
        # Assuming market risk premium of ~7%
        market_risk_premium = 0.07
        capm_expected_return = self.risk_free_rate + beta * market_risk_premium
        
        # Alpha (Jensen's Alpha)
        # Actual return - CAPM expected return
        alpha = ann_return - capm_expected_return
        
        return {
            "annualized_return": ann_return,
            "annualized_volatility": ann_volatility,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_drawdown,
            "beta": beta,
            "alpha": alpha,
            "capm_expected_return": capm_expected_return,
            "skewness": stats.skew(returns),
            "kurtosis": stats.kurtosis(returns),
            "current_price": self.stock_data['Close'].iloc[-1],
            "price_change_1d": returns.iloc[-1] if len(returns) > 0 else 0,
            "total_return": (self.stock_data['Close'].iloc[-1] / self.stock_data['Close'].iloc[0]) - 1
        }


class OptionsAnalyzer:
    """
    Options analytics engine with Greeks calculations using Black-Scholes model.
    
    Provides:
    - Options chain data from yfinance
    - Black-Scholes Greeks (Delta, Gamma, Theta, Vega, Rho)
    - Implied volatility analysis
    - Put/Call ratio and Open Interest analysis
    """
    
    TRADING_DAYS_PER_YEAR = 252
    
    def __init__(self, ticker: str, risk_free_rate: float = 0.05):
        """
        Initialize OptionsAnalyzer.
        
        Args:
            ticker: Stock symbol
            risk_free_rate: Annual risk-free rate for pricing
        """
        self.ticker = ticker.upper()
        self.risk_free_rate = risk_free_rate
        
        self.stock: Optional[yf.Ticker] = None
        self.current_price: float = 0.0
        self.expirations: List[str] = []
        self.options_chain: Optional[Dict] = None
    
    def fetch_data(self) -> Tuple[bool, str]:
        """
        Fetch options data from Yahoo Finance.
        
        Returns:
            Tuple of (success, message)
        """
        try:
            self.stock = yf.Ticker(self.ticker)
            
            # Get current price
            hist = self.stock.history(period="1d")
            if hist.empty:
                return False, f"Could not get current price for {self.ticker}"
            
            self.current_price = hist['Close'].iloc[-1]
            
            # Get available expiration dates
            try:
                self.expirations = list(self.stock.options)
            except Exception:
                self.expirations = []
            
            if not self.expirations:
                return False, f"No options data available for {self.ticker}"
            
            return True, f"Found {len(self.expirations)} expiration dates for {self.ticker}"
            
        except Exception as e:
            return False, f"Error fetching options data: {str(e)}"
    
    def get_option_chain(self, expiration: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """
        Get calls and puts for a specific expiration date.
        
        Args:
            expiration: Expiration date string (YYYY-MM-DD)
            
        Returns:
            Tuple of (calls_df, puts_df)
        """
        try:
            chain = self.stock.option_chain(expiration)
            calls = chain.calls.copy()
            puts = chain.puts.copy()
            
            # Add calculated fields
            calls['optionType'] = 'call'
            puts['optionType'] = 'put'
            
            # Calculate moneyness
            calls['moneyness'] = (calls['strike'] - self.current_price) / self.current_price * 100
            puts['moneyness'] = (puts['strike'] - self.current_price) / self.current_price * 100
            
            # In-the-money flag
            calls['ITM'] = calls['strike'] < self.current_price
            puts['ITM'] = puts['strike'] > self.current_price
            
            return calls, puts
            
        except Exception as e:
            print(f"Error getting option chain: {e}")
            return None, None
    
    @staticmethod
    def _norm_cdf(x: float) -> float:
        """Standard normal cumulative distribution function."""
        return stats.norm.cdf(x)
    
    @staticmethod
    def _norm_pdf(x: float) -> float:
        """Standard normal probability density function."""
        return stats.norm.pdf(x)
    
    def calculate_black_scholes(
        self,
        strike: float,
        time_to_expiry: float,
        volatility: float,
        option_type: str = 'call'
    ) -> Dict[str, float]:
        """
        Calculate Black-Scholes option price and Greeks.
        
        Args:
            strike: Option strike price
            time_to_expiry: Time to expiry in years
            volatility: Implied volatility (annualized)
            option_type: 'call' or 'put'
            
        Returns:
            Dictionary with price and all Greeks
            
        Financial Logic:
            Black-Scholes formula assumes:
            - Log-normal price distribution
            - No dividends
            - Constant volatility and rates
            - European-style options
            
            Greeks measure sensitivity:
            - Delta: Price sensitivity to underlying
            - Gamma: Delta sensitivity to underlying
            - Theta: Time decay per day
            - Vega: Sensitivity to volatility
            - Rho: Sensitivity to interest rates
        """
        S = self.current_price  # Spot price
        K = strike
        T = max(time_to_expiry, 0.0001)  # Avoid division by zero
        r = self.risk_free_rate
        sigma = volatility
        
        # d1 and d2 calculations
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        # Option price
        if option_type.lower() == 'call':
            price = S * self._norm_cdf(d1) - K * np.exp(-r * T) * self._norm_cdf(d2)
            delta = self._norm_cdf(d1)
        else:  # put
            price = K * np.exp(-r * T) * self._norm_cdf(-d2) - S * self._norm_cdf(-d1)
            delta = self._norm_cdf(d1) - 1
        
        # Greeks (same for calls and puts except delta and rho)
        gamma = self._norm_pdf(d1) / (S * sigma * np.sqrt(T))
        
        # Theta (per day, not per year)
        theta_annual = -(S * self._norm_pdf(d1) * sigma) / (2 * np.sqrt(T))
        if option_type.lower() == 'call':
            theta_annual -= r * K * np.exp(-r * T) * self._norm_cdf(d2)
        else:
            theta_annual += r * K * np.exp(-r * T) * self._norm_cdf(-d2)
        theta = theta_annual / 365  # Convert to daily
        
        # Vega (per 1% change in volatility)
        vega = S * self._norm_pdf(d1) * np.sqrt(T) / 100
        
        # Rho (per 1% change in rate)
        if option_type.lower() == 'call':
            rho = K * T * np.exp(-r * T) * self._norm_cdf(d2) / 100
        else:
            rho = -K * T * np.exp(-r * T) * self._norm_cdf(-d2) / 100
        
        return {
            'price': price,
            'delta': delta,
            'gamma': gamma,
            'theta': theta,
            'vega': vega,
            'rho': rho,
            'd1': d1,
            'd2': d2
        }
    
    def calculate_implied_volatility(
        self,
        market_price: float,
        strike: float,
        time_to_expiry: float,
        option_type: str = 'call'
    ) -> float:
        """
        Calculate implied volatility using Newton-Raphson method.
        
        Args:
            market_price: Observed market price of option
            strike: Strike price
            time_to_expiry: Time to expiry in years
            option_type: 'call' or 'put'
            
        Returns:
            Implied volatility (annualized)
        """
        # Initial guess
        sigma = 0.3
        tolerance = 0.0001
        max_iterations = 100
        
        for _ in range(max_iterations):
            bs = self.calculate_black_scholes(strike, time_to_expiry, sigma, option_type)
            price = bs['price']
            vega = bs['vega'] * 100  # Convert back from per-1% basis
            
            diff = market_price - price
            
            if abs(diff) < tolerance:
                break
            
            if vega < 0.0001:
                break
            
            sigma = sigma + diff / vega
            sigma = max(0.01, min(sigma, 5.0))  # Bounds
        
        return sigma
    
    def add_greeks_to_chain(self, df: pd.DataFrame, expiration: str) -> pd.DataFrame:
        """
        Add calculated Greeks to options chain DataFrame.
        
        Args:
            df: Options chain DataFrame (calls or puts)
            expiration: Expiration date string
            
        Returns:
            DataFrame with added Greeks columns
        """
        from datetime import datetime
        
        # Calculate time to expiry
        exp_date = datetime.strptime(expiration, "%Y-%m-%d")
        today = datetime.now()
        days_to_expiry = (exp_date - today).days
        time_to_expiry = max(days_to_expiry, 1) / 365
        
        # Get option type
        option_type = df['optionType'].iloc[0] if len(df) > 0 else 'call'
        
        greeks_data = []
        
        for _, row in df.iterrows():
            strike = row['strike']
            
            # Use implied volatility if available, otherwise estimate
            if 'impliedVolatility' in row and pd.notna(row['impliedVolatility']):
                iv = row['impliedVolatility']
            else:
                iv = 0.3  # Default
            
            greeks = self.calculate_black_scholes(
                strike=strike,
                time_to_expiry=time_to_expiry,
                volatility=iv,
                option_type=option_type
            )
            
            greeks_data.append(greeks)
        
        greeks_df = pd.DataFrame(greeks_data)
        
        # Add to original dataframe
        df = df.reset_index(drop=True)
        for col in ['delta', 'gamma', 'theta', 'vega', 'rho']:
            df[f'calc_{col}'] = greeks_df[col]
        
        df['bs_price'] = greeks_df['price']
        
        return df
    
    def get_put_call_ratio(self, expiration: str) -> Dict[str, float]:
        """
        Calculate Put/Call ratio for an expiration.
        
        Financial Logic:
            Put/Call ratio indicates market sentiment:
            - Ratio > 1: More puts than calls (bearish sentiment)
            - Ratio < 1: More calls than puts (bullish sentiment)
            - Extreme values can indicate contrarian signals
        """
        calls, puts = self.get_option_chain(expiration)
        
        if calls is None or puts is None:
            return {}
        
        # Volume-based ratio
        call_volume = calls['volume'].sum() if 'volume' in calls.columns else 0
        put_volume = puts['volume'].sum() if 'volume' in puts.columns else 0
        volume_ratio = put_volume / call_volume if call_volume > 0 else 0
        
        # Open Interest-based ratio
        call_oi = calls['openInterest'].sum() if 'openInterest' in calls.columns else 0
        put_oi = puts['openInterest'].sum() if 'openInterest' in puts.columns else 0
        oi_ratio = put_oi / call_oi if call_oi > 0 else 0
        
        return {
            'volume_ratio': volume_ratio,
            'oi_ratio': oi_ratio,
            'call_volume': call_volume,
            'put_volume': put_volume,
            'call_oi': call_oi,
            'put_oi': put_oi,
            'total_volume': call_volume + put_volume,
            'total_oi': call_oi + put_oi
        }
    
    def get_max_pain(self, expiration: str) -> Dict[str, float]:
        """
        Calculate Max Pain strike price.
        
        Financial Logic:
            Max Pain theory suggests options expire at the strike
            where option holders lose the most money.
            Calculated as the strike where total intrinsic value
            of all options is minimized.
        """
        calls, puts = self.get_option_chain(expiration)
        
        if calls is None or puts is None:
            return {}
        
        # Get all unique strikes
        all_strikes = sorted(set(calls['strike'].tolist() + puts['strike'].tolist()))
        
        min_pain = float('inf')
        max_pain_strike = self.current_price
        
        for strike in all_strikes:
            pain = 0
            
            # Calculate call pain (calls ITM below strike lose value)
            for _, row in calls.iterrows():
                if row['strike'] < strike:
                    intrinsic = (strike - row['strike']) * row.get('openInterest', 0)
                    pain += intrinsic
            
            # Calculate put pain (puts ITM above strike lose value)
            for _, row in puts.iterrows():
                if row['strike'] > strike:
                    intrinsic = (row['strike'] - strike) * row.get('openInterest', 0)
                    pain += intrinsic
            
            if pain < min_pain:
                min_pain = pain
                max_pain_strike = strike
        
        return {
            'max_pain_strike': max_pain_strike,
            'total_pain_at_strike': min_pain,
            'current_price': self.current_price,
            'distance_pct': (max_pain_strike - self.current_price) / self.current_price * 100
        }
    
    def get_iv_surface_data(self, expirations: List[str] = None) -> pd.DataFrame:
        """
        Get implied volatility surface data across strikes and expirations.
        
        Returns:
            DataFrame with strike, expiration, IV, and other data
        """
        if expirations is None:
            expirations = self.expirations[:5]  # First 5 expirations
        
        from datetime import datetime
        
        all_data = []
        
        for exp in expirations:
            calls, puts = self.get_option_chain(exp)
            
            if calls is None:
                continue
            
            exp_date = datetime.strptime(exp, "%Y-%m-%d")
            days_to_exp = (exp_date - datetime.now()).days
            
            for _, row in calls.iterrows():
                if 'impliedVolatility' in row and pd.notna(row['impliedVolatility']):
                    all_data.append({
                        'expiration': exp,
                        'days_to_expiry': days_to_exp,
                        'strike': row['strike'],
                        'moneyness': row.get('moneyness', 0),
                        'iv': row['impliedVolatility'],
                        'type': 'call',
                        'volume': row.get('volume', 0),
                        'oi': row.get('openInterest', 0)
                    })
            
            for _, row in puts.iterrows():
                if 'impliedVolatility' in row and pd.notna(row['impliedVolatility']):
                    all_data.append({
                        'expiration': exp,
                        'days_to_expiry': days_to_exp,
                        'strike': row['strike'],
                        'moneyness': row.get('moneyness', 0),
                        'iv': row['impliedVolatility'],
                        'type': 'put',
                        'volume': row.get('volume', 0),
                        'oi': row.get('openInterest', 0)
                    })
        
        return pd.DataFrame(all_data) if all_data else pd.DataFrame()
    
    def get_unusual_activity(self, expiration: str, volume_threshold: float = 2.0) -> pd.DataFrame:
        """
        Identify options with unusual volume activity.
        
        Args:
            expiration: Expiration date
            volume_threshold: Ratio of volume to open interest for unusual activity
            
        Returns:
            DataFrame of options with unusual activity
        """
        calls, puts = self.get_option_chain(expiration)
        
        if calls is None or puts is None:
            return pd.DataFrame()
        
        all_options = pd.concat([calls, puts], ignore_index=True)
        
        # Calculate volume to OI ratio
        all_options['vol_oi_ratio'] = np.where(
            all_options['openInterest'] > 0,
            all_options['volume'] / all_options['openInterest'],
            0
        )
        
        # Filter unusual activity
        unusual = all_options[
            (all_options['vol_oi_ratio'] >= volume_threshold) &
            (all_options['volume'] > 100)  # Minimum volume threshold
        ].copy()
        
        unusual = unusual.sort_values('volume', ascending=False)
        
        return unusual