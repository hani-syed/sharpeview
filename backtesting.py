"""
Backtesting Engine Module
=========================
A comprehensive backtesting engine for testing trading strategies
on historical data.

Supports:
- Multiple strategy types (SMA Crossover, RSI, MACD, Bollinger Bands)
- Transaction costs and slippage
- Position sizing
- Detailed performance metrics
- Trade logging
"""

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Tuple, Dict, List, Optional, Callable
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum


class StrategyType(Enum):
    """Available trading strategies."""
    SMA_CROSSOVER = "SMA Crossover"
    RSI = "RSI"
    MACD = "MACD"
    BOLLINGER_BANDS = "Bollinger Bands"
    BUY_AND_HOLD = "Buy & Hold"


@dataclass
class Trade:
    """Represents a single trade."""
    entry_date: datetime
    entry_price: float
    position_size: float
    direction: str  # "LONG" or "SHORT"
    exit_date: Optional[datetime] = None
    exit_price: Optional[float] = None
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    
    def close(self, exit_date: datetime, exit_price: float):
        """Close the trade and calculate P&L."""
        self.exit_date = exit_date
        self.exit_price = exit_price
        
        if self.direction == "LONG":
            self.pnl = (exit_price - self.entry_price) * self.position_size
            self.pnl_pct = (exit_price - self.entry_price) / self.entry_price
        else:
            self.pnl = (self.entry_price - exit_price) * self.position_size
            self.pnl_pct = (self.entry_price - exit_price) / self.entry_price


@dataclass
class BacktestResult:
    """Contains all backtest results and metrics."""
    # Equity curve
    equity_curve: pd.Series
    benchmark_curve: pd.Series
    
    # Trade data
    trades: List[Trade]
    signals: pd.DataFrame
    
    # Performance metrics
    total_return: float
    annualized_return: float
    benchmark_return: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration: int
    volatility: float
    
    # Trade statistics
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    avg_trade_duration: float
    
    # Risk metrics
    calmar_ratio: float
    var_95: float
    
    # Comparison
    alpha: float
    beta: float


class BacktestEngine:
    """
    Event-driven backtesting engine for trading strategies.
    
    Features:
    - Vectorized signal generation for speed
    - Realistic execution with transaction costs
    - Comprehensive performance analytics
    - Multiple built-in strategies
    """
    
    TRADING_DAYS_PER_YEAR = 252
    
    def __init__(
        self,
        ticker: str,
        start_date: datetime,
        end_date: datetime,
        initial_capital: float = 10000,
        transaction_cost: float = 0.001,  # 0.1% per trade
        benchmark: str = "SPY"
    ):
        """
        Initialize the backtesting engine.
        
        Args:
            ticker: Stock symbol to backtest
            start_date: Backtest start date
            end_date: Backtest end date
            initial_capital: Starting capital
            transaction_cost: Transaction cost as decimal (0.001 = 0.1%)
            benchmark: Benchmark for comparison
        """
        self.ticker = ticker.upper()
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.benchmark = benchmark.upper()
        
        self.data: Optional[pd.DataFrame] = None
        self.benchmark_data: Optional[pd.DataFrame] = None
    
    def fetch_data(self) -> Tuple[bool, str]:
        """Fetch historical data for backtesting."""
        try:
            # Fetch stock data
            stock = yf.Ticker(self.ticker)
            self.data = stock.history(
                start=self.start_date,
                end=self.end_date,
                auto_adjust=True
            )
            
            if self.data.empty:
                return False, f"No data found for {self.ticker}"
            
            # Fetch benchmark
            bench = yf.Ticker(self.benchmark)
            self.benchmark_data = bench.history(
                start=self.start_date,
                end=self.end_date,
                auto_adjust=True
            )
            
            # Align dates
            common = self.data.index.intersection(self.benchmark_data.index)
            self.data = self.data.loc[common]
            self.benchmark_data = self.benchmark_data.loc[common]
            
            return True, f"Loaded {len(self.data)} days of data"
            
        except Exception as e:
            return False, f"Error fetching data: {str(e)}"
    
    def _add_technical_indicators(self, params: Dict) -> pd.DataFrame:
        """Add technical indicators needed for strategies."""
        df = self.data.copy()
        close = df['Close']
        
        # SMA
        df['SMA_Fast'] = close.rolling(window=params.get('sma_fast', 20)).mean()
        df['SMA_Slow'] = close.rolling(window=params.get('sma_slow', 50)).mean()
        
        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(window=params.get('rsi_period', 14)).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=params.get('rsi_period', 14)).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        ema_fast = close.ewm(span=params.get('macd_fast', 12), adjust=False).mean()
        ema_slow = close.ewm(span=params.get('macd_slow', 26), adjust=False).mean()
        df['MACD'] = ema_fast - ema_slow
        df['MACD_Signal'] = df['MACD'].ewm(span=params.get('macd_signal', 9), adjust=False).mean()
        
        # Bollinger Bands
        bb_period = params.get('bb_period', 20)
        bb_std = params.get('bb_std', 2)
        df['BB_Middle'] = close.rolling(window=bb_period).mean()
        rolling_std = close.rolling(window=bb_period).std()
        df['BB_Upper'] = df['BB_Middle'] + (rolling_std * bb_std)
        df['BB_Lower'] = df['BB_Middle'] - (rolling_std * bb_std)
        
        return df
    
    def _generate_signals(
        self,
        strategy: StrategyType,
        df: pd.DataFrame,
        params: Dict
    ) -> pd.Series:
        """
        Generate trading signals based on strategy.
        
        Returns:
            Series with values: 1 (buy), -1 (sell), 0 (hold)
        """
        signals = pd.Series(0, index=df.index)
        
        if strategy == StrategyType.BUY_AND_HOLD:
            # Buy on first day, hold forever
            signals.iloc[0] = 1
            
        elif strategy == StrategyType.SMA_CROSSOVER:
            # Buy when fast SMA crosses above slow SMA
            # Sell when fast SMA crosses below slow SMA
            sma_fast = df['SMA_Fast']
            sma_slow = df['SMA_Slow']
            
            # Crossover detection
            signals[sma_fast > sma_slow] = 1
            signals[sma_fast < sma_slow] = -1
            
            # Only keep crossover points (signal changes)
            signals = signals.diff().fillna(0)
            signals[signals > 0] = 1
            signals[signals < 0] = -1
            
        elif strategy == StrategyType.RSI:
            # Buy when RSI crosses above oversold
            # Sell when RSI crosses below overbought
            rsi = df['RSI']
            oversold = params.get('rsi_oversold', 30)
            overbought = params.get('rsi_overbought', 70)
            
            # Detect crossovers
            prev_rsi = rsi.shift(1)
            signals[(prev_rsi <= oversold) & (rsi > oversold)] = 1
            signals[(prev_rsi >= overbought) & (rsi < overbought)] = -1
            
        elif strategy == StrategyType.MACD:
            # Buy when MACD crosses above signal line
            # Sell when MACD crosses below signal line
            macd = df['MACD']
            signal = df['MACD_Signal']
            
            prev_macd = macd.shift(1)
            prev_signal = signal.shift(1)
            
            signals[(prev_macd <= prev_signal) & (macd > signal)] = 1
            signals[(prev_macd >= prev_signal) & (macd < signal)] = -1
            
        elif strategy == StrategyType.BOLLINGER_BANDS:
            # Buy when price touches lower band
            # Sell when price touches upper band
            close = df['Close']
            prev_close = close.shift(1)
            
            signals[(prev_close >= df['BB_Lower'].shift(1)) & (close < df['BB_Lower'])] = 1
            signals[(prev_close <= df['BB_Upper'].shift(1)) & (close > df['BB_Upper'])] = -1
        
        return signals
    
    def run_backtest(
        self,
        strategy: StrategyType,
        params: Optional[Dict] = None
    ) -> BacktestResult:
        """
        Execute backtest for a given strategy.
        
        Args:
            strategy: Strategy type to test
            params: Strategy parameters (uses defaults if None)
            
        Returns:
            BacktestResult with all metrics and data
        """
        if self.data is None:
            raise ValueError("No data loaded. Call fetch_data() first.")
        
        params = params or {}
        
        # Add technical indicators
        df = self._add_technical_indicators(params)
        
        # Generate signals
        signals = self._generate_signals(strategy, df, params)
        
        # Initialize tracking variables
        capital = self.initial_capital
        position = 0  # Number of shares held
        trades: List[Trade] = []
        current_trade: Optional[Trade] = None
        
        equity_curve = []
        dates = []
        
        # Simulate trading
        for i, (date, row) in enumerate(df.iterrows()):
            price = row['Close']
            signal = signals.iloc[i]
            
            # Execute trades
            if signal == 1 and position == 0:  # Buy signal, no position
                # Calculate position size (full investment minus costs)
                cost = capital * self.transaction_cost
                shares = (capital - cost) / price
                position = shares
                capital = 0
                
                current_trade = Trade(
                    entry_date=date,
                    entry_price=price,
                    position_size=shares,
                    direction="LONG"
                )
                
            elif signal == -1 and position > 0:  # Sell signal, has position
                # Sell all shares
                proceeds = position * price
                cost = proceeds * self.transaction_cost
                capital = proceeds - cost
                
                if current_trade:
                    current_trade.close(date, price)
                    trades.append(current_trade)
                    current_trade = None
                
                position = 0
            
            # Calculate equity
            equity = capital + (position * price)
            equity_curve.append(equity)
            dates.append(date)
        
        # Close any open position at the end
        if position > 0 and current_trade:
            final_price = df['Close'].iloc[-1]
            proceeds = position * final_price
            cost = proceeds * self.transaction_cost
            capital = proceeds - cost
            current_trade.close(df.index[-1], final_price)
            trades.append(current_trade)
            equity_curve[-1] = capital
        
        # Create equity series
        equity_series = pd.Series(equity_curve, index=dates)
        
        # Calculate benchmark equity curve
        # For Buy & Hold strategy, benchmark should be the same stock (not SPY)
        # This ensures fair comparison: Buy & Hold strategy vs Buy & Hold benchmark
        if strategy == StrategyType.BUY_AND_HOLD:
            # Use the same stock data for benchmark, aligned with equity dates
            bench_prices = self.data['Close'].loc[dates]
            
            # Match the exact Buy & Hold calculation:
            # 1. Buy on first day: shares = (capital - cost) / price
            #    where cost = capital * transaction_cost
            #    So: shares = capital * (1 - transaction_cost) / entry_price
            # 2. Hold: equity = shares * current_price
            # 3. Sell at end: final_value = shares * exit_price * (1 - transaction_cost)
            
            entry_price = bench_prices.iloc[0]
            shares = (self.initial_capital * (1 - self.transaction_cost)) / entry_price
            
            # Calculate equity curve: shares * price at each point
            benchmark_curve = shares * bench_prices
            
            # Apply exit transaction cost only at the final value
            # (during holding period, equity = shares * price, no cost)
            benchmark_curve.iloc[-1] = benchmark_curve.iloc[-1] * (1 - self.transaction_cost)
        else:
            # For other strategies, use the specified benchmark (e.g., SPY)
            # Align benchmark with equity dates
            bench_prices = self.benchmark_data['Close'].loc[dates]
            bench_returns = bench_prices.pct_change().fillna(0)
            benchmark_curve = self.initial_capital * (1 + bench_returns).cumprod()
        
        # Calculate performance metrics
        result = self._calculate_metrics(
            equity_series,
            benchmark_curve,
            trades,
            signals,
            df
        )
        
        return result
    
    def _calculate_metrics(
        self,
        equity: pd.Series,
        benchmark: pd.Series,
        trades: List[Trade],
        signals: pd.Series,
        df: pd.DataFrame
    ) -> BacktestResult:
        """Calculate all performance metrics."""
        
        # Returns
        returns = equity.pct_change().dropna()
        bench_returns = benchmark.pct_change().dropna()
        
        total_return = (equity.iloc[-1] / equity.iloc[0]) - 1
        benchmark_return = (benchmark.iloc[-1] / benchmark.iloc[0]) - 1
        
        # Annualized return
        days = len(equity)
        annualized_return = (1 + total_return) ** (252 / days) - 1
        
        # Volatility
        volatility = returns.std() * np.sqrt(252)
        
        # Sharpe Ratio (assuming 5% risk-free rate)
        risk_free = 0.05
        excess_returns = returns - (risk_free / 252)
        sharpe = (excess_returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0
        
        # Sortino Ratio (downside deviation)
        downside_returns = returns[returns < 0]
        downside_std = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 1
        sortino = (annualized_return - risk_free) / downside_std if downside_std > 0 else 0
        
        # Max Drawdown
        cummax = equity.cummax()
        drawdown = (equity - cummax) / cummax
        max_drawdown = drawdown.min()
        
        # Max Drawdown Duration
        in_drawdown = drawdown < 0
        drawdown_groups = (~in_drawdown).cumsum()
        dd_durations = in_drawdown.groupby(drawdown_groups).sum()
        max_dd_duration = int(dd_durations.max()) if len(dd_durations) > 0 else 0
        
        # Trade statistics
        closed_trades = [t for t in trades if t.exit_date is not None]
        total_trades = len(closed_trades)
        
        if total_trades > 0:
            winning_trades = len([t for t in closed_trades if t.pnl > 0])
            losing_trades = len([t for t in closed_trades if t.pnl <= 0])
            win_rate = winning_trades / total_trades
            
            wins = [t.pnl for t in closed_trades if t.pnl > 0]
            losses = [abs(t.pnl) for t in closed_trades if t.pnl <= 0]
            
            avg_win = np.mean(wins) if wins else 0
            avg_loss = np.mean(losses) if losses else 0
            
            total_wins = sum(wins)
            total_losses = sum(losses)
            profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
            
            # Average trade duration
            durations = [(t.exit_date - t.entry_date).days for t in closed_trades]
            avg_trade_duration = np.mean(durations) if durations else 0
        else:
            winning_trades = 0
            losing_trades = 0
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0
            avg_trade_duration = 0
        
        # Calmar Ratio
        calmar = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # VaR 95%
        var_95 = np.percentile(returns, 5)
        
        # Beta and Alpha
        if len(returns) > 10 and len(bench_returns) > 10:
            aligned = pd.concat([returns, bench_returns], axis=1).dropna()
            if len(aligned) > 0:
                aligned.columns = ['strategy', 'benchmark']
                cov = aligned['strategy'].cov(aligned['benchmark'])
                var = aligned['benchmark'].var()
                beta = cov / var if var > 0 else 1
                
                # Jensen's Alpha
                bench_ann_return = (1 + benchmark_return) ** (252 / days) - 1
                alpha = annualized_return - (risk_free + beta * (bench_ann_return - risk_free))
            else:
                beta = 1
                alpha = 0
        else:
            beta = 1
            alpha = 0
        
        # Build signals dataframe for visualization
        signals_df = df[['Close', 'SMA_Fast', 'SMA_Slow', 'RSI', 'MACD', 'MACD_Signal']].copy()
        signals_df['Signal'] = signals
        
        return BacktestResult(
            equity_curve=equity,
            benchmark_curve=benchmark,
            trades=trades,
            signals=signals_df,
            total_return=total_return,
            annualized_return=annualized_return,
            benchmark_return=benchmark_return,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_drawdown,
            max_drawdown_duration=max_dd_duration,
            volatility=volatility,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            avg_trade_duration=avg_trade_duration,
            calmar_ratio=calmar,
            var_95=var_95,
            alpha=alpha,
            beta=beta
        )
    
    def get_available_strategies(self) -> List[str]:
        """Return list of available strategy names."""
        return [s.value for s in StrategyType]
