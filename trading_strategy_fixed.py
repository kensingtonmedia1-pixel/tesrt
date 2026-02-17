import numpy as np
import pandas as pd

def simulate_spy_data(days=60, initial_price=400, mu=0.1, sigma=0.2):
    """
    Simulates SPY price data using Geometric Brownian Motion.
    """
    dt = 1/252  # Daily time step (assuming 252 trading days)
    prices = [initial_price]
    
    np.random.seed(1)  # For reproducibility
    
    for _ in range(days - 1):
        # GBM formula: P_t = P_{t-1} * exp((mu - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z_t)
        # where Z_t is a standard normal random variable
        drift = (mu - 0.5 * sigma**2) * dt
        shock = sigma * np.sqrt(dt) * np.random.normal()
        price = prices[-1] * np.exp(drift + shock)
        prices.append(price)
        
    dates = pd.date_range(start='2023-01-01', periods=days, freq='B') # Business days
    df = pd.DataFrame({'Date': dates, 'Price': prices})
    return df

def calculate_moving_averages(df):
    """
    Calculates 7-day and 30-day Moving Averages.
    """
    df['MA7'] = df['Price'].rolling(window=7).mean()
    df['MA30'] = df['Price'].rolling(window=30).mean()
    return df

def run_strategy(df, initial_cash=10000):
    """
    Implements the Golden Cross trading algorithm.
    """
    cash = initial_cash
    holdings = 0
    portfolio_values = []
    actions = []
    
    for i in range(len(df)):
        price = df.loc[i, 'Price']
        ma7 = df.loc[i, 'MA7']
        ma30 = df.loc[i, 'MA30']
        date = df.loc[i, 'Date']
        
        action = "Hold"
        
        # Can only trade if we have valid MAs and can look at previous day
        # Both MAs are valid from index 29 onwards (30-day MA needs 30 days)
        if not np.isnan(ma7) and not np.isnan(ma30) and i > 0:
            prev_ma7 = df.loc[i-1, 'MA7']
            prev_ma30 = df.loc[i-1, 'MA30']
            
            # Check for Golden Cross (Buy Signal)
            # Short MA crosses ABOVE Long MA (strict inequality)
            if prev_ma7 < prev_ma30 and ma7 > ma30:
                if cash > 0:
                    shares_to_buy = cash / price
                    holdings = shares_to_buy
                    cash = 0
                    action = "Buy"
            
            # Check for Death Cross (Sell Signal)
            # Short MA crosses BELOW Long MA (strict inequality)
            elif prev_ma7 > prev_ma30 and ma7 < ma30:
                if holdings > 0:
                    cash = holdings * price
                    holdings = 0
                    action = "Sell"
        
        portfolio_value = cash + (holdings * price)
        portfolio_values.append(portfolio_value)
        actions.append(action)
        
        print(f"Date: {date.date()} | Price: {price:.2f} | MA7: {ma7:.2f} | MA30: {ma30:.2f} | Action: {action} | Portfolio Value: {portfolio_value:.2f}")

    df['Action'] = actions
    df['Portfolio Value'] = portfolio_values
    return df

def main():
    print("Simulating SPY Data...")
    df = simulate_spy_data(days=60)
    
    print("Calculating Moving Averages...")
    df = calculate_moving_averages(df)
    
    print("\n--- Daily Ledger ---")
    final_df = run_strategy(df)
    
    initial_value = 10000
    final_value = final_df.iloc[-1]['Portfolio Value']
    return_pct = ((final_value - initial_value) / initial_value) * 100
    
    print("\n--- Final Performance ---")
    print(f"Initial Portfolio Value: ${initial_value:.2f}")
    print(f"Final Portfolio Value:   ${final_value:.2f}")
    print(f"Total Return:            {return_pct:.2f}%")

if __name__ == "__main__":
    main()