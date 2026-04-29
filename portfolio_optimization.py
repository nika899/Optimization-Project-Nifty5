import yfinance as yf
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1. User input
# -----------------------------
num_companies = int(input("Enter number of companies: "))

tickers = {}

for i in range(num_companies):
    company_name = input(f"Enter company {i+1} name: ")
    ticker = input(
        f"Enter Yahoo Finance ticker for {company_name} "
        "(example RELIANCE.NS or RELIANCE.BO): "
    )
    tickers[company_name] = ticker.upper().strip()

investment_amount = float(input("Enter total investment amount: "))

# NEW: date input
start_date = input("Enter start date (YYYY-MM-DD): ")
end_date = input("Enter end date (YYYY-MM-DD, exclusive): ")

print("\nDownloading data...")

# -----------------------------
# 2. Download data
# -----------------------------
data = yf.download(
    list(tickers.values()),
    start=start_date,
    end=end_date,
    auto_adjust=False
)

# NEW: error handling
if data.empty:
    print("❌ No data found. Check ticker names or date range.")
    exit()

# -----------------------------
# 3. Closing prices
# -----------------------------
close_prices = data["Close"]

reverse_names = {v: k for k, v in tickers.items()}
close_prices = close_prices.rename(columns=reverse_names)

close_prices = close_prices.dropna()
close_prices.to_csv("close_prices.csv")

# -----------------------------
# 4. Daily returns
# -----------------------------
daily_returns = close_prices.pct_change().dropna()
daily_returns.to_csv("daily_returns.csv")

# -----------------------------
# 5. Statistics
# -----------------------------
mean_daily_return = daily_returns.mean()
sigma_daily = daily_returns.std()
n = daily_returns.count()

standard_error = sigma_daily / np.sqrt(n)
t_value = mean_daily_return / standard_error

def shrink_factor(t):
    t_abs = abs(t)

    if t_abs < 1:
        return 0.2
    elif t_abs < 2:
        return 0.5
    elif t_abs < 3:
        return 0.8
    else:
        return 1.0

shrink_factors = t_value.apply(shrink_factor)
shrunk_mean_daily_return = mean_daily_return * shrink_factors

# -----------------------------
# 6. Yearly return & risk
# -----------------------------
expected_yearly_return = (1 + shrunk_mean_daily_return) ** 252 - 1
yearly_risk = sigma_daily * np.sqrt(252)

# -----------------------------
# 7. Individual table
# -----------------------------
individual_table = pd.DataFrame({
    "Company": expected_yearly_return.index,
    "Yearly Expected Return (%)": expected_yearly_return.values * 100,
    "Yearly Risk (%)": yearly_risk.values * 100,
    "T Value": t_value.values,
    "Shrink Factor": shrink_factors.values
})

individual_table.to_csv("individual_company_return_risk.csv", index=False)

# -----------------------------
# 8. Covariance matrix
# -----------------------------
yearly_covariance_matrix = daily_returns.cov() * 252
yearly_covariance_matrix.to_csv("yearly_covariance_matrix.csv")

# -----------------------------
# 9. Portfolio optimization
# -----------------------------
mu = expected_yearly_return.values
cov_matrix = yearly_covariance_matrix.values
company_names = expected_yearly_return.index.tolist()
num_assets = len(company_names)

def portfolio_return(weights):
    return np.dot(weights, mu)

def portfolio_risk(weights):
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

def negative_sharpe_ratio(weights):
    risk = portfolio_risk(weights)
    if risk == 0:
        return 999999
    return -portfolio_return(weights) / risk

initial_weights = np.array([1 / num_assets] * num_assets)

constraints = {
    "type": "eq",
    "fun": lambda weights: np.sum(weights) - 1
}

bounds = tuple((0, 1) for _ in range(num_assets))

result = minimize(
    negative_sharpe_ratio,
    initial_weights,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)

optimal_weights = result.x

optimal_portfolio_return = portfolio_return(optimal_weights)
optimal_portfolio_risk = portfolio_risk(optimal_weights)

investment_allocation = optimal_weights * investment_amount

# -----------------------------
# 10. Final allocation
# -----------------------------
allocation_table = pd.DataFrame({
    "Company": company_names,
    "Weight (%)": optimal_weights * 100,
    "Investment Amount": investment_allocation
})

allocation_table.to_csv("optimal_investment_allocation.csv", index=False)

# -----------------------------
# 11. Portfolio summary
# -----------------------------
portfolio_summary = pd.DataFrame({
    "Portfolio Expected Return (%)": [optimal_portfolio_return * 100],
    "Portfolio Risk (%)": [optimal_portfolio_risk * 100],
    "Total Investment": [investment_amount]
})

portfolio_summary.to_csv("portfolio_summary.csv", index=False)

print("--- DEBUG DATA ---")
print("Expected Returns:\n", expected_yearly_return)
print("Risks:\n", yearly_risk)
print("------------------")

# --- CHART 1: Bar Chart of Risk vs. Return ---
plt.figure(figsize=(10, 6))
width = 0.35
x = np.arange(len(company_names))

plt.bar(x - width/2, expected_yearly_return.values * 100, width, label='Expected Return (%)', color='skyblue')
plt.bar(x + width/2, yearly_risk.values * 100, width, label='Yearly Risk (%)', color='salmon')

plt.xlabel('Companies')
plt.ylabel('Percentage (%)')
plt.title('Expected Yearly Return vs. Yearly Risk')
plt.xticks(x, company_names)
plt.legend()
plt.tight_layout()
plt.savefig('Risk_Return_Chart.png') # Saves the chart as an image
plt.show()

# --- CHART 2: Heatmap of the Covariance Matrix ---
plt.figure(figsize=(8, 6))
sns.heatmap(yearly_covariance_matrix, annot=True, cmap='coolwarm', fmt=".4f", 
            xticklabels=company_names, yticklabels=company_names)
plt.title('Yearly Covariance Matrix')
plt.tight_layout()
plt.savefig('Covariance_Heatmap.png') # Saves the chart as an image
plt.show()


# -----------------------------
# 12. Output
# -----------------------------
print("\n====================================")
print("INDIVIDUAL COMPANY DATA")
print("====================================")
print(individual_table)

print("\n====================================")
print("OPTIMAL INVESTMENT ALLOCATION")
print("====================================")
print(allocation_table)

print("\n====================================")
print("PORTFOLIO SUMMARY")
print("====================================")
print(portfolio_summary)

print("\nFiles saved successfully ✅")
