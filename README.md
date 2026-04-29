# Nifty Top 5 Stock Portfolio Optimizer

## Overview
This project applies Markowitz Modern Portfolio Theory (MPT) to systematically optimize a ₹5,00,000 investment portfolio across five major Nifty 50 companies. Instead of relying on intuition, this Python-based tool downloads historical market data, calculates expected returns and variances, and uses convex optimization to find the exact fractional allocation that maximizes the portfolio's Sharpe Ratio (expected return per unit of risk).

This project was developed as part of an Optimization and Numerical Methods coursework evaluation.

## Prerequisites
To run this code locally, you need Python installed along with the following libraries. You can install them via terminal:

`pip install yfinance pandas numpy scipy matplotlib seaborn`

## How to Run the Tool
1. Clone this repository to your local machine.
2. Run the main script (e.g., `python portfolio_optimization.py`).
3. When prompted in the terminal, enter:
   - The number of companies (5)
   - The names and Yahoo Finance tickers for each company (e.g., `RELIANCE.NS`)
   - Your total investment amount (`500000`)
   - The start and end dates for the historical data timeframe

## Sample Execution Data
The CSV files and charts currently uploaded in this repository represent a sample run of the optimization algorithm using the following user inputs:
* **Selected Assets:** Reliance (RELIANCE.NS), HDFC Bank (HDFCBANK.NS), TCS (TCS.NS), Hindustan Unilever (HINDUNILVR.NS), Infosys (INFY.NS)
* **Investment Amount:** ₹5,00,000
* **Timeframe:** 2019-01-01 to 2024-01-01

You can reproduce these exact files by running the script and entering these parameters when prompted.

## Outputs generated
Once the script finishes executing, it will automatically generate and save the following files to your directory:

**Data Tables (CSV):**
* `close_prices.csv`: The raw historical daily closing prices.
* `daily_returns.csv`: The percentage change in daily prices.
* `individual_company_return_risk.csv`: The annualized expected return, risk, and statistical shrink factors for each stock.
* `yearly_covariance_matrix.csv`: A matrix showing how the risks of the selected assets correlate.
* `optimal_investment_allocation.csv`: The exact mathematical weight and monetary allocation for each company based on the ₹5,00,000 budget.
* `portfolio_summary.csv`: The final optimized portfolio's expected return and total risk.

**Visualizations (PNG):**
* `Risk_Return_Chart.png`: A bar chart comparing the standalone expected return vs. risk for the chosen companies.
* `Covariance_Heatmap.png`: A visual heatmap of the covariance matrix.

## Disclaimer
This project is strictly for educational and academic purposes. The optimization relies entirely on historical data, which does not guarantee future performance. This is not financial advice.
