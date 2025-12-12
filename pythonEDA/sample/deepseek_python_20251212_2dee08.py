# =========================
# 1. IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)

# =========================
# 2. LOAD AND PREVIEW DATA
# =========================
# Load the data
df = pd.read_csv('SuperMarket Analysis.csv')

# Display basic information
print("="*60)
print("📊 DATASET OVERVIEW")
print("="*60)
print(f"📈 Total Records: {df.shape[0]:,}")
print(f"📋 Total Columns: {df.shape[1]}")
print("\n📄 Column Names:")
print(df.columns.tolist())
print("\n🔍 First 5 rows:")
print(df.head())
print("\n📝 Data Types:")
print(df.dtypes)
print("\n❓ Missing Values:")
print(df.isnull().sum())
print("\n📊 Basic Statistics:")
print(df.describe())

# =========================
# 3. DATA CLEANING & PREPROCESSING
# =========================
print("\n" + "="*60)
print("🧹 DATA CLEANING & PREPROCESSING")
print("="*60)

# Check for duplicates
duplicates = df.duplicated().sum()
print(f"🔍 Duplicate rows found: {duplicates}")

# Convert date and time columns
df['Date'] = pd.to_datetime(df['Date'])
df['Time'] = pd.to_datetime(df['Time'], format='%H:%M:%S').dt.time
df['DateTime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str))

# Extract useful datetime features
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Month_Name'] = df['Date'].dt.month_name()
df['Day'] = df['Date'].dt.day
df['Day_Name'] = df['Date'].dt.day_name()
df['Hour'] = pd.to_datetime(df['Time'].astype(str)).dt.hour
df['Day_of_Week'] = df['Date'].dt.dayofweek
df['Weekend'] = df['Day_of_Week'].isin([5, 6])  # 5=Saturday, 6=Sunday

# Calculate additional metrics
df['Total_Cost'] = df['cogs']  # Cost of Goods Sold
df['Profit'] = df['gross income']
df['Profit_Margin'] = (df['Profit'] / df['Sales']) * 100
df['Revenue_Per_Item'] = df['Sales'] / df['Quantity']
df['Transaction_Size'] = df['Sales']

# Check cleaned data
print(f"✅ Data shape after preprocessing: {df.shape}")
print(f"📅 Date range: {df['Date'].min()} to {df['Date'].max()}")
print(f"⏰ Time range: {df['Time'].min()} to {df['Time'].max()}")

# =========================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# =========================
print("\n" + "="*60)
print("🔍 EXPLORATORY DATA ANALYSIS (EDA)")
print("="*60)

# 4.1 Revenue & Sales Analysis
print("\n💰 REVENUE & SALES ANALYSIS")
total_revenue = df['Sales'].sum()
total_profit = df['Profit'].sum()
total_transactions = len(df)
avg_transaction_value = df['Sales'].mean()

print(f"💰 Total Revenue: ${total_revenue:,.2f}")
print(f"📈 Total Profit: ${total_profit:,.2f}")
print(f"🛒 Total Transactions: {total_transactions:,}")
print(f"💵 Average Transaction Value: ${avg_transaction_value:.2f}")
print(f"📊 Average Profit Margin: {df['Profit_Margin'].mean():.1f}%")

# 4.2 Category-wise Analysis
print("\n📦 CATEGORY-WISE ANALYSIS")

# Product Line Analysis
product_analysis = df.groupby('Product line').agg({
    'Sales': ['sum', 'mean', 'count'],
    'Profit': 'sum',
    'Quantity': 'sum',
    'Rating': 'mean'
}).round(2)

product_analysis.columns = ['Total_Sales', 'Avg_Sale', 'Transaction_Count', 
                           'Total_Profit', 'Total_Quantity', 'Avg_Rating']
product_analysis['Profit_Margin'] = (product_analysis['Total_Profit'] / product_analysis['Total_Sales'] * 100).round(1)

print("📊 Product Line Performance:")
print(product_analysis.sort_values('Total_Sales', ascending=False))

# 4.3 Branch & City Analysis
print("\n🏪 BRANCH & CITY ANALYSIS")
branch_analysis = df.groupby(['City', 'Branch']).agg({
    'Sales': 'sum',
    'Profit': 'sum',
    'Invoice ID': 'count',
    'Rating': 'mean'
}).round(2)

branch_analysis.columns = ['Total_Sales', 'Total_Profit', 'Transaction_Count', 'Avg_Rating']
branch_analysis['Sales_Per_Transaction'] = (branch_analysis['Total_Sales'] / branch_analysis['Transaction_Count']).round(2)
print(branch_analysis.sort_values('Total_Sales', ascending=False))

# 4.4 Customer Analysis
print("\n👥 CUSTOMER ANALYSIS")
customer_analysis = df.groupby(['Customer type', 'Gender']).agg({
    'Sales': ['sum', 'mean', 'count'],
    'Profit': 'sum',
    'Rating': 'mean'
}).round(2)

customer_analysis.columns = ['Total_Sales', 'Avg_Sale', 'Transaction_Count', 
                            'Total_Profit', 'Avg_Rating']
print(customer_analysis)

# 4.5 Payment Method Analysis
print("\n💳 PAYMENT METHOD ANALYSIS")
payment_analysis = df.groupby('Payment').agg({
    'Sales': ['sum', 'mean', 'count'],
    'Profit': 'sum',
    'Rating': 'mean'
}).round(2)

payment_analysis.columns = ['Total_Sales', 'Avg_Sale', 'Transaction_Count', 
                           'Total_Profit', 'Avg_Rating']
print(payment_analysis.sort_values('Total_Sales', ascending=False))

# =========================
# 5. VISUALIZATIONS
# =========================
print("\n" + "="*60)
print("📊 DATA VISUALIZATIONS")
print("="*60)

# Create a dashboard layout
fig_dashboard = plt.figure(figsize=(20, 16))

# 5.1 Revenue Trend Over Time
ax1 = plt.subplot(3, 3, 1)
daily_revenue = df.groupby('Date')['Sales'].sum().reset_index()
plt.plot(daily_revenue['Date'], daily_revenue['Sales'], linewidth=2)
plt.title('📈 Daily Revenue Trend', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Revenue ($)')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# 5.2 Monthly Revenue
ax2 = plt.subplot(3, 3, 2)
monthly_revenue = df.groupby(['Month', 'Month_Name'])['Sales'].sum().reset_index()
monthly_revenue = monthly_revenue.sort_values('Month')
bars = plt.bar(monthly_revenue['Month_Name'], monthly_revenue['Sales'], color='skyblue')
plt.title('📅 Monthly Revenue Comparison', fontsize=14, fontweight='bold')
plt.xlabel('Month')
plt.ylabel('Revenue ($)')
plt.xticks(rotation=45)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'${height:,.0f}', ha='center', va='bottom', fontsize=9)

# 5.3 Product Line Performance
ax3 = plt.subplot(3, 3, 3)
product_sales = df.groupby('Product line')['Sales'].sum().sort_values(ascending=True)
plt.barh(range(len(product_sales)), product_sales.values, color='lightgreen')
plt.yticks(range(len(product_sales)), product_sales.index)
plt.title('📦 Sales by Product Line', fontsize=14, fontweight='bold')
plt.xlabel('Total Sales ($)')
plt.tight_layout()

# 5.4 Branch Performance
ax4 = plt.subplot(3, 3, 4)
branch_sales = df.groupby(['City', 'Branch'])['Sales'].sum().unstack()
branch_sales.plot(kind='bar', ax=ax4)
plt.title('🏪 Sales by City & Branch', fontsize=14, fontweight='bold')
plt.xlabel('City')
plt.ylabel('Sales ($)')
plt.xticks(rotation=0)
plt.legend(title='Branch')
plt.grid(True, alpha=0.3)

# 5.5 Customer Type Analysis
ax5 = plt.subplot(3, 3, 5)
customer_sales = df.groupby(['Customer type', 'Gender'])['Sales'].sum().unstack()
customer_sales.plot(kind='bar', ax=ax5)
plt.title('👥 Sales by Customer Type & Gender', fontsize=14, fontweight='bold')
plt.xlabel('Customer Type')
plt.ylabel('Sales ($)')
plt.xticks(rotation=0)
plt.legend(title='Gender')
plt.grid(True, alpha=0.3)

# 5.6 Hourly Sales Pattern
ax6 = plt.subplot(3, 3, 6)
hourly_sales = df.groupby('Hour')['Sales'].sum()
plt.plot(hourly_sales.index, hourly_sales.values, marker='o', linewidth=2)
plt.title('⏰ Hourly Sales Pattern', fontsize=14, fontweight='bold')
plt.xlabel('Hour of Day')
plt.ylabel('Sales ($)')
plt.xticks(range(0, 24))
plt.grid(True, alpha=0.3)

# 5.7 Payment Method Distribution
ax7 = plt.subplot(3, 3, 7)
payment_counts = df['Payment'].value_counts()
plt.pie(payment_counts.values, labels=payment_counts.index, autopct='%1.1f%%',
        colors=['lightcoral', 'lightblue', 'lightgreen'])
plt.title('💳 Payment Method Distribution', fontsize=14, fontweight='bold')

# 5.8 Rating Distribution
ax8 = plt.subplot(3, 3, 8)
plt.hist(df['Rating'], bins=20, edgecolor='black', alpha=0.7)
plt.title('⭐ Customer Rating Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Rating')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)

# 5.9 Profit Margin by Product Line
ax9 = plt.subplot(3, 3, 9)
profit_margin = df.groupby('Product line')['Profit_Margin'].mean().sort_values(ascending=True)
plt.barh(range(len(profit_margin)), profit_margin.values, color='gold')
plt.yticks(range(len(profit_margin)), profit_margin.index)
plt.title('💰 Profit Margin by Product Line', fontsize=14, fontweight='bold')
plt.xlabel('Average Profit Margin (%)')

plt.suptitle('🛒 SUPERMARKET SALES ANALYSIS DASHBOARD', fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# =========================
# 6. INTERACTIVE PLOTLY VISUALIZATIONS
# =========================
print("\n" + "="*60)
print("🎯 INTERACTIVE VISUALIZATIONS (Plotly)")
print("="*60)

# 6.1 Interactive Revenue Trend
fig1 = px.line(daily_revenue, x='Date', y='Sales',
               title='📈 Interactive Daily Revenue Trend',
               labels={'Sales': 'Revenue ($)', 'Date': 'Date'},
               template='plotly_white')
fig1.update_traces(line=dict(width=3))
fig1.update_layout(hovermode='x unified')
fig1.show()

# 6.2 Product Line Performance (Interactive)
fig2 = px.bar(product_sales.reset_index(), x='Sales', y='Product line',
              orientation='h',
              title='📦 Product Line Performance',
              labels={'Sales': 'Total Sales ($)', 'Product line': 'Product Line'},
              color='Sales',
              color_continuous_scale='Viridis')
fig2.update_layout(yaxis={'categoryorder': 'total ascending'})
fig2.show()

# 6.3 Geographic Performance
fig3 = px.sunburst(df, path=['City', 'Branch', 'Product line'],
                   values='Sales',
                   title='🌍 Sales Distribution: City → Branch → Product Line',
                   color='Sales',
                   color_continuous_scale='RdBu')
fig3.show()

# 6.4 3D Visualization: Product, Time, and Revenue
fig4 = px.scatter_3d(df.sample(500), x='Hour', y='Product line', z='Sales',
                     color='Customer type', size='Quantity',
                     title='🎯 3D Analysis: Hour vs Product vs Sales',
                     labels={'Hour': 'Hour of Day', 'Sales': 'Revenue ($)'})
fig4.show()

# 6.5 Correlation Heatmap
numeric_cols = ['Sales', 'Quantity', 'Unit price', 'Tax 5%', 'cogs', 
                'gross income', 'Rating', 'Profit', 'Profit_Margin']
correlation_matrix = df[numeric_cols].corr()

fig5 = px.imshow(correlation_matrix,
                 labels=dict(color="Correlation"),
                 x=correlation_matrix.columns,
                 y=correlation_matrix.columns,
                 title='🔥 Correlation Heatmap',
                 color_continuous_scale='RdBu',
                 zmin=-1, zmax=1)
fig5.update_layout(width=800, height=800)
fig5.show()

# =========================
# 7. ADVANCED ANALYSIS
# =========================
print("\n" + "="*60)
print("🔬 ADVANCED ANALYSIS")
print("="*60)

# 7.1 Time Series Decomposition
print("\n⏰ TIME SERIES ANALYSIS")
# Resample to daily frequency
daily_ts = df.set_index('Date').resample('D')['Sales'].sum()

print(f"📊 Daily Statistics:")
print(f"   • Mean Daily Sales: ${daily_ts.mean():,.2f}")
print(f"   • Median Daily Sales: ${daily_ts.median():,.2f}")
print(f"   • Std Daily Sales: ${daily_ts.std():,.2f}")
print(f"   • Best Day: {daily_ts.idxmax().strftime('%Y-%m-%d')} (${daily_ts.max():,.2f})")
print(f"   • Worst Day: {daily_ts.idxmin().strftime('%Y-%m-%d')} (${daily_ts.min():,.2f})")

# 7.2 Customer Segmentation Analysis
print("\n👥 CUSTOMER SEGMENTATION ANALYSIS")

# RFM Analysis (Recency, Frequency, Monetary)
from datetime import datetime

# Calculate RFM metrics
max_date = df['Date'].max()
rfm_data = df.groupby('Invoice ID').agg({
    'Date': lambda x: (max_date - x.max()).days,  # Recency
    'Invoice ID': 'count',  # Frequency
    'Sales': 'sum'  # Monetary
}).rename(columns={'Date': 'Recency', 'Invoice ID': 'Frequency', 'Sales': 'Monetary'})

# Create RFM segments
rfm_data['R_Quartile'] = pd.qcut(rfm_data['Recency'], 4, labels=[4, 3, 2, 1])
rfm_data['F_Quartile'] = pd.qcut(rfm_data['Frequency'].rank(method='first'), 4, labels=[1, 2, 3, 4])
rfm_data['M_Quartile'] = pd.qcut(rfm_data['Monetary'], 4, labels=[1, 2, 3, 4])

rfm_data['RFM_Score'] = rfm_data['R_Quartile'].astype(str) + rfm_data['F_Quartile'].astype(str) + rfm_data['M_Quartile'].astype(str)

# Define customer segments
def segment_customer(rfm_score):
    if rfm_score in ['444', '443', '434', '433']:
        return 'Champions'
    elif rfm_score in ['344', '343', '334', '333', '344', '343']:
        return 'Loyal Customers'
    elif rfm_score in ['222', '223', '232', '233']:
        return 'Potential Loyalists'
    elif rfm_score in ['111', '112', '121', '122']:
        return 'New Customers'
    elif rfm_score in ['411', '412', '421', '422']:
        return 'Promising'
    elif rfm_score in ['311', '312', '321', '322']:
        return 'Need Attention'
    else:
        return 'Others'

rfm_data['Segment'] = rfm_data['RFM_Score'].apply(segment_customer)

print("🎯 Customer Segments Distribution:")
segment_distribution = rfm_data['Segment'].value_counts()
print(segment_distribution)

# 7.3 Profitability Analysis
print("\n💰 PROFITABILITY ANALYSIS")

# Calculate profitability by different dimensions
profit_metrics = pd.DataFrame({
    'Dimension': ['Product Line', 'Customer Type', 'Payment Method', 'City', 'Hour'],
    'Most_Profitable': [
        df.groupby('Product line')['Profit'].sum().idxmax(),
        df.groupby('Customer type')['Profit'].sum().idxmax(),
        df.groupby('Payment')['Profit'].sum().idxmax(),
        df.groupby('City')['Profit'].sum().idxmax(),
        df.groupby('Hour')['Profit'].sum().idxmax()
    ],
    'Profit_Amount': [
        df.groupby('Product line')['Profit'].sum().max(),
        df.groupby('Customer type')['Profit'].sum().max(),
        df.groupby('Payment')['Profit'].sum().max(),
        df.groupby('City')['Profit'].sum().max(),
        df.groupby('Hour')['Profit'].sum().max()
    ],
    'Profit_Margin': [
        df.groupby('Product line')['Profit_Margin'].mean().max(),
        df.groupby('Customer type')['Profit_Margin'].mean().max(),
        df.groupby('Payment')['Profit_Margin'].mean().max(),
        df.groupby('City')['Profit_Margin'].mean().max(),
        df.groupby('Hour')['Profit_Margin'].mean().max()
    ]
})

print("📊 Most Profitable Categories:")
print(profit_metrics.to_string(index=False))

# 7.4 Basket Analysis (What products are bought together)
print("\n🛍️ MARKET BASKET ANALYSIS (Top Product Combinations)")

# Since we don't have transaction-level product combinations in this dataset,
# we'll analyze product preferences by customer type
product_preferences = df.pivot_table(
    index='Customer type',
    columns='Product line',
    values='Sales',
    aggfunc='count',
    fill_value=0
)

print("📋 Product Preferences by Customer Type:")
print(product_preferences)

# 7.5 Seasonal Analysis
print("\n🌦️ SEASONAL ANALYSIS")
df['Week_of_Year'] = df['Date'].dt.isocalendar().week
weekly_sales = df.groupby('Week_of_Year')['Sales'].sum()

# Identify seasonal patterns
print(f"📈 Best Week: Week {weekly_sales.idxmax()} (${weekly_sales.max():,.2f})")
print(f"📉 Worst Week: Week {weekly_sales.idxmin()} (${weekly_sales.min():,.2f})")
print(f"📊 Average Weekly Sales: ${weekly_sales.mean():,.2f}")

# =========================
# 8. INSIGHTS & RECOMMENDATIONS
# =========================
print("\n" + "="*60)
print("💡 KEY INSIGHTS & RECOMMENDATIONS")
print("="*60)

# Calculate key metrics
top_product = df.groupby('Product line')['Sales'].sum().idxmax()
top_city = df.groupby('City')['Sales'].sum().idxmax()
best_hour = df.groupby('Hour')['Sales'].sum().idxmax()
best_customer_type = df.groupby('Customer type')['Sales'].sum().idxmax()
best_payment = df.groupby('Payment')['Sales'].sum().idxmax()

print("\n🎯 TOP PERFORMERS:")
print(f"   • Top Product Line: {top_product}")
print(f"   • Top City: {top_city}")
print(f"   • Best Hour for Sales: {best_hour}:00")
print(f"   • Most Valuable Customer Type: {best_customer_type}")
print(f"   • Most Popular Payment Method: {best_payment}")

print("\n📊 PERFORMANCE METRICS:")
print(f"   • Overall Profit Margin: {df['Profit_Margin'].mean():.1f}%")
print(f"   • Average Transaction Value: ${df['Sales'].mean():.2f}")
print(f"   • Average Customer Rating: {df['Rating'].mean():.1f}/10")
print(f"   • Weekend vs Weekday Sales Ratio: {(df[df['Weekend']]['Sales'].sum() / df[~df['Weekend']]['Sales'].sum()):.2f}")

print("\n🚀 GROWTH OPPORTUNITIES:")
print("   1. Focus on promoting underperforming product lines during peak hours")
print("   2. Increase marketing efforts in lower-performing cities")
print("   3. Implement loyalty programs for 'Normal' customer type to match 'Member' performance")
print("   4. Optimize staffing during peak hours (10 AM - 7 PM)")
print("   5. Bundle high-margin products with popular items")

print("\n🎯 RECOMMENDATIONS:")
print("   📍 OPERATIONAL:")
print("   • Increase stock of top-selling products during weekends")
print("   • Schedule more staff during peak hours (12 PM - 3 PM)")
print("   • Implement cross-selling strategies based on product preferences")
print("   ")
print("   📍 MARKETING:")
print("   • Target 'Normal' customers with membership promotion")
print("   • Create bundle offers for low-performing but high-margin products")
print("   • Launch time-based promotions during low-traffic hours")
print("   ")
print("   📍 STRATEGIC:")
print("   • Expand product lines with highest profit margins")
print("   • Consider opening new branches in high-performing cities")
print("   • Invest in customer experience to improve ratings")

# =========================
# 9. EXPORT ANALYSIS RESULTS
# =========================
print("\n" + "="*60)
print("💾 EXPORTING ANALYSIS RESULTS")
print("="*60)

# Create summary report
summary_report = pd.DataFrame({
    'Metric': [
        'Total Revenue', 'Total Profit', 'Total Transactions',
        'Average Transaction Value', 'Average Profit Margin',
        'Average Customer Rating', 'Peak Sales Hour',
        'Best Performing Product', 'Best Performing City',
        'Most Common Payment Method'
    ],
    'Value': [
        f"${total_revenue:,.2f}",
        f"${total_profit:,.2f}",
        f"{total_transactions:,}",
        f"${avg_transaction_value:.2f}",
        f"{df['Profit_Margin'].mean():.1f}%",
        f"{df['Rating'].mean():.1f}/10",
        f"{best_hour}:00",
        top_product,
        top_city,
        best_payment
    ]
})

# Export to CSV
summary_report.to_csv('supermarket_analysis_summary.csv', index=False)
product_analysis.to_csv('product_line_analysis.csv')
branch_analysis.to_csv('branch_analysis.csv')
rfm_data.to_csv('customer_segmentation_rfm.csv')

print("✅ Analysis results exported to CSV files:")
print("   • supermarket_analysis_summary.csv")
print("   • product_line_analysis.csv")
print("   • branch_analysis.csv")
print("   • customer_segmentation_rfm.csv")

print("\n" + "="*60)
print("🎉 ANALYSIS COMPLETE! ✅")
print("="*60)
print(f"📊 Total Analysis Time: {pd.Timestamp.now()}")
print("="*60)