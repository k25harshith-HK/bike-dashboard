import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Bike Rental Dashboard", layout="wide")

# -----------------------------
# Title & Introduction
# -----------------------------
st.title("🚲 Washington D.C. Bike Rental Dashboard")
st.write("""
This interactive dashboard explores how **time, weather, seasons, and working days**
affect bike rental demand in Washington D.C. (2011–2012).
""")

# -----------------------------
# Load Data
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("train.csv")
    df["datetime"] = pd.to_datetime(df["datetime"])

    # Time features
    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["weekday"] = df["datetime"].dt.day_name()
    df["hour"] = df["datetime"].dt.hour

    # Season mapping
    season_map = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
    df["season"] = df["season"].map(season_map)

    # Day period
    bins = [0, 6, 12, 18, 24]
    labels = ["Night", "Morning", "Afternoon", "Evening"]
    df["day_period"] = pd.cut(df["hour"], bins=bins, labels=labels, right=False)

    return df

df = load_data()

# -----------------------------
# Sidebar Filters (WIDGETS)
# -----------------------------
st.sidebar.header("🔎 Filters")

year = st.sidebar.selectbox("Select Year", sorted(df["year"].unique()))
season = st.sidebar.multiselect(
    "Select Season", df["season"].unique(), default=df["season"].unique()
)
working_day = st.sidebar.radio(
    "Working Day", ["All", "Working Day", "Non-Working Day"]
)

# Apply filters
filtered_df = df[df["year"] == year]
filtered_df = filtered_df[filtered_df["season"].isin(season)]

if working_day == "Working Day":
    filtered_df = filtered_df[filtered_df["workingday"] == 1]
elif working_day == "Non-Working Day":
    filtered_df = filtered_df[filtered_df["workingday"] == 0]

# -----------------------------
# Plot 1: Hourly Rentals
# -----------------------------
st.subheader("⏰ Mean Hourly Bike Rentals")

hourly_mean = filtered_df.groupby("hour")["count"].mean()

fig1, ax1 = plt.subplots()
ax1.plot(hourly_mean.index, hourly_mean.values)
ax1.set_xlabel("Hour of Day")
ax1.set_ylabel("Mean Rentals")
st.pyplot(fig1)

st.write("📌 Peak rentals occur during commuting hours.")

# -----------------------------
# Plot 2: Rentals by Day Period
# -----------------------------
st.subheader("🌤️ Rentals by Period of the Day")

period_mean = filtered_df.groupby("day_period")["count"].mean()

fig2, ax2 = plt.subplots()
ax2.bar(period_mean.index.astype(str), period_mean.values)
ax2.set_xlabel("Day Period")
ax2.set_ylabel("Mean Rentals")
st.pyplot(fig2)

# -----------------------------
# Plot 3: Monthly Trend
# -----------------------------
st.subheader("📅 Monthly Mean Rentals")

monthly_mean = filtered_df.groupby("month")["count"].mean()

fig3, ax3 = plt.subplots()
ax3.plot(monthly_mean.index, monthly_mean.values, marker="o")
ax3.set_xlabel("Month")
ax3.set_ylabel("Mean Rentals")
st.pyplot(fig3)

# -----------------------------
# Plot 4: Weather Impact
# -----------------------------
st.subheader("🌦️ Weather vs Rentals")

weather_mean = filtered_df.groupby("weather")["count"].mean()

fig4, ax4 = plt.subplots()
ax4.bar(weather_mean.index.astype(str), weather_mean.values)
ax4.set_xlabel("Weather Category")
ax4.set_ylabel("Mean Rentals")
st.pyplot(fig4)

st.write("📌 Clear weather leads to higher bike rentals.")

# -----------------------------
# Plot 5: Correlation Heatmap
# -----------------------------
st.subheader("🔗 Correlation Heatmap")

numeric_df = filtered_df.select_dtypes(include=np.number)

fig5, ax5 = plt.subplots(figsize=(8, 6))
sns.heatmap(numeric_df.corr(), annot=False, cmap="coolwarm", ax=ax5)
st.pyplot(fig5)

# -----------------------------
# Conclusion
# -----------------------------
st.markdown("""
### ✅ Key Takeaways
- Bike rentals peak during **morning and evening commute hours**
- **Weather and seasonality** strongly influence demand
- **Working days** show different patterns compared to non-working days
""")
