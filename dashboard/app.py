
from datetime import datetime

import pandas as pd
import streamlit as st
from pathlib import Path

# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AI Inventory Intelligence",
    page_icon="📦",
    layout="wide"
)

# Find project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "inventory_priority.csv"
)

EXPLANATIONS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "inventory_explanations.csv"
)

COMPARISON_FILE = PROJECT_ROOT / "reports" / "model_comparison.csv"

SHAP_PLOT_FILE = PROJECT_ROOT / "reports" / "figures" / "shap_summary.png"

FEEDBACK_FILE = (
    PROJECT_ROOT
    / "data"
    / "feedback"
    / "verification_feedback.csv"
)

FEEDBACK_COLUMNS = [
    "timestamp",
    "product_id",
    "predicted_priority",
    "discrepancy_probability",
    "verified_discrepancy",
    "counted_stock",
    "notes"
]

# --------------------------------------------------
# 2. Dashboard title
# --------------------------------------------------

st.title("📦 AI Inventory Discrepancy Intelligence")
st.write(
    "An AI-powered prototype for inventory discrepancy "
    "analysis and verification prioritization."
)

st.info(
    "This prototype uses synthetic inventory data. "
    "Its predictions have not been validated on real retail data."
)

# --------------------------------------------------
# 3. Load data
# --------------------------------------------------

@st.cache_data
def load_data(file_path):
    return pd.read_csv(file_path)

if not DATA_FILE.exists():
    st.error(
        f"Inventory data file not found: {DATA_FILE}"
    )
    st.stop()

df = load_data(DATA_FILE)

required_columns = [
    "product_id",
    "category",
    "recorded_stock",
    "physical_stock",
    "discrepancy",
    "discrepancy_probability",
    "verification_priority"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(f"Missing columns: {missing_columns}")
    st.stop()

# Add SHAP reasons if shap_analysis.py has been run
HAS_EXPLANATIONS = EXPLANATIONS_FILE.exists()

if HAS_EXPLANATIONS:
    explanations = load_data(EXPLANATIONS_FILE)
    df = df.merge(explanations, on="product_id", how="left")
    df["top_reasons"] = (
        df[["reason_1", "reason_2", "reason_3"]]
        .fillna("")
        .agg("; ".join, axis=1)
        .str.strip("; ")
    )

# --------------------------------------------------
# 4. Sidebar filters
# --------------------------------------------------

st.sidebar.header("Inventory Filters")

categories = sorted(df["category"].dropna().unique())

selected_categories = st.sidebar.multiselect(
    "Select categories",
    options=categories,
    default=categories
)

priorities = ["High", "Medium", "Low"]

selected_priorities = st.sidebar.multiselect(
    "Select verification priorities",
    options=priorities,
    default=priorities
)

filtered_df = df[
    df["category"].isin(selected_categories)
    & df["verification_priority"].isin(selected_priorities)
].copy()

# --------------------------------------------------
# 5. Inventory overview
# --------------------------------------------------

st.header("1. Inventory Overview")

total_products = len(filtered_df)

discrepancy_rate = (
    filtered_df["discrepancy"].mean() * 100
    if total_products > 0
    else 0
)

high_priority_count = (
    filtered_df["verification_priority"] == "High"
).sum()

actual_discrepancies = int(
    filtered_df["discrepancy"].sum()
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Products",
    f"{total_products:,}"
)

col2.metric(
    "Actual Discrepancy Rate",
    f"{discrepancy_rate:.2f}%"
)

col3.metric(
    "High-Priority Products",
    f"{high_priority_count:,}"
)

col4.metric(
    "Actual Discrepancies",
    f"{actual_discrepancies:,}"
)

# --------------------------------------------------
# 6. Priority analysis
# --------------------------------------------------

st.header("2. Verification Priority Analysis")

priority_order = ["High", "Medium", "Low"]

priority_counts = (
    filtered_df["verification_priority"]
    .value_counts()
    .reindex(priority_order, fill_value=0)
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Products by Priority")
    st.bar_chart(priority_counts)

with col2:
    st.subheader("Discrepancy Rate by Priority")

    priority_rates = (
        filtered_df.groupby(
            "verification_priority",
            observed=False
        )["discrepancy"]
        .mean()
        .reindex(priority_order)
        * 100
    )

    st.bar_chart(priority_rates.dropna())

# --------------------------------------------------
# 7. Category analysis
# --------------------------------------------------

st.header("3. Category Analysis")

category_summary = (
    filtered_df.groupby("category")
    .agg(
        total_products=("product_id", "count"),
        actual_discrepancies=("discrepancy", "sum"),
        average_probability=(
            "discrepancy_probability", "mean"
        )
    )
)

category_summary["discrepancy_rate"] = (
    category_summary["actual_discrepancies"]
    / category_summary["total_products"]
    * 100
)

st.dataframe(
    category_summary.round(2),
    use_container_width=True
)

st.bar_chart(category_summary["discrepancy_rate"])

# --------------------------------------------------
# 8. Inventory records
# --------------------------------------------------

st.header("4. Inventory Records")

search_id = st.text_input(
    "Search by Product ID",
    placeholder="Example: P13658"
)

display_df = filtered_df.copy()

if search_id.strip():
    display_df = display_df[
        display_df["product_id"]
        .astype(str)
        .str.contains(search_id.strip(), case=False, na=False)
    ]

display_columns = [
    "product_id",
    "category",
    "recorded_stock",
    "physical_stock",
    "discrepancy_probability",
    "verification_priority",
    "discrepancy"
]

if HAS_EXPLANATIONS:
    display_columns.append("top_reasons")

st.dataframe(
    display_df[display_columns].sort_values(
        "discrepancy_probability",
        ascending=False
    ).style.format({
        "discrepancy_probability": "{:.2%}"
    }),
    use_container_width=True,
    hide_index=True
)

csv_data = display_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Inventory CSV",
    data=csv_data,
    file_name="filtered_inventory.csv",
    mime="text/csv"
)

# --------------------------------------------------
# 9. Top-K verification list
# --------------------------------------------------

st.header("5. Top Products to Verify First")

top_k = st.slider(
    "How many products can staff check today?",
    min_value=10,
    max_value=200,
    value=50,
    step=10
)

top_k_df = filtered_df.sort_values(
    "discrepancy_probability",
    ascending=False
).head(top_k)

top_k_columns = [
    "product_id",
    "category",
    "recorded_stock",
    "discrepancy_probability",
    "verification_priority"
]

if HAS_EXPLANATIONS:
    top_k_columns.append("top_reasons")

st.dataframe(
    top_k_df[top_k_columns].style.format({
        "discrepancy_probability": "{:.2%}"
    }),
    use_container_width=True,
    hide_index=True
)

st.download_button(
    label=f"Download Top {top_k} Verification List",
    data=top_k_df.to_csv(index=False).encode("utf-8"),
    file_name=f"top_{top_k}_verification_list.csv",
    mime="text/csv"
)

# --------------------------------------------------
# 10. Product explanation (SHAP)
# --------------------------------------------------

st.header("6. Why Is This Product Risky?")

if HAS_EXPLANATIONS:
    product_options = top_k_df["product_id"].tolist()
    if not product_options:
        product_options = df["product_id"].tolist()

    selected_product = st.selectbox(
        "Select a product",
        options=product_options
    )

    product = df[df["product_id"] == selected_product].iloc[0]

    st.write(
        f"**{selected_product}** ({product['category']}) - "
        f"discrepancy probability **{product['discrepancy_probability']:.2%}**, "
        f"priority **{product['verification_priority']}**"
    )

    for column in ["reason_1", "reason_2", "reason_3"]:
        reason = product.get(column)
        if isinstance(reason, str) and reason:
            st.write("- " + reason)

    st.caption(
        "Reasons come from SHAP values: they show which features "
        "pushed this product's risk up or down."
    )

    if SHAP_PLOT_FILE.exists():
        with st.expander("Show overall SHAP feature impact"):
            st.image(str(SHAP_PLOT_FILE))
else:
    st.info(
        "Run src/data_processing/shap_analysis.py to add "
        "explanations for each product."
    )

# --------------------------------------------------
# 11. Verification feedback
# --------------------------------------------------

st.header("7. Record Verification Result")

st.write(
    "After a physical count, record whether the product really "
    "had a discrepancy. This feedback can be used to evaluate and "
    "retrain the model later."
)

with st.form("feedback_form", clear_on_submit=True):
    feedback_product = st.selectbox(
        "Product checked",
        options=df.sort_values(
            "discrepancy_probability", ascending=False
        )["product_id"].tolist()
    )

    verified = st.radio(
        "Was there a discrepancy?",
        options=["Yes", "No"],
        horizontal=True
    )

    counted_stock = st.number_input(
        "Counted stock (units on the shelf)",
        min_value=0,
        step=1
    )

    notes = st.text_input("Notes (optional)")

    submitted = st.form_submit_button("Save Result")

if submitted:
    product = df[df["product_id"] == feedback_product].iloc[0]

    new_row = pd.DataFrame([{
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "product_id": feedback_product,
        "predicted_priority": product["verification_priority"],
        "discrepancy_probability": round(
            float(product["discrepancy_probability"]), 4
        ),
        "verified_discrepancy": 1 if verified == "Yes" else 0,
        "counted_stock": int(counted_stock),
        "notes": notes.strip()
    }], columns=FEEDBACK_COLUMNS)

    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_row.to_csv(
        FEEDBACK_FILE,
        mode="a",
        header=not FEEDBACK_FILE.exists(),
        index=False
    )

    st.success(f"Saved verification result for {feedback_product}.")

if FEEDBACK_FILE.exists():
    feedback_df = pd.read_csv(FEEDBACK_FILE)

    st.subheader("Verification log")
    st.dataframe(feedback_df, use_container_width=True, hide_index=True)

    checked_high = feedback_df[feedback_df["predicted_priority"] == "High"]
    if len(checked_high) > 0:
        hit_rate = checked_high["verified_discrepancy"].mean() * 100
        st.metric(
            "Confirmed discrepancies in checked High-priority products",
            f"{hit_rate:.1f}%"
        )

# --------------------------------------------------
# 12. Model comparison
# --------------------------------------------------

if COMPARISON_FILE.exists():
    st.header("8. Model Comparison")

    comparison = pd.read_csv(COMPARISON_FILE)

    number_formats = {
        column: "{:.2%}" for column in comparison.columns
        if column not in ["Model", "ROC-AUC"]
    }
    number_formats["ROC-AUC"] = "{:.4f}"

    st.dataframe(
        comparison.style.format(number_formats, na_rep="n/a"),
        use_container_width=True,
        hide_index=True
    )


st.caption(
    "AI Inventory Discrepancy Intelligence | Capstone Prototype"
)