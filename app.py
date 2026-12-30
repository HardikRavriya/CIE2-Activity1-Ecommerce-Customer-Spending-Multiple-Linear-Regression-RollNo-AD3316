
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="E-Commerce Spending Prediction",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}
.hero {
    background: linear-gradient(120deg, #12345b, #1769aa, #398bd0);
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
}
.hero h1 {
    color: white !important;
    font-size: 32px;
    font-weight: 750;
    margin-bottom: 8px;
}
.hero p {
    color: #e7f2ff !important;
    font-size: 16px;
    margin-bottom: 0;
}
.metric-card {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-top: 4px solid #3288ce;
    border-radius: 13px;
    padding: 18px;
    min-height: 115px;
}
.metric-label {
    color: var(--text-color);
    opacity: 0.75;
    font-size: 14px;
}
.metric-value {
    color: var(--text-color);
    font-size: 26px;
    font-weight: 750;
    margin-top: 7px;
}
.metric-note {
    color: var(--text-color);
    opacity: 0.65;
    font-size: 12px;
    margin-top: 4px;
}
.section-card {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 18px;
}
.stButton > button,
.stFormSubmitButton > button {
    background: #1769aa;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 650;
    padding: 10px 18px;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #10558e;
    color: white;
    border: none;
}
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128, 128, 128, 0.2);
}
[data-testid="stNumberInput"] input {
    border-radius: 8px;
}
h2, h3 {
    font-weight: 700;
}
.prediction-result {
    background: var(--secondary-background-color);
    border: 1px solid rgba(50, 136, 206, 0.5);
    border-left: 5px solid #3288ce;
    border-radius: 13px;
    padding: 22px;
    margin-top: 20px;
}
.prediction-amount {
    color: #3288ce !important;
    font-size: 36px;
    font-weight: 800;
}
</style>
""", unsafe_allow_html=True)

FEATURES = [
    "Avg. Session Length",
    "Time on App",
    "Time on Website",
    "Length of Membership"
]

TARGET = "Yearly Amount Spent"


@st.cache_data
def load_data():
    return pd.read_csv("Ecommerce Customers.csv")


@st.cache_resource
def train_model(data):
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "MSE": mean_squared_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions)
    }

    return model, X_test, y_test, predictions, metrics


try:
    df = load_data()
    model, X_test, y_test, predictions, metrics = train_model(df)

except Exception as error:
    st.error(
        "Unable to load the dataset. "
        "Make sure Ecommerce Customers.csv "
        "is in the same folder as app.py."
    )
    st.code(str(error))
    st.stop()


with st.sidebar:
    st.markdown("## 🛍️ E-Commerce")
    st.caption("Customer Spending Prediction")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Predict Spending",
            "Model Performance",
            "Dataset Explorer"
        ]
    )

    st.divider()
    st.markdown("### Model Information")
    st.info("Multiple Linear Regression")
    st.caption("RCA | CIE Activity 6")
    st.divider()
    st.caption("Developed using Python and Streamlit")


st.markdown("""
<div class="hero">
<h1>🛍️ E-Commerce Customer Spending Prediction</h1>
<p>
Predict yearly customer spending using browsing
behaviour and membership information.
</p>
</div>
""", unsafe_allow_html=True)


if page == "Overview":

    st.subheader("📊 Project Dashboard")

    st.write(
        "Welcome to the E-Commerce Customer Spending "
        "Prediction application."
    )

    columns = st.columns(4)

    overview_cards = [
        ("Dataset Records", f"{len(df):,}", "Total customers"),
        ("Input Features", "4", "Predictor variables"),
        ("Training Records", f"{int(len(df)*0.8):,}", "80% of dataset"),
        ("Testing Records", f"{len(df)-int(len(df)*0.8):,}", "20% of dataset")
    ]

    for col, (label, value, note) in zip(columns, overview_cards):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-note">{note}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")
    st.subheader("Model Performance")

    columns = st.columns(4)

    performance = [
        ("R² Score", f"{metrics['R2']:.4f}"),
        ("MAE", f"{metrics['MAE']:.4f}"),
        ("RMSE", f"{metrics['RMSE']:.4f}"),
        ("MSE", f"{metrics['MSE']:.4f}")
    ]

    for col, (label, value) in zip(columns, performance):
        with col:
            st.metric(label, value)

    st.divider()
    st.subheader("Features Used in Prediction")

    feature_info = pd.DataFrame({
        "Feature": FEATURES,
        "Description": [
            "Average duration of a customer session",
            "Time spent using the mobile application",
            "Time spent browsing the website",
            "Duration of customer membership"
        ]
    })

    st.dataframe(
        feature_info,
        use_container_width=True,
        hide_index=True
    )


elif page == "Predict Spending":

    st.subheader("💰 Customer Spending Prediction")

    st.write(
        "Enter the customer details to estimate "
        "their yearly spending."
    )

    with st.form("prediction_form"):

        left, right = st.columns(2)

        with left:
            session = st.number_input(
                "Average Session Length",
                min_value=0.0,
                value=34.5,
                step=0.1
            )

            app_time = st.number_input(
                "Time on App",
                min_value=0.0,
                value=12.5,
                step=0.1
            )

        with right:
            website_time = st.number_input(
                "Time on Website",
                min_value=0.0,
                value=37.0,
                step=0.1
            )

            membership = st.number_input(
                "Length of Membership",
                min_value=0.0,
                value=4.0,
                step=0.1
            )

        submitted = st.form_submit_button(
            "🔍 Predict Yearly Spending",
            type="primary",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "Avg. Session Length": session,
            "Time on App": app_time,
            "Time on Website": website_time,
            "Length of Membership": membership
        }])

        result = model.predict(input_data)[0]

        st.markdown(
            f"""
            <div class="prediction-result">
                <h3>Estimated Yearly Spending</h3>
                <div class="prediction-amount">
                    {result:,.2f}
                </div>
                <p>Predicted using Multiple Linear Regression</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("### Customer Input Details")

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )


elif page == "Model Performance":

    st.subheader("📈 Model Evaluation")

    st.write(
        "Performance metrics calculated using "
        "the test dataset."
    )

    columns = st.columns(4)

    for col, (label, value) in zip(
        columns,
        [
            ("R² Score", f"{metrics['R2']:.4f}"),
            ("MAE", f"{metrics['MAE']:.4f}"),
            ("RMSE", f"{metrics['RMSE']:.4f}"),
            ("MSE", f"{metrics['MSE']:.4f}")
        ]
    ):
        with col:
            st.metric(label, value)

    st.divider()
    st.subheader("Actual vs Predicted Values")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        y_test,
        predictions,
        alpha=0.7
    )

    low = min(y_test.min(), predictions.min())
    high = max(y_test.max(), predictions.max())

    ax.plot(
        [low, high],
        [low, high],
        linestyle="--"
    )

    ax.set_xlabel("Actual Yearly Spending")
    ax.set_ylabel("Predicted Yearly Spending")
    ax.set_title("Actual vs Predicted Spending")
    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.subheader("Model Coefficients")

    coefficient_data = pd.DataFrame({
        "Feature": FEATURES,
        "Coefficient": model.coef_
    })

    st.dataframe(
        coefficient_data,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Model intercept: {model.intercept_:.4f}"
    )


elif page == "Dataset Explorer":

    st.subheader("📁 Dataset Explorer")

    st.write(
        "Explore the dataset used to train the prediction model."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", f"{df.shape[0]:,}")
    col2.metric("Total Columns", f"{df.shape[1]:,}")

    col3.metric(
        "Missing Values",
        f"{int(df.isnull().sum().sum()):,}"
    )

    st.divider()
    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.divider()
    st.subheader("Statistical Summary")

    st.dataframe(
        df[FEATURES + [TARGET]].describe().T,
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download Dataset Preview",
        data=df.head(100).to_csv(index=False),
        file_name="ecommerce_customer_preview.csv",
        mime="text/csv"
    )


st.divider()

st.caption(
    "E-Commerce Customer Spending Prediction | "
    "Multiple Linear Regression | RCA CIE Activity 6"
)
