
import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split

from database import (
    create_table,
    register_user,
    authenticate_user,
    save_prediction,
    get_predictions
)

from report_generator import create_prediction_report


# ==================================================
# 1. PATHS AND PAGE SETTINGS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "real_estate_model.pkl"

DATASET_PATH = (
    BASE_DIR / "dataset"
    / "RealEstateDataset"
    / "Real estate valuation data set.xlsx"
)

METRICS_PATH = BASE_DIR / "model_metrics.pkl"

st.set_page_config(
    page_title="EstateIQ | Taiwan Real Estate",
    page_icon="🏠",
    layout="wide"
)

create_table()


# ==================================================
# 2. LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None

    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


model = load_model()


# ==================================================
# 3. LOAD DATASET
# ==================================================

@st.cache_data
def load_dataset():

    if not DATASET_PATH.exists():
        return pd.DataFrame()

    data = pd.read_excel(DATASET_PATH)

    required_columns = [
        "No",
        "X1 transaction date",
        "X2 house age",
        "X3 distance to the nearest MRT station",
        "X4 number of convenience stores",
        "X5 latitude",
        "X6 longitude",
        "Y house price of unit area"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    for col in required_columns:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data = data.dropna().drop_duplicates()

    data["Year"] = data[
        "X1 transaction date"
    ].astype(int)

    return data


try:
    df = load_dataset()

except Exception as e:
    df = pd.DataFrame()
    st.error(f"Dataset Error: {e}")


# ==================================================
# 4. SESSION STATE
# ==================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "username" not in st.session_state:
    st.session_state.username = None

if "latest_prediction" not in st.session_state:
    st.session_state.latest_prediction = None


# ==================================================
# 5. CUSTOM CSS
# ==================================================

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}

[data-testid="stSidebar"] {
    background-color: #14213d;
}

[data-testid="stSidebar"] * {
    color: white;
}

.stButton button {
    border-radius: 8px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 6. AUTHENTICATION PAGE
# ==================================================

def authentication_page():

    st.markdown(
        "<h1 style='text-align:center;'>🏠 EstateIQ</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;'>"
        "Taiwan Real Estate Price Prediction System"
        "</p>",
        unsafe_allow_html=True
    )

    left, center, right = st.columns([1, 1.5, 1])

    with center:

        option = st.radio(
            "Choose Option",
            ["Login", "Sign Up"],
            horizontal=True
        )

        if option == "Login":

            st.subheader("Welcome Back")

            username = st.text_input(
                "Username",
                key="login_username"
            )

            password = st.text_input(
                "Password",
                type="password",
                key="login_password"
            )

            if st.button(
                "Login",
                width="stretch"
            ):

                if not username or not password:
                    st.warning(
                        "Enter username and password."
                    )

                else:

                    try:

                        result = authenticate_user(
                            username,
                            password
                        )

                        if result:

                            if isinstance(result, dict):
                                user_id = result["id"]

                            elif isinstance(result, (tuple, list)):
                                user_id = result[0]

                            else:
                                user_id = result

                            st.session_state.logged_in = True
                            st.session_state.username = username
                            st.session_state.user_id = user_id

                            st.success("Login successful!")
                            st.rerun()

                        else:
                            st.error(
                                "Invalid username or password."
                            )

                    except Exception as e:
                        st.error(f"Login error: {e}")

        else:

            st.subheader("Create Account")

            new_username = st.text_input(
                "Create Username",
                key="signup_username"
            )

            new_password = st.text_input(
                "Create Password",
                type="password",
                key="signup_password"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password"
            )

            if st.button(
                "Sign Up",
                width="stretch"
            ):

                if not new_username or not new_password:
                    st.warning("Fill all fields.")

                elif new_password != confirm_password:
                    st.error("Passwords do not match.")

                else:

                    try:

                        success = register_user(
                            new_username,
                            new_password
                        )

                        if success:
                            st.success(
                                "Account created! Please login."
                            )

                        else:
                            st.error(
                                "Username already exists."
                            )

                    except Exception as e:
                        st.error(f"Signup error: {e}")


# ==================================================
# 7. LOGIN CHECK
# ==================================================

if not st.session_state.logged_in:

    authentication_page()
    st.stop()


# ==================================================
# 8. SIDEBAR
# ==================================================

st.sidebar.title("🏠 EstateIQ")

st.sidebar.write(
    f"Welcome, {st.session_state.username}"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "My Profile",
        "All Properties",
        "Property Map",
        "Price Prediction",
        "Property Comparison",
        "Property Recommendation",
        "Prediction History",
        "Analytics",
        "Model Performance"
    ]
)

if st.sidebar.button(
    "Logout",
    width="stretch"
):

    st.session_state.logged_in = False
    st.session_state.username = None
    st.session_state.user_id = None
    st.session_state.latest_prediction = None

    st.rerun()


# ==================================================
# 9. COMMON SETTINGS
# ==================================================

if df.empty:
    st.error("Dataset not found or empty.")
    st.stop()

if model is None:
    st.error(
        "Model not found. Run python main.py first."
    )
    st.stop()


FEATURES = [
    "X1 transaction date",
    "X2 house age",
    "X3 distance to the nearest MRT station",
    "X4 number of convenience stores",
    "X5 latitude",
    "X6 longitude"
]

TARGET = "Y house price of unit area"


def predict_property(
    transaction_date,
    house_age,
    distance,
    stores,
    latitude,
    longitude
):

    input_data = pd.DataFrame([{
        "X1 transaction date": transaction_date,
        "X2 house age": house_age,
        "X3 distance to the nearest MRT station": distance,
        "X4 number of convenience stores": stores,
        "X5 latitude": latitude,
        "X6 longitude": longitude
    }])

    prediction = model.predict(input_data)

    return float(prediction[0])


# ==================================================
# 10. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.title("🏠 EstateIQ Dashboard")

    st.write(
        "Taiwan Real Estate Price Prediction Platform"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Properties",
        len(df)
    )

    col2.metric(
        "Average Unit Price",
        f"{df[TARGET].mean():.2f}"
    )

    col3.metric(
        "Maximum Unit Price",
        f"{df[TARGET].max():.2f}"
    )

    col4.metric(
        "Minimum Unit Price",
        f"{df[TARGET].min():.2f}"
    )

    st.divider()

    st.subheader("Dataset Overview")

    st.dataframe(
        df.head(10),
        width="stretch"
    )

    st.subheader("Year-wise Property Records")

    year_counts = (
        df["Year"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(year_counts)

    st.info(
        "This dataset contains historical Taiwan real estate "
        "valuation records from 2012–2013. "
        "It does not represent all Taiwan properties "
        "or current market prices."
    )


# ==================================================
# 11. MY PROFILE
# ==================================================

elif page == "My Profile":

    st.title("👤 My Profile")

    st.write(
        f"**Username:** {st.session_state.username}"
    )

    st.write(
        f"**User ID:** {st.session_state.user_id}"
    )

    st.write("**Project:** EstateIQ")

    st.write(
        "**Platform:** Taiwan Real Estate Price Prediction"
    )

    st.success("Account Active")


# ==================================================
# 12. ALL PROPERTIES
# ==================================================

elif page == "All Properties":

    st.title("🏘️ All Properties")

    st.subheader("Filter Properties")

    col1, col2 = st.columns(2)

    with col1:

        min_price = st.number_input(
            "Minimum Unit Price",
            min_value=0.0,
            value=float(df[TARGET].min())
        )

    with col2:

        max_price = st.number_input(
            "Maximum Unit Price",
            min_value=0.0,
            value=float(df[TARGET].max())
        )

    filtered_df = df[
        (df[TARGET] >= min_price)
        & (df[TARGET] <= max_price)
    ]

    st.write(
        f"Found {len(filtered_df)} properties."
    )

    st.dataframe(
        filtered_df,
        width="stretch"
    )

    st.download_button(
        "Download Properties CSV",
        data=filtered_df.to_csv(index=False),
        file_name="taiwan_properties.csv",
        mime="text/csv"
    )


# ==================================================
# 13. PROPERTY MAP
# ==================================================

elif page == "Property Map":

    st.title("📍 Property Map")

    map_df = df[
        ["X5 latitude", "X6 longitude"]
    ].copy()

    map_df = map_df.rename(
        columns={
            "X5 latitude": "lat",
            "X6 longitude": "lon"
        }
    )

    st.map(map_df)

    st.subheader("Property Location Details")

    st.dataframe(
        df[
            [
                "No",
                "X5 latitude",
                "X6 longitude",
                TARGET
            ]
        ],
        width="stretch"
    )


# ==================================================
# 14. PRICE PREDICTION
# ==================================================

elif page == "Price Prediction":

    st.title("💰 Real Estate Price Prediction")

    st.write(
        "Enter property details to predict the unit price."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            transaction_date = st.number_input(
                "Transaction Date",
                min_value=2012.0,
                max_value=2014.0,
                value=2013.0,
                step=0.01
            )

            house_age = st.number_input(
                "House Age (Years)",
                min_value=0.0,
                max_value=100.0,
                value=10.0
            )

            distance = st.number_input(
                "Distance to MRT Station",
                min_value=0.0,
                value=1000.0
            )

        with col2:

            stores = st.number_input(
                "Convenience Stores",
                min_value=0,
                max_value=20,
                value=5
            )

            latitude = st.number_input(
                "Latitude",
                min_value=0.0,
                value=24.98,
                format="%.6f"
            )

            longitude = st.number_input(
                "Longitude",
                min_value=0.0,
                value=121.54,
                format="%.6f"
            )

        submitted = st.form_submit_button(
            "Predict Property Price",
            width="stretch"
        )

    if submitted:

        try:

            predicted_price = predict_property(
                transaction_date,
                house_age,
                distance,
                stores,
                latitude,
                longitude
            )

            st.session_state.latest_prediction = {
                "price": predicted_price,
                "transaction_date": transaction_date,
                "house_age": house_age,
                "distance": distance,
                "stores": stores,
                "latitude": latitude,
                "longitude": longitude
            }

            save_prediction(
                st.session_state.user_id,
                house_age,
                distance,
                stores,
                predicted_price
            )

            st.success(
                "Prediction completed successfully!"
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

    if st.session_state.latest_prediction:

        result = st.session_state.latest_prediction

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            "Predicted Unit Price",
            f"{result['price']:.2f}"
        )

        st.caption(
            "Price unit: 10,000 New Taiwan Dollars per Ping "
            "(approximately 3.306 square metres). "
            "This is a unit price, not the total property price."
        )

        if st.button("Generate PDF Report"):

            try:

                pdf_bytes = create_prediction_report(
                    st.session_state.username,
                    pd.Timestamp.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    result["house_age"],
                    result["distance"],
                    result["stores"],
                    result["latitude"],
                    result["longitude"],
                    result["price"]
                )

                st.download_button(
                    "Download Prediction Report",
                    data=pdf_bytes,
                    file_name="EstateIQ_Prediction_Report.pdf",
                    mime="application/pdf"
                )

            except Exception as e:
                st.error(f"PDF error: {e}")


# ==================================================
# 15. PROPERTY COMPARISON
# ==================================================

elif page == "Property Comparison":

    st.title("⚖️ Property Comparison")

    property_ids = df["No"].tolist()

    col1, col2 = st.columns(2)

    with col1:

        first_id = st.selectbox(
            "Select First Property",
            property_ids,
            key="first_property"
        )

    with col2:

        second_id = st.selectbox(
            "Select Second Property",
            property_ids,
            index=min(1, len(property_ids) - 1),
            key="second_property"
        )

    first = df[
        df["No"] == first_id
    ].iloc[0]

    second = df[
        df["No"] == second_id
    ].iloc[0]

    comparison = pd.DataFrame({
        "Feature": [
            "House Age",
            "Distance to MRT",
            "Convenience Stores",
            "Latitude",
            "Longitude",
            "Unit Price"
        ],
        "Property 1": [
            first["X2 house age"],
            first["X3 distance to the nearest MRT station"],
            first["X4 number of convenience stores"],
            first["X5 latitude"],
            first["X6 longitude"],
            first[TARGET]
        ],
        "Property 2": [
            second["X2 house age"],
            second["X3 distance to the nearest MRT station"],
            second["X4 number of convenience stores"],
            second["X5 latitude"],
            second["X6 longitude"],
            second[TARGET]
        ]
    })

    st.dataframe(
        comparison,
        width="stretch"
    )

    st.subheader("Price Comparison")

    price_comparison = pd.DataFrame({
        "Property": [
            f"Property {first_id}",
            f"Property {second_id}"
        ],
        "Unit Price": [
            first[TARGET],
            second[TARGET]
        ]
    })

    st.bar_chart(
        price_comparison,
        x="Property",
        y="Unit Price"
    )


# ==================================================
# 16. PROPERTY RECOMMENDATION
# ==================================================

elif page == "Property Recommendation":

    st.title("⭐ Property Recommendation")

    st.write(
        "Find properties according to your preferences."
    )

    max_budget = st.number_input(
        "Maximum Unit Price",
        min_value=0.0,
        value=float(df[TARGET].median())
    )

    max_age = st.slider(
        "Maximum House Age",
        min_value=0,
        max_value=100,
        value=30
    )

    max_distance = st.number_input(
        "Maximum Distance to MRT",
        min_value=0.0,
        value=3000.0
    )

    min_stores = st.number_input(
        "Minimum Convenience Stores",
        min_value=0,
        max_value=20,
        value=2
    )

    if st.button(
        "Find Recommended Properties",
        width="stretch"
    ):

        recommendations = df[
            (df[TARGET] <= max_budget)
            & (df["X2 house age"] <= max_age)
            & (
                df["X3 distance to the nearest MRT station"]
                <= max_distance
            )
            & (
                df["X4 number of convenience stores"]
                >= min_stores
            )
        ]

        recommendations = recommendations.sort_values(
            by=TARGET
        )

        st.success(
            f"{len(recommendations)} properties found."
        )

        st.dataframe(
            recommendations,
            width="stretch"
        )

        if not recommendations.empty:

            st.download_button(
                "Download Recommendations",
                data=recommendations.to_csv(index=False),
                file_name="recommended_properties.csv",
                mime="text/csv"
            )


# ==================================================
# 17. PREDICTION HISTORY
# ==================================================

elif page == "Prediction History":

    st.title("📜 Prediction History")

    try:

        history_df = get_predictions(
            st.session_state.user_id
        )

        if history_df is None:
            history_df = pd.DataFrame()

        elif not isinstance(history_df, pd.DataFrame):
            history_df = pd.DataFrame(history_df)

        if history_df.empty:

            st.info(
                "You have not made any predictions yet."
            )

        else:

            st.dataframe(
                history_df,
                width="stretch"
            )

            st.download_button(
                "Download Prediction History",
                data=history_df.to_csv(index=False),
                file_name="prediction_history.csv",
                mime="text/csv"
            )

    except Exception as e:

        st.error(
            f"History loading error: {e}"
        )


# ==================================================
# 18. ANALYTICS
# ==================================================

elif page == "Analytics":

    st.title("📊 Real Estate Analytics")

    # ----------------------------------------------
    # PRICE DISTRIBUTION
    # ----------------------------------------------

    st.subheader("Price Distribution")

    fig, ax = plt.subplots()

    ax.hist(
        df[TARGET],
        bins=20,
        edgecolor="black"
    )

    ax.set_xlabel(
        "Unit Price (10,000 TWD per Ping)"
    )

    ax.set_ylabel("Number of Properties")

    ax.set_title("Property Price Distribution")

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # ----------------------------------------------
    # HOUSE AGE ANALYSIS
    # ----------------------------------------------

    st.subheader("Average Price by House Age")

    age_df = df.copy()

    age_df["House Age Group"] = pd.cut(
        age_df["X2 house age"],
        bins=5,
        labels=[
            "Group 1",
            "Group 2",
            "Group 3",
            "Group 4",
            "Group 5"
        ]
    )

    age_summary = (
        age_df.groupby(
            "House Age Group",
            observed=False
        )[TARGET]
        .mean()
        .reset_index()
    )

    age_summary = age_summary.rename(
        columns={
            TARGET: "Average Unit Price"
        }
    )

    st.bar_chart(
        age_summary,
        x="House Age Group",
        y="Average Unit Price"
    )

    st.divider()

    # ----------------------------------------------
    # CONVENIENCE STORE ANALYSIS
    # ----------------------------------------------

    st.subheader("Convenience Stores vs Price")

    store_df = (
        df.groupby(
            "X4 number of convenience stores"
        )[TARGET]
        .mean()
        .reset_index()
    )

    store_df = store_df.rename(
        columns={
            "X4 number of convenience stores": "Stores",
            TARGET: "Average Unit Price"
        }
    )

    st.line_chart(
        store_df,
        x="Stores",
        y="Average Unit Price"
    )

    st.divider()

    # ----------------------------------------------
    # MRT DISTANCE ANALYSIS
    # ----------------------------------------------

    st.subheader("Distance to MRT vs Unit Price")

    fig, ax = plt.subplots()

    ax.scatter(
        df["X3 distance to the nearest MRT station"],
        df[TARGET]
    )

    ax.set_xlabel("Distance to MRT Station")

    ax.set_ylabel(
        "Unit Price (10,000 TWD per Ping)"
    )

    ax.set_title(
        "MRT Distance and Property Price"
    )

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # ----------------------------------------------
    # DATASET STATISTICS
    # ----------------------------------------------

    st.subheader("Dataset Statistics")

    st.dataframe(
        df.describe(),
        width="stretch"
    )


# ==================================================
# 19. MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.title("🤖 Model Performance")

    st.write(
        "Evaluation results of the trained machine learning models."
    )

    if not METRICS_PATH.exists():

        st.warning(
            "Model metrics file not found. "
            "Please run python main.py first."
        )

    else:

        try:

            with open(METRICS_PATH, "rb") as file:
                metrics_data = pickle.load(file)

            comparison = metrics_data["comparison"]

            best_model = metrics_data["best_model"]

            st.success(
                f"Best Model: {best_model}"
            )

            st.subheader("Model Comparison")

            st.dataframe(
                comparison,
                width="stretch"
            )

            st.divider()

            best_row = comparison[
                comparison["Model"] == best_model
            ]

            if not best_row.empty:

                best_row = best_row.iloc[0]

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "MAE",
                    f"{best_row['MAE']:.4f}"
                )

                col2.metric(
                    "MSE",
                    f"{best_row['MSE']:.4f}"
                )

                col3.metric(
                    "RMSE",
                    f"{best_row['RMSE']:.4f}"
                )

                col4.metric(
                    "R² Score",
                    f"{best_row['R2 Score']:.4f}"
                )

            st.divider()

            # --------------------------------------
            # MODEL ERROR IMPROVEMENT
            # --------------------------------------

            st.subheader("Model Error Comparison")

            model_names = comparison["Model"].tolist()

            if (
                "Linear Regression" in model_names
                and "Random Forest" in model_names
            ):

                linear = comparison[
                    comparison["Model"] == "Linear Regression"
                ].iloc[0]

                forest = comparison[
                    comparison["Model"] == "Random Forest"
                ].iloc[0]

                if linear["MAE"] != 0:

                    mae_change = (
                        (linear["MAE"] - forest["MAE"])
                        / linear["MAE"]
                    ) * 100

                    st.metric(
                        "Random Forest MAE Improvement",
                        f"{mae_change:.2f}%"
                    )

                if linear["RMSE"] != 0:

                    rmse_change = (
                        (linear["RMSE"] - forest["RMSE"])
                        / linear["RMSE"]
                    ) * 100

                    st.metric(
                        "Random Forest RMSE Improvement",
                        f"{rmse_change:.2f}%"
                    )

                st.caption(
                    "Positive improvement means Random Forest "
                    "has lower prediction error."
                )

            st.divider()

            # --------------------------------------
            # DATASET INFORMATION
            # --------------------------------------

            st.subheader("Dataset Training Information")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Records",
                metrics_data["dataset_records"]
            )

            col2.metric(
                "Training Records",
                metrics_data["training_records"]
            )

            col3.metric(
                "Testing Records",
                metrics_data["testing_records"]
            )

            st.divider()

            # --------------------------------------
            # ACTUAL VS PREDICTED
            # --------------------------------------

            st.subheader("Actual vs Predicted Values")

            X = df[FEATURES]

            y = df[TARGET]

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.20,
                random_state=42
            )

            y_pred = model.predict(X_test)

            actual_predicted = pd.DataFrame({
                "Actual Price": y_test.values,
                "Predicted Price": y_pred
            })

            actual_predicted["Difference"] = (
                actual_predicted["Actual Price"]
                - actual_predicted["Predicted Price"]
            )

            st.dataframe(
                actual_predicted.head(20),
                width="stretch"
            )

            st.download_button(
                "Download Actual vs Predicted CSV",
                data=actual_predicted.to_csv(index=False),
                file_name="actual_vs_predicted.csv",
                mime="text/csv"
            )

            st.divider()

            # --------------------------------------
            # MODEL SUMMARY
            # --------------------------------------

            st.subheader("Model Summary")

            st.write(
                f"Selected Model: **{best_model}**"
            )

            st.write(
                f"Input Features: **{len(FEATURES)}**"
            )

            st.write(
                "Train-Test Split: **80% / 20%**"
            )

            st.write(
                "Random State: **42**"
            )

            st.info(
                "The model uses transaction date, house age, "
                "MRT distance, convenience stores, latitude "
                "and longitude to estimate historical Taiwan "
                "real estate unit prices."
            )

        except Exception as e:

            st.error(
                f"Model performance error: {e}"
            )


# ==================================================
# 20. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;">
        <p>🏠 <b>EstateIQ</b></p>
        <p>Taiwan Real Estate Price Prediction System</p>
        <p>Machine Learning Based Real Estate Analysis</p>
    </div>
    """,
    unsafe_allow_html=True
)
