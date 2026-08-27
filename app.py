import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Return-Risk Scorer", page_icon="📦", layout="wide")

# ---- Load model and feature columns ----
model = joblib.load("return_risk_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.title(" 📦 Order Return-Risk Scorer")
st.caption(
    "Predicts the probability an order gets returned/cancelled, "
    "explains *why*, and estimates the cost impact of acting on the score."
)

# ================= business cost assumptions =================
st.sidebar.header("Decision settings")
st.sidebar.write(
    "These assumptions turn the risk score into a recommended action, "
    "not just a probability."
)
avg_order_value = st.sidebar.number_input(
    "Cost of blocking a good order (₹)",
    min_value=0, value=300, step=50,
    help="Estimated margin lost when a legitimate order is stopped."
)
avg_return_cost = st.sidebar.number_input(
    "Cost of missing a risky return (₹)",
    min_value=0, value=250, step=50,
    help="Estimated reverse shipping, restocking, and refund-processing cost."
)
threshold = st.sidebar.slider(
    "Flag orders above this risk (%)", 0, 100, 50,
    help="Scores at or above this percentage are marked for review."
)

# ================= MAIN INPUT FORM =================
st.subheader("Enter order details")
st.caption("Use the order's expected delivery timing and payment information. All fields are required.")
col1, col2 = st.columns(2)

with col1:
    price = st.number_input("Item price (₹)", min_value=0.0, value=1500.0, step=50.0)
    freight_value = st.number_input("Shipping charge (₹)", min_value=0.0, value=150.0, step=10.0)
    delivery_delay_days = st.slider(
        "Expected delivery timing (days)",
        min_value=-30, max_value=60, value=-10
        , help="Negative values mean early delivery; positive values mean late delivery."
    )
    payment_installments = st.number_input(
        "Payment installments", min_value=0, max_value=24, value=1,
        help="Number of installments selected by the customer."
    )

with col2:
    payment_type = st.selectbox(
        "Payment method", ["credit_card", "boleto", "voucher", "debit_card", "unknown"],
        format_func=lambda x: {
            "credit_card": "Credit Card", "boleto": "Bank Transfer / UPI",
            "voucher": "Wallet / Voucher", "debit_card": "Debit Card", "unknown": "Unknown"
        }[x]
    )
    product_category = st.selectbox(
        "Product category",
        ["cama_mesa_banho", "beleza_saude", "esporte_lazer", "moveis_decoracao",
         "informatica_acessorios", "utilidades_domesticas", "relogios_presentes",
         "telefonia", "ferramentas_jardim", "automotivo", "brinquedos",
         "cool_stuff", "perfumaria", "bebes", "eletronicos", "other"],
        format_func=lambda x: {
            "cama_mesa_banho": "Home & Bedding", "beleza_saude": "Beauty & Health",
            "esporte_lazer": "Sports & Leisure", "moveis_decoracao": "Furniture & Decor",
            "informatica_acessorios": "Computer Accessories", "utilidades_domesticas": "Household Items",
            "relogios_presentes": "Watches & Gifts", "telefonia": "Mobile & Telecom",
            "ferramentas_jardim": "Garden Tools", "automotivo": "Automotive",
            "brinquedos": "Toys", "cool_stuff": "Lifestyle", "perfumaria": "Perfume",
            "bebes": "Baby Products", "eletronicos": "Electronics", "other": "Other"
        }[x]
    )
    state_display_map = {
        "Maharashtra": "SP", "Delhi": "RJ", "Uttar Pradesh": "MG", "Karnataka": "RS",
        "Tamil Nadu": "PR", "Gujarat": "SC", "West Bengal": "BA", "Rajasthan": "DF",
        "Telangana": "GO", "Kerala": "ES", "Punjab": "PE", "Haryana": "CE",
        "Bihar": "PA", "Madhya Pradesh": "MT", "Odisha": "MA", "Assam": "MS",
        "Jharkhand": "PB", "Chhattisgarh": "PI", "Uttarakhand": "RN", "Goa": "AL",
        "Himachal Pradesh": "SE", "Tripura": "TO", "Manipur": "RO",
        "Meghalaya": "AM", "Nagaland": "AC", "Mizoram": "AP", "Sikkim": "RR",
    }
    state_display_name = st.selectbox("Customer state", list(state_display_map.keys()))
    customer_state = state_display_map[state_display_name]

st.caption("The prediction uses the values above together with the trained return-risk model.")

item_missing = 1 if price == 0 and freight_value == 0 else 0

# ---- Build input row matching training format ----
input_dict = {
    "delivery_delay_days": delivery_delay_days,
    "price": price,
    "freight_value": freight_value,
    "payment_installments": payment_installments,
    "item_missing": item_missing,
}
for col in feature_columns:
    if col not in input_dict:
        input_dict[col] = 0

pt_col = f"payment_type_{payment_type}"
if pt_col in input_dict:
    input_dict[pt_col] = 1
cat_col = f"product_category_grouped_{product_category}"
if cat_col in input_dict:
    input_dict[cat_col] = 1
state_col = f"customer_state_{customer_state}"
if state_col in input_dict:
    input_dict[state_col] = 1

input_df = pd.DataFrame([input_dict])[feature_columns]

# Keep model feature names internal; use business-friendly names in the explanation.
feature_display_names = {
    "delivery_delay_days": "Delivery timing",
    "price": "Item price",
    "freight_value": "Shipping charge",
    "payment_installments": "Payment installments",
    "item_missing": "Missing item details",
}
for feature_name, display_name in state_display_map.items():
    feature_display_names[f"customer_state_{display_name}"] = f"Customer state: {feature_name}"
for payment_key, payment_label in {
    "credit_card": "Credit card",
    "boleto": "Bank transfer / UPI",
    "voucher": "Wallet / voucher",
    "debit_card": "Debit card",
    "unknown": "Unknown payment method",
}.items():
    feature_display_names[f"payment_type_{payment_key}"] = f"Payment: {payment_label}"
for category_key, category_label in {
    "cama_mesa_banho": "Home & bedding",
    "beleza_saude": "Beauty & health",
    "esporte_lazer": "Sports & leisure",
    "moveis_decoracao": "Furniture & decor",
    "informatica_acessorios": "Computer accessories",
    "utilidades_domesticas": "Household items",
    "relogios_presentes": "Watches & gifts",
    "telefonia": "Mobile & telecom",
    "ferramentas_jardim": "Garden tools",
    "automotivo": "Automotive",
    "brinquedos": "Toys",
    "cool_stuff": "Lifestyle",
    "perfumaria": "Perfume",
    "bebes": "Baby products",
    "eletronicos": "Electronics",
    "other": "Other",
}.items():
    feature_display_names[f"product_category_grouped_{category_key}"] = f"Category: {category_label}"

# ================= PREDICT =================
if st.button("Analyze This Order", type="primary", use_container_width=True):
    st.subheader("Review prediction")
    risk_prob = model.predict_proba(input_df)[0][1]
    risk_pct = round(risk_prob * 100, 1)
    flagged = risk_pct >= threshold

    # ---- Top row: score + recommendation + cost impact ----
    m1, m2, m3 = st.columns(3)
    m1.metric("Risk Score", f"{risk_pct}%")
    m2.metric("Decision", "🔴 Flag" if flagged else "🟢 Allow",
          help=f"Flags if risk ≥ your threshold of {threshold}%")

    expected_cost_if_allowed = risk_prob * avg_return_cost
    expected_cost_if_blocked = (1 - risk_prob) * avg_order_value
    better_action = "Flag it" if expected_cost_if_allowed > expected_cost_if_blocked else "Allow it"
    m3.metric("Lower-cost action", better_action,
              help="Compares expected cost of a missed return vs. wrongly blocking a good order")

    st.markdown("---")

    left, right = st.columns([1, 1])

    with left:
        st.markdown("#### Risk level")
        if risk_pct >= 60:
            st.error("High risk — consider extra verification, prepayment-only, or manual review.")
        elif risk_pct >= 30:
            st.warning("Medium risk — worth a closer look before shipping.")
        else:
            st.success("Low risk — order looks safe to fulfill normally.")
        st.progress(min(int(risk_pct), 100))

        st.markdown("#### Expected cost comparison")
        st.write(f"Expected loss if **allowed** and it *is* risky: ₹{expected_cost_if_allowed:,.0f}")
        st.write(f"Expected loss if **blocked** and it *wasn't* risky: ₹{expected_cost_if_blocked:,.0f}")
        st.caption(
            "This is the false-positive vs. false-negative tradeoff — flagging every order "
            "isn't free, since good customers get blocked too."
        )

    with right:
        st.markdown("#### Why this score?")
        st.caption("Red bars increase return risk. Green bars reduce it. Longer bars have more influence.")
        try:
            explainer = shap.TreeExplainer(model)
            raw_shap = explainer.shap_values(input_df)

            # Newer shap versions return an Explanation object; older
            # versions return a list (one array per class) or a plain
            # array. Normalize all of these down to a flat 1D array of
            # per-feature contributions for the positive ("risky") class.
            if hasattr(raw_shap, "values"):
                values = raw_shap.values  # Explanation object
            else:
                values = raw_shap

            values = np.array(values)

            if values.ndim == 3:
                # shape: (n_samples, n_features, n_classes) or (n_classes, n_samples, n_features)
                if values.shape[-1] == 2:
                    sv = values[0, :, 1]
                else:
                    sv = values[1][0]
            elif values.ndim == 2:
                sv = values[0]
            elif isinstance(raw_shap, list):
                sv = np.array(raw_shap[1])[0]
            else:
                sv = values.flatten()

            sv = np.array(sv).flatten()

            if sv.shape[0] != len(feature_columns):
                raise ValueError(
                    f"SHAP output has {sv.shape[0]} values but there are "
                    f"{len(feature_columns)} features — shape mismatch."
                )

            contrib = pd.Series(sv, index=feature_columns)
            top_contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)
            chart_labels = [
                feature_display_names.get(feature_name, feature_name.replace("_", " ").title())
                for feature_name in top_contrib.index
            ]

            fig, ax = plt.subplots(figsize=(6, 4.5))
            colors = ["#ff4b4b" if v > 0 else "#3dd56d" for v in top_contrib.values]
            ax.barh(chart_labels[::-1], top_contrib.values[::-1], color=colors[::-1])

            # Force readable text/axis colors regardless of light/dark theme
            text_color = "#e6e6e6"
            ax.set_xlabel("Effect on return risk (lower ← 0 → higher)", color=text_color, fontsize=10)
            ax.tick_params(axis="x", colors=text_color, labelsize=9)
            ax.tick_params(axis="y", colors=text_color, labelsize=9)
            for spine in ax.spines.values():
                spine.set_color(text_color)
            ax.axvline(0, color=text_color, linewidth=0.8)

            fig.patch.set_alpha(0)
            ax.set_facecolor("none")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
        except Exception as e:
            st.warning(f"SHAP explanation unavailable: {e}")

    st.markdown("---")
    with st.expander("See raw feature row sent to the model"):
        st.dataframe(input_df.T.rename(columns={0: "value"}))

else:
    st.info("Enter the order details above, then select **Calculate return risk** to see the score, explanation, and cost comparison.")