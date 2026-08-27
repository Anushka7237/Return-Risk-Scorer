# 📦 Return-Risk Scorer

Predicts the probability that an e-commerce order will be returned or cancelled, explains *why* using SHAP, and recommends the lower-cost action (allow vs. flag) based on configurable business costs.

---

## The problem

Merchants lose money on returns, cancellations, and reverse logistics. If we can flag high-risk orders *before* they ship, a merchant can act — request prepayment instead of cash-on-delivery, add manual verification, or simply accept the risk for a trusted customer.

This project builds a working return-risk detector, evaluated with precision/recall/ROC-AUC on a held-out test set, plus a cost-based framing that answers: *is it actually cheaper to flag this order, or let it through?*

---

## Dataset

[Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (public, Kaggle) — ~119k order records with pricing, payment, delivery, and review data.

This dataset doesn't have a direct "returned" label, so a proxy **risk label** was constructed:
```
risk = 1 if order_status in ['canceled', 'unavailable'] OR review_score <= 2
risk = 0 otherwise
```
This gave a ~17% positive class rate — a realistic, workable imbalance.

> Note: Indian merchant data with return/cancellation labels isn't publicly available, so this public dataset was used as a stand-in. The Streamlit app relabels the state dropdown to Indian states for demo purposes — the model treats states purely as categorical labels, so this is a cosmetic mapping with no effect on predictions.

The `datasets/` folder is not included in this repo (see `.gitignore`) — download it from the Kaggle link above and place it in a `datasets/` folder to re-run the notebook.

---

## Approach

1. **Merged** 6 of Olist's CSVs (orders, items, payments, reviews, products, customers) into one order-level table
2. **Engineered features**: delivery delay (actual vs. estimated), price, freight value, payment type/installments, grouped product category (top 15 + "other"), customer state, and a flag for orders with no fulfilled item
3. **Guarded against data leakage** — `order_status` and `review_score` were used to build the label, so they were excluded from features
4. **Trained and compared** Logistic Regression, Random Forest, and XGBoost
5. **Tuned** Random Forest with `RandomizedSearchCV` — found the defaults were already near-optimal
6. **Validated feature importance** to confirm the model wasn't just relying on the leakage-adjacent `item_missing` flag

---

## Results

| Model | ROC-AUC | Precision (risky) | Recall (risky) |
|---|---|---|---|
| Logistic Regression | 0.65 | 0.28 | 0.46 |
| **Random Forest** | **0.82** | **0.67** | **0.61** |
| XGBoost | 0.77 | — | — |

**Top features (Random Forest):** delivery delay (36.6%), price (24.2%), freight value (16.7%) — together accounting for ~78% of the model's decisions. Delivery delay dominating makes business sense: late or undelivered orders drive dissatisfaction and cancellations.

---

## The app

A Streamlit app where you enter order details and get:

- **A risk score** (0–100%)
- **A SHAP explanation** — which specific features pushed this order's score up or down
- **A cost-based recommendation** — given configurable ₹ costs for false positives (blocking a good order) vs. false negatives (missing a real return), which action is actually cheaper for this order
- **A threshold slider** — lets you decide what risk % counts as "flagged"

### Running it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app loads `return_risk_model.pkl` and `feature_columns.pkl`, both included in this repo — no retraining needed to try it.

---

## What broke

While building the Streamlit app, the risk probabilities came out correctly, but the SHAP explanation panel silently failed with a generic error. Digging in, newer versions of the `shap` library return an `Explanation` object instead of the plain array/list that older tutorials assume, and the array shape also varies depending on version. Fixed by explicitly checking for a `.values` attribute and normalizing all possible shapes down to one flat array before plotting.

Separately: `delivery_delay_days` initially had ~3,400 missing values (undelivered orders) that weren't caught until `.describe()` output showed a mismatched count against the full dataset — filled with a large sentinel value (999) since "never delivered" is itself a strong risk signal, not something to silently drop.

---

## Repo structure

```
├── prediction.ipynb        # data loading, feature engineering, model training & evaluation
├── app.py                  # Streamlit app
├── return_risk_model.pkl   # trained Random Forest model
├── feature_columns.pkl     # exact feature column order used at training time
├── requirements.txt
└── README.md
```

---
