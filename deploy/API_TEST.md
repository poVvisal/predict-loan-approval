# Loan Approval FastAPI — Manual API Testing Guide

Ready-to-use manual testing guide for **Postman**, **Swagger UI**, **`curl`**, and **Windows PowerShell**.

Set your base URL once:
- **Local testing:** `http://127.0.0.1:8000`
- **AWS EC2 live testing:** `http://<YOUR_EC2_PUBLIC_IP>:8000`
- **Interactive Swagger UI:** `http://<YOUR_EC2_PUBLIC_IP>:8000/docs`

> All endpoints are public (no API key required) and serve the **50/50 balanced Stacking Meta-Classifier** (`loan_pipeline.joblib`, threshold `0.50`).

---

## One-Click Postman Import (All 34 Scenarios)

Ready-to-import Postman v2.1 files are located in `2submit/deploy/postman/`:

1. Open **Postman → Import** and drag in:
   - **`postman/loan_approval_fastapi.postman_collection.json`** *(34 requests with automated `pm.test` assertions across 5 folders: System/Docs, All 6 Decision × Confidence Band Outcomes, Edge Cases & Null Imputation, Batch 1–200, and 422/404/405 Error Scenarios)*
   - **`postman/local.postman_environment.json`** *(sets `{{base_url}}` = `http://127.0.0.1:8000`)*
   - **`postman/ec2.postman_environment.json`** *(sets `{{base_url}}` = `http://CHANGE_ME_EC2_PUBLIC_IP:8000` — update with your EC2 Public IPv4)*
2. Select the environment in the top-right dropdown (or edit the collection variable `base_url` directly) and click **Run collection** to execute all 34 scenarios automatically.

---

## Endpoint Summary

| Method | Path | Purpose | Expected Status |
|---|---|---|---|
| `GET` | `/health` | Service liveness & model-loaded check | `200 OK` |
| `GET` | `/model-info` | Model metadata, canonical feature order, held-out test metrics | `200 OK` |
| `POST` | `/predict` | Score a single loan application | `200 OK` (or `422` on invalid input) |
| `POST` | `/predict/batch` | Score 1–200 loan applications in one request | `200 OK` (or `422` on invalid input) |

---

## Input Field Rules (`POST /predict`)

| Field | Type | Valid Range / Values | Nullable? |
|---|---|---|---|
| `no_of_dependents` | integer | `0` – `20` | No |
| `education` | string | `"Graduate"` or `"Not Graduate"` | No |
| `self_employed` | string | `"Yes"` or `"No"` | No |
| `income_annum` | number | `> 0` | No |
| `loan_amount` | number | `> 0` | No |
| `loan_term` | integer | `1` – `40` (years) | No |
| `cibil_score` | integer | `300` – `900` | No |
| `residential_assets_value` | number | `>= 0` | Yes (imputed via median) |
| `commercial_assets_value` | number | `>= 0` | Yes (imputed via median) |
| `luxury_assets_value` | number | `>= 0` | Yes (imputed via median) |
| `bank_asset_value` | number | `>= 0` | Yes (imputed via median) |

---

## Test Cases (Postman & `curl`)

### Test 1 — Health Check (`GET /health`)

- **Postman:** Method `GET` → `http://<YOUR_EC2_PUBLIC_IP>:8000/health`
- **`curl`:**
  ```bash
  curl -s http://<YOUR_EC2_PUBLIC_IP>:8000/health
  ```
- **Expected Response (`200 OK`):**
  ```json
  {
    "status": "ok",
    "model_loaded": true,
    "model_name": "Meta-Classifier (Stacking: Decision Tree + Gradient Boosting + Random Forest -> LogReg)",
    "training_strategy": "random_undersampling_50_50"
  }
  ```

---

### Test 2 — Model Metadata & Metrics (`GET /model-info`)

- **Postman:** Method `GET` → `http://<YOUR_EC2_PUBLIC_IP>:8000/model-info`
- **`curl`:**
  ```bash
  curl -s http://<YOUR_EC2_PUBLIC_IP>:8000/model-info
  ```
- **Expected Response (`200 OK`):** Returns `decision_threshold: 0.5`, `feature_count: 11`, the 11-feature list, and held-out test metrics (`accuracy: 0.9813`, `precision: 0.9868`, `recall: 0.9831`, `f1: 0.9849`, `roc_auc: 0.9987`, `pr_auc: 0.9992`).

---

### Test 3 — Strong Approval Case (`POST /predict`) *(Screenshot for Report Section 10)*

- **Postman:** Method `POST` → `http://<YOUR_EC2_PUBLIC_IP>:8000/predict` → **Body → raw → JSON**:
  ```json
  {
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 9600000,
    "loan_amount": 29900000,
    "loan_term": 12,
    "cibil_score": 778,
    "residential_assets_value": 2400000,
    "commercial_assets_value": 17600000,
    "luxury_assets_value": 22700000,
    "bank_asset_value": 8000000
  }
  ```
- **`curl`:**
  ```bash
  curl -s -X POST http://<YOUR_EC2_PUBLIC_IP>:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"no_of_dependents":2,"education":"Graduate","self_employed":"No","income_annum":9600000,"loan_amount":29900000,"loan_term":12,"cibil_score":778,"residential_assets_value":2400000,"commercial_assets_value":17600000,"luxury_assets_value":22700000,"bank_asset_value":8000000}'
  ```
- **Expected Result (`200 OK`):**
  - `prediction`: `"Approved"`
  - `approval_probability`: `~0.9928`
  - `confidence_band`: `"High Confidence"`

---

### Test 4 — Clear Rejection Case (`POST /predict`) *(Screenshot for Report Section 10)*

Low CIBIL score (`420`) with a long repayment term (`14` years):

- **Postman JSON Body:**
  ```json
  {
    "no_of_dependents": 3,
    "education": "Not Graduate",
    "self_employed": "Yes",
    "income_annum": 4100000,
    "loan_amount": 16200000,
    "loan_term": 14,
    "cibil_score": 420,
    "residential_assets_value": 1200000,
    "commercial_assets_value": 500000,
    "luxury_assets_value": 4500000,
    "bank_asset_value": 900000
  }
  ```
- **Expected Result (`200 OK`):**
  - `prediction`: `"Rejected"`
  - `approval_probability`: `~0.0085`
  - `confidence_band`: `"High Confidence"`

---

### Test 5 — Partial Payload with Missing (`null`) Collateral Assets (`POST /predict`)

Verifies that the serialized pipeline's `SimpleImputer(strategy="median")` gracefully handles missing optional asset fields without crashing:

- **Postman JSON Body:**
  ```json
  {
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 9600000,
    "loan_amount": 29900000,
    "loan_term": 12,
    "cibil_score": 778,
    "residential_assets_value": 2400000,
    "commercial_assets_value": null,
    "luxury_assets_value": 22700000,
    "bank_asset_value": null
  }
  ```
- **Expected Result (`200 OK`):** Returns `"Approved"` (`~0.99`) with no server error.

---

### Test 6 — Batch Prediction (`POST /predict/batch`)

- **Postman:** Method `POST` → `http://<YOUR_EC2_PUBLIC_IP>:8000/predict/batch` → **Body → raw → JSON**:
  ```json
  {
    "applications": [
      {
        "no_of_dependents": 2,
        "education": "Graduate",
        "self_employed": "No",
        "income_annum": 9600000,
        "loan_amount": 29900000,
        "loan_term": 12,
        "cibil_score": 778,
        "residential_assets_value": 2400000,
        "commercial_assets_value": 17600000,
        "luxury_assets_value": 22700000,
        "bank_asset_value": 8000000
      },
      {
        "no_of_dependents": 3,
        "education": "Not Graduate",
        "self_employed": "Yes",
        "income_annum": 4100000,
        "loan_amount": 16200000,
        "loan_term": 14,
        "cibil_score": 420,
        "residential_assets_value": 1200000,
        "commercial_assets_value": 500000,
        "luxury_assets_value": 4500000,
        "bank_asset_value": 900000
      }
    ]
  }
  ```
- **Expected Result (`200 OK`):** `count: 2`, `approved_count: 1`, `rejected_count: 1`, with individual `results` entries.

---

### Test 7 — Validation Error Handling (`422 Unprocessable Entity`) *(Screenshot for Report Section 10)*

Demonstrates clean Pydantic input validation on invalid values (`cibil_score: 999` > 900, `education: "PhD"`, `loan_amount: -500`):

- **Postman:** Method `POST` → `http://<YOUR_EC2_PUBLIC_IP>:8000/predict` → **Body → raw → JSON**:
  ```json
  {
    "no_of_dependents": 1,
    "education": "PhD",
    "self_employed": "No",
    "income_annum": 5000000,
    "loan_amount": -500,
    "loan_term": 10,
    "cibil_score": 999
  }
  ```
- **Expected Result (`422 Unprocessable Entity`):** Structured JSON `detail` array listing the exact failing fields (`education`, `loan_amount`, `cibil_score`) and allowed ranges.

---

## Quick Windows PowerShell Test Snippet

```powershell
$BASE = "http://<YOUR_EC2_PUBLIC_IP>:8000"

Invoke-RestMethod "$BASE/health"

$body = @{
  no_of_dependents = 2
  education = "Graduate"
  self_employed = "No"
  income_annum = 9600000
  loan_amount = 29900000
  loan_term = 12
  cibil_score = 778
  residential_assets_value = 2400000
  commercial_assets_value = 17600000
  luxury_assets_value = 22700000
  bank_asset_value = 8000000
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "$BASE/predict" -ContentType "application/json" -Body $body
```

---

## Postman Screenshot Checklist (for Report Section 10)
- [ ] **Screenshot 1:** `POST /predict` — **Approved** case (Test 3) showing `200 OK`, JSON body, `prediction: "Approved"`, and `approval_probability`.
- [ ] **Screenshot 2:** `POST /predict` — **Rejected** case (Test 4) showing `200 OK`, `prediction: "Rejected"`, and low `approval_probability`.
- [ ] **Screenshot 3:** `POST /predict` — **Validation Error** case (Test 7) showing `422 Unprocessable Entity` and structured Pydantic error details.
- [ ] *(Optional bonus)* **Screenshot 4:** `POST /predict/batch` (Test 6) or `GET /health` (Test 1).
