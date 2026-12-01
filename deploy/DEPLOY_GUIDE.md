# AWS Free Tier EC2 Deployment Guide (FastAPI Web App & API)

Self-contained deployment guide for the **Loan Approval Prediction** interactive web app and 4-model committee API (`model/loan_pipeline.joblib` plus the 3 base tree pipelines) using **FastAPI + Uvicorn + systemd** on a single AWS Free Tier EC2 instance. Everything runs from `deploy/` with zero dependency on Docker, PostgreSQL, or Nginx.

---

## 0. AWS Free Tier Limitations & Zero-Bill Guardrails

Know these exact AWS limits before launching so your student/project account stays at **$0.00**:

| Resource | Free Tier Allowance | Key Trap / Guardrail |
|---|---|---|
| **EC2 Compute** | **750 hours / month** of 1 eligible micro instance (`t2.micro` or `t3.micro`) for 12 months *(or deducted from $100–$200 Free Plan credits on newer accounts)* | Running **1** instance 24/7 uses ~744 hrs/mo (free). Running **2** concurrent instances burns 750 hrs in ~15 days! |
| **Instance RAM & CPU** | **1 GiB RAM**, 1–2 vCPUs (burstable) | Our FastAPI + scikit-learn stack uses **~250 MB RAM** with `--workers 1`. `deploy.sh` also adds a **1 GB swapfile** so `pip install` never hits OOM. |
| **T3 Unlimited Trap** | `t3.micro` defaults to **Unlimited** CPU credit mode | If CPU credits run out in Unlimited mode, AWS bills surplus vCPU-hours. **Switch Credit Specification → `Standard`** during launch! |
| **EBS Root Volume** | **30 GB / month** total (`gp3` / `gp2`) | Keep root disk at **8–12 GB `gp3`** (default IOPS 3,000, throughput 125 MB/s) and verify **Delete on termination = Yes**. |
| **Public IPv4 Address** | **750 hours / month** for **1** EC2 public IPv4 (free on 12-month Free Tier; $0.005/hr ≈ $3.60/mo otherwise) | Use the **auto-assigned Public IPv4**. **Never** allocate an idle Elastic IP, public RDS database, or Load Balancer. |
| **Data Transfer Out** | **100 GB / month** to the internet | JSON API responses are < 1 KB each — effectively unlimited for testing and grading. |

> **Recommended Safety Step (1 minute):** In the AWS Console, open **Billing and Cost Management → Budgets → Create budget → Zero spend budget** (alerts you by email if forecasted spend exceeds `$0.01`).

---

## 1. Create the EC2 Instance *(Report Section 8 Proof)*

1. Open **AWS Console → EC2 → Launch instance**.
2. **Name:** `loan-approval-fastapi`
3. **Application and OS Images (AMI):**
   - Select **Ubuntu** → **Ubuntu Server 24.04 LTS (HVM), SSD Volume Type** (`64-bit x86`, *Free tier eligible*).
4. **Instance type:**
   - Select **`t2.micro`** (or **`t3.micro`** if `t2.micro` is not Free-tier eligible in your region, e.g., newer regions).
   - *If using `t3.micro`:* Scroll down to **Advanced details → Credit specification** and change `Unlimited` → **`Standard`**.
5. **Key pair (login):**
   - Click **Create new key pair** → Name: `loan-api-key`, Type: `RSA`, Format: `.pem` → Download and save it (e.g., `C:\Users\<you>\Downloads\loan-api-key.pem`).
6. **Network settings (Security Group):**
   - Check **Allow SSH traffic from** → select **My IP** (port `22`).
   - Click **Edit** → **Add security group rule**:
     - **Type:** `Custom TCP`
     - **Port range:** `8000`
     - **Source type:** `Anywhere (0.0.0.0/0)` *(needed so Postman / professor / browser can reach FastAPI)*
     - **Description:** `FastAPI loan prediction service`
   - Ensure **Auto-assign public IP** is **Enable**.
7. **Configure storage:**
   - Leave at **8 GiB `gp3`** (or set to **12 GiB `gp3`** max — well under the 30 GB Free Tier cap).
   - Click **Advanced** and verify **Delete on termination = Yes**.
8. Click **Launch instance**, wait ~30 seconds until **Instance state = Running**, and copy your **Public IPv4 address**.

> **Screenshots to capture for Report Section 8 (`Create EC2 instance`):**
> 1. EC2 Instance summary showing `Running`, `t2.micro`/`t3.micro`, and Public IPv4 address.
> 2. Security Group Inbound rules showing ports `22` and `8000`.
> 3. Terminal SSH login banner (`ubuntu@ip-...:~$`).

---

## 2. Connect to EC2 via SSH

### From Windows PowerShell

First lock down `.pem` permissions once (required by OpenSSH on Windows), then connect:

```powershell
$KEY = "$env:USERPROFILE\Downloads\loan-api-key.pem"
icacls $KEY /inheritance:r
icacls $KEY /grant:r "$($env:USERNAME):R"

ssh -i $KEY ubuntu@<YOUR_EC2_PUBLIC_IP>
```

### From macOS / Linux / Git Bash

```bash
chmod 400 ~/Downloads/loan-api-key.pem
ssh -i ~/Downloads/loan-api-key.pem ubuntu@<YOUR_EC2_PUBLIC_IP>
```

---

## 3. Deploy Web App & FastAPI on EC2 (`setup.sh` or `deploy/deploy.sh`) *(Report Section 9 Proof)*

Make sure your latest changes are pushed to `https://github.com/poVvisal/predict-loan-approval` first.

Then on the EC2 instance, run the one-liner bootstrap (or `bash setup.sh` inside an existing clone):

```bash
# Option A: one-liner on a brand-new Ubuntu/Debian EC2 VM
curl -fsSL https://raw.githubusercontent.com/poVvisal/predict-loan-approval/main/setup.sh | bash

# Option B: from an existing clone
git clone https://github.com/poVvisal/predict-loan-approval.git
cd predict-loan-approval
bash setup.sh
```

### What `setup.sh` and `deploy/deploy.sh` do automatically:
1. Locates `model/loan_pipeline.joblib` (and the 3 optional base tree pipelines + `feature_order.json`, `metrics.json`, `model_comparison.csv`) and verifies `deploy/static/index.html`.
2. Ensures Python `3.11` to `3.13` (auto-provisioning Python `3.12` via `uv` if needed) and creates a **1 GB swapfile** if your Free Tier instance has `< 1.5 GB` RAM (prevents pip OOM).
3. Installs `python3-venv` and `curl` if missing, and opens port `8000/tcp` in `ufw` if active.
4. Creates `deploy/.venv` and installs exact pinned packages (`scikit-learn==1.6.1`, `pandas==2.2.3`, `numpy==2.4.6`, `scipy==1.16.3`, `joblib==1.6.0`, `fastapi`, `uvicorn`) using `--no-cache-dir` to conserve EBS disk space.
5. Registers and starts **`loan-api.service`** via `systemd` (`uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1`) so it runs in the background after you close SSH and restarts automatically on reboot.
6. Probes `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/` (Web UI) and prints your live Public IP URLs.

### Updating After Code/Model Changes

Whenever you push updates to GitHub, redeploy in 1 command on EC2:

```bash
bash ~/predict-loan-approval/setup.sh
```

### Useful Service & Monitoring Commands

```bash
# Check service status (great screenshot for Report Section 9!)
sudo systemctl status loan-api --no-pager

# Stream live API logs
sudo journalctl -u loan-api -f

# Check Free Tier RAM & swap footprint (~260 MB used across all 4 models)
free -h

# Restart or stop the service
sudo systemctl restart loan-api
sudo systemctl stop loan-api
```

> **Screenshots to capture for Report Section 9 (`Deploy Model on EC2`):**
> 1. End of `setup.sh` / `./deploy.sh` output showing `Deployment complete!` and `{"status":"ok","model_loaded":true,...}`.
> 2. `sudo systemctl status loan-api --no-pager` showing `active (running)`.
> 3. Browser open to `http://<YOUR_EC2_PUBLIC_IP>:8000/` (Live Editorial Web App) and `http://<YOUR_EC2_PUBLIC_IP>:8000/docs` (FastAPI Swagger UI).

---

## 4. Test the Live API *(Report Section 10 Proof)*

Proceed to **`API_TEST.md`** for ready-to-paste **Postman**, **`curl`**, **PowerShell**, and **Swagger UI** test payloads (Approved, Rejected, Borderline, Null-Asset Imputation, Batch, and 422 Validation Error handling).

---

## 5. Clean Up After Grading (Avoid Ongoing Charges)

- **Temporarily pause (keeps files, stops compute hours):** EC2 Console → select instance → **Instance state → Stop instance**. *(Note: EBS root volume still counts toward your 30 GB Free Tier limit, which stays $0 for a single 8–12 GB disk; note that stopping & starting assigns a new Public IPv4.)*
- **Permanent teardown ($0 guaranteed):** EC2 Console → select instance → **Instance state → Terminate instance**. Verify **Volumes** shows 0 leftover EBS volumes and **Elastic IPs** shows 0 allocated IPs.
