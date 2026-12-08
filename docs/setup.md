# SAFE-SORT Setup Guide (Windows)

Complete setup instructions for the **Frontend**, **Backend (MySQL / SQLite)**, and **Machine Learning Pipeline**.

## Prerequisites

- **Node.js** (v18 or newer) and **npm**
- **Python 3.10+** (verified on Python 3.14.7)
- **MySQL 8.0** running locally (or SQLite for zero-setup file database)

---

## 1. Backend Setup (`backend/`)

1. Navigate to the backend directory and verify the global Python installation:
   ```powershell
   cd "i:\Safe Sort Project\backend"
   python --version
   ```
2. Install GPU-enabled PyTorch (CUDA 13.2) and remaining Python dependencies into global Python:
   ```powershell
   python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
   python -m pip install -r requirements.txt
   ```
3. Configure environment variables in `backend/.env` (copy from `backend/.env.example`):
   - Set random `SECRET_KEY` and `JWT_SECRET_KEY`.
   - Set `DATABASE_URL`:
     - **MySQL 8.0:** `mysql+pymysql://root:URL_ENCODED_PASSWORD@127.0.0.1:3306/safe_sort` (encode `@` as `%40`).
     - **SQLite fallback:** `sqlite:///safe_sort.db`
4. Create the MySQL schema if using MySQL (`CREATE DATABASE IF NOT EXISTS safe_sort;`).
5. Provision the initial Administrator account securely (admins cannot register publicly):
   ```powershell
   python create_admin.py
   ```
6. Start the Flask API server:
   ```powershell
   python run.py
   ```
   The API listens on `http://127.0.0.1:5000`.

7. Run the automated test suite:
   ```powershell
   python -m pytest -v
   ```

---

## 2. Frontend Setup (`frontend/`)

1. Open a second PowerShell terminal and navigate to `frontend/`:
   ```powershell
   cd "i:\Safe Sort Project\frontend"
   ```
2. Ensure `frontend/.env` exists (`VITE_API_BASE_URL=http://localhost:5000/api`).
3. Install dependencies and start Vite:
   ```powershell
   npm install
   npm run dev
   ```
4. Open `http://localhost:5173` in your browser.
