# TalentLens AI — AI Resume Screening System (VIBE CODE 1.0)

An AI-powered, human-in-the-loop Resume Screening System built for **VIBE CODE 1.0 (Theme 04: NLP • Python • PDF Parser • AI API)**.

## Live Public Deployment

### Option 1: GitHub Pages (Automated CI/CD)
- Pushes to `main` trigger [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml).
- **Public URL:** `https://trishittalukdar.github.io/VibeCodeNavaDhristi/`
- If deploying for the first time, ensure **Settings → Pages → Build and deployment → Source** is set to **GitHub Actions**.

### Option 2: Vercel (Full-Stack Static + Python FastAPI Serverless)
[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https://github.com/trishittalukdar/VibeCodeNavaDhristi)
- Import `trishittalukdar/VibeCodeNavaDhristi` in [Vercel](https://vercel.com/new).
- Vercel automatically serves `index.html` at `/` and routes `/api/health` and `/api/screen` to [`api/index.py`](api/index.py) via [`vercel.json`](vercel.json).
- Optionally add `GEMINI_API_KEY` in Vercel Project Settings → Environment Variables for cloud Gemini semantic screening (falls back automatically to Python TF-IDF if unset).

## Local Full-Stack Setup (PyMuPDF + Scikit-learn + Gemini API)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
Copy-Item .env.example .env
# Add GEMINI_API_KEY to .env (optional)
uvicorn backend.main:app --reload --port 8000
```

In a second terminal:
```powershell
python -m http.server 8080
```
Open `http://localhost:8080`.
