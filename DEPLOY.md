# Deploy mini-swe-rag to Streamlit Cloud + use on your repos

## A. Push to your GitHub repo

```bash
cd mini-swe-rag
git init
git add .
git commit -m "mini-swe-rag agent + Fixing Portal UI"
git branch -M main
git remote add origin https://github.com/Gaurav-01-sys/swe001.git
git push -u origin main
```

If the repo already has commits, use:
```bash
git pull origin main --allow-unrelated-histories
git push -u origin main
```

**Never commit `.env`** (it is in `.gitignore`).

## B. Deploy on Streamlit Cloud

1. Go to https://share.streamlit.io (or streamlit.io/cloud)
2. New app → connect GitHub → select `Gaurav-01-sys/swe001`
3. Main file path: `streamlit_app.py`
4. Under **Secrets**, paste:

```toml
NVIDIA_API_KEY = "nvapi-YOUR-KEY"
MSWEA_MODEL_NAME = "mistralai/mistral-medium-3.5-128b"
MSWEA_PROVIDER = "nvidia"
NVIDIA_TIMEOUT = "300"
```

5. Deploy

## C. Open a folder / repo (like Cursor)

### Local Streamlit (`streamlit run streamlit_app.py`)
- Use **Open folder** in the UI: browse drives/folders, click a directory to select it as the repo.
- Or paste any absolute path (e.g. `C:\Users\You\my-project`).

### Streamlit Cloud
The cloud server cannot see your laptop disks. Use one of:
1. **Git URL** – paste a public (or token-accessible) repo URL; the app clones it into a workspace.
2. **Upload zip** – zip your project folder and upload; it is extracted as the workspace.

## D. Teammates
1. Open the Streamlit app URL you got from Cloud, **or** clone the repo and run locally.
2. Each person uses their own `NVIDIA_API_KEY` in Secrets (Cloud) or `.env` (local).
3. Point the workspace at their code via Open folder / Git URL / Zip.
