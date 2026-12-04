# Deploying the two apps (free options)

## Option A - Streamlit Community Cloud (easiest)
1. Push this folder to a public GitHub repo.
2. https://share.streamlit.io -> *New app* -> pick the repo.
3. Main file: `credit-xai/app.py` (second app: `rag-eval/app_rag.py`). Each project has its own `requirements.txt`
   next to the app file; if the build can't find it, copy it to the repo root or check Streamlit's docs.
4. Both apps train / build in-memory on first load (a few seconds), so they need no secrets or data uploads.

## Option B - Hugging Face Spaces (Docker)
1. New Space -> SDK **Docker** -> upload the project folder (e.g. `credit-xai/`) as the Space root.
2. Add this header to the top of that project's `README.md`:
   ```
   ---
   title: Explainable Credit Decisions
   sdk: docker
   app_port: 7860
   ---
   ```
3. The included `Dockerfile` already listens on port 7860.

## Option C - run the container anywhere
```bash
docker build -t credit-xai credit-xai && docker run -p 7860:7860 credit-xai
```

## Before you share the link
- Put the live URL and a screenshot at the top of each README.
- Add the CI badge once the repo is on GitHub (`.github/workflows/ci.yml` runs the tests on every push).
