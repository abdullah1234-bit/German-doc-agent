# Deploy the demo on Streamlit Community Cloud (free)

1. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click **Create app**.
2. Repository `abdullah1234-bit/German-doc-agent`, branch `main`, main file `app.py`.
3. **Advanced settings**: Python 3.12. Under **Secrets** paste:

   ```toml
   GEMINI_API_KEY = "your-key"
   DOKU_GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```

4. Deploy. The first start takes a few minutes: Streamlit installs Tesseract from `packages.txt` and the app downloads the multilingual search model (about 220 MB).

Notes:
- The key lives only in Streamlit's Secrets, never in the repository.
- The app limits each session to 4 documents of up to 6 pages and 20 questions, to protect the free API quota.
- Uploaded files stay in memory for the session only. The app tells visitors to use fictional documents, because the free Gemini tier may use inputs to improve Google's products.
