# Deploy AskAI to Streamlit Community Cloud

## Before deploying

1. Push the `main` branch to a GitHub repository.
2. Confirm that `requirements.txt` and `app.py` are in the repository root.
3. Keep your Groq API key out of GitHub. Do not put it in `.env.example`.

## Create the app

1. Sign in at [share.streamlit.io](https://share.streamlit.io).
2. Select **Create app**, then **Yup, I have an app**.
3. Choose owner `pradeepA51511`, repository `AI-CHATBOT`, branch `main`, and main file path `app.py`.
4. Open **Advanced settings**. Select Python **3.13** to match the tested environment.
5. In the **Secrets** box, paste this TOML line and put your Groq API key between the quotes:

   ```toml
   GROQ_API_KEY = ""
   ```

   `GROQ_MODEL` is optional. To override the default model, add a second line:

   ```toml
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```

6. Select **Save**, then **Deploy**.
7. Wait for the app to finish building. If it fails, check the app logs for dependency or Secrets configuration errors.
8. Open the deployed app and allow microphone access if you want to use voice input.

The Groq key is read from Streamlit Secrets in the deployed app. For local development, store it in `.env` instead.
