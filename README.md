# Tone Lab saved-results demo

This separate cloud demo reads the included ZIP. It does not run Ollama or make live predictions. The original local app is unchanged.

Run locally from this folder with `pip install -r requirements.txt` and `streamlit run app.py`.

To deploy, upload the contents of this folder to a GitHub repository. In Streamlit Community Cloud, connect GitHub, create an app, and select the repository, branch and `app.py`. If this folder is inside a larger repository, set the main file path to `cloud_demo/app.py`. Keep the ZIP and requirements file beside the app. Choose repository and app visibility appropriate for your intended audience.
