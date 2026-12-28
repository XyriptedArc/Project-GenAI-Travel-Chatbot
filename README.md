# ✈️ Personal Travel Planning Chatbot

A personal travel chatbot web application combining **Streamlit** & **Puter.js** (multi-model chat, vision image reading, etc)

## Key Features
- **Expanded Left Streamlit Menus**: Travel Chatbot, ML Engine (XGBoost & Zero-Shot), Travel CSV & Media Hub, Account & Security, Latest Conversations history, and Quick Table Templates.
- **Terminator T-800 HUD Input Console**: Angular metallic visor dock with glowing crimson optical scanner, dynamic **Puter.js model selector**, **table format selector**, **photo/CSV/audio upload** (click, drag-and-drop, or paste), and **Voice Recognition** (Web Speech API + Puter `speech2txt` fallback).
- **XGBoost + Zero-Shot Anti-Drift Engine**: Trains on `osunlp/TravelPlanner` (bundled seed + live Hugging Face sync + custom `.csv` uploads), tracks Stratified K-Fold **Accuracy, Precision, Recall, and F1-Score**, and enforces Champion-Challenger drift protection so query accuracy does not degrade over time.
- **Puter.js Vision & Media Support**: Reads uploaded photos/images alongside `.csv` travel files and correlates media filenames to CSV rows.
- **Viewport-Locked PC Layout**: Fits cleanly to the PC screen with zero outer scrolling on the chatbot view — only the Q&A chat thread scrolls.
- **Light / Dark Mode Switch**: Instant toggle synced across both Streamlit and the Terminator Puter.js HUD.
- **Structured Table Output**: Automatic Markdown tables (Pros & Cons, Travel Sickness & How to Deal With It, Day-by-Day Itineraries, Budgets, Hotels, Transport, Dining) with one-click **Copy** and **Export CSV**.
- **User Accounts & Onboarding**: Login/Register with username & password, **first-time Puter.js login notification gate**, auto-resume of the **latest conversation**, **Log Out**, and **Delete Account**.

```text
Project-GenAI-Travel-Chatbot/
├── app.py              # Streamlit entry point and UI
├── bridge_server.py    # Local HTTP bridge between Streamlit, Puter.js, and Python
├── database.py         # SQLite persistence: users, conversations, feedback
├── ml_engine.py        # XGBoost + zero-shot classifier and drift protection
├── puter.html          # Puter.js chat interface (Terminator HUD)
├── puter_gate.html     # First-time Puter.js login gate
├── style.css           # Styling
├── requirements.txt    # Dependencies files to be installed in order to run the program
└── requirements-nli-optional.txt
```

## Getting Started
 
### Prerequisites
 
- Python 3.10 or newer
- A Puter.js account (you will be prompted to sign in on first use)
 
### Installation

```bash
git clone https://github.com/<your-username>/Project-GenAI-Travel-Chatbot.git
cd Project-GenAI-Travel-Chatbot
 
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
 
pip install -r requirements.txt
```
 
### Optional: Hugging Face NLI zero-shot model
 
```bash
pip install -r requirements-nli-optional.txt
```
 
### Run
 
```bash
streamlit run app.py
```

## Usage
 
1. Register or log in from the **Account & Security** menu.
2. Complete the Puter.js sign-in process.
3. Ask travel questions in **Travel Chatbot**, or attach photos and CSV files.
4. Open **ML Engine** to view model metrics and retrain.
5. Use **Travel CSV & Media Hub** to manage uploaded datasets.

## Sources
 
- Datasets          : [TravelPlanner](https://huggingface.co/datasets/osunlp/TravelPlanner) by osunlp
- App Framework Tool: [Streamlit](https://streamlit.io/)
- API               : [Puter.js](https://developer.puter.com/)
