# ✈️ T-800 Personal Travel Chatbot (Streamlit + Puter.js + TravelPlanner)

A personal travel chatbot web application remade from `stramputer`, combining **Streamlit**, **Puter.js** (multi-model chat, vision image reading, speech-to-text), **`osunlp/TravelPlanner`** dataset integration, and an **XGBoost + Zero-Shot** anti-drift ML engine.

## Key Features
- **Expanded Left Streamlit Menus**: Travel Chatbot, ML Engine (XGBoost & Zero-Shot), Travel CSV & Media Hub, Account & Security, Latest Conversations history, and Quick Table Templates.
- **Terminator T-800 HUD Input Console**: Angular metallic visor dock with glowing crimson optical scanner, dynamic **Puter.js model selector**, **table format selector**, **photo/CSV/audio upload** (click, drag-and-drop, or paste), and **Voice Recognition** (Web Speech API + Puter `speech2txt` fallback).
- **XGBoost + Zero-Shot Anti-Drift Engine**: Trains on `osunlp/TravelPlanner` (bundled seed + live Hugging Face sync + custom `.csv` uploads), tracks Stratified K-Fold **Accuracy, Precision, Recall, and F1-Score**, and enforces Champion-Challenger drift protection so query accuracy does not degrade over time.
- **Puter.js Vision & Media Support**: Reads uploaded photos/images alongside `.csv` travel files and correlates media filenames to CSV rows.
- **Viewport-Locked PC Layout**: Fits cleanly to the PC screen with zero outer scrolling on the chatbot view — only the Q&A chat thread scrolls.
- **Light / Dark Mode Switch**: Instant toggle synced across both Streamlit and the Terminator Puter.js HUD.
- **Structured Table Output**: Automatic Markdown tables (Pros & Cons, Travel Sickness & How to Deal With It, Day-by-Day Itineraries, Budgets, Hotels, Transport, Dining) with one-click **Copy** and **Export CSV**.
- **User Accounts & Onboarding**: Login/Register with username & password, **first-time Puter.js login notification gate**, auto-resume of the **latest conversation**, **Log Out**, and **Delete Account**.
