# NEAR SwarmGuard

A Python and Streamlit app that checks an AI agent's proposal against spending limits I can read and edit, before any transaction would be considered. Built for the NEAR hackathon.

It never connects to a wallet and never signs or sends a transaction.

## How it works

1. **Scout** reads NEAR network status from a public RPC endpoint and token prices from CoinPaprika.
2. **Analyst** sends those numbers to a model on NEAR AI Cloud and gets back a proposal in JSON, which is checked against a schema.
3. **Executor** applies the rules in `policy.json` in plain Python. If a swap passes, it asks NEAR Intents for a dry quote.

Each decision goes into `logs/audit.jsonl`. Every record stores the hash of the one before it, so edits can be detected.

## Spending policy

The included policy allows wNEAR and USDT, caps a proposal at 5 USD, requires a confidence of at least 0.7 and waits 60 seconds between actions.

## Run it

You need Python 3.11. In PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, activate with `source .venv/bin/activate`.

Without an API key the app starts in demo mode and uses saved sample data. Click **Run swarm**, then **Verify audit log**.

## Live mode

```powershell
$env:NEAR_AI_API_KEY = "your key"
$env:NEAR_INTENTS_ACCOUNT_ID = "your public account ID"   # only for quotes
$env:NEAR_INTENTS_API_KEY = "your partner key"            # optional
streamlit run app.py
```

Turn off demo mode and click **Run swarm**. A session allows five runs, at least 60 seconds apart.

## Limitation

A dry quote returns no deposit address, so the app cannot call the NEAR Intents `generate-intent` endpoint. The draft shown in the dashboard is a local preview. It is not an official intent and is not signed or submitted.

## Note

This code was written with AI assistance. MIT License.
