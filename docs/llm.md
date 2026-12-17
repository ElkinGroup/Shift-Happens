# Using a Language Model (Optional)

Shift Happens performs local candidate enumeration, shift prediction (CSP5, NMRNet, nmrshiftdb2), and spectral fitting offline with no API key. Two optional LLM modes extend this to unlisted side products and complex overlapping mixtures:

| Mode | How it works | Typical runtime and cost |
|---|---|---|
| **Quick analysis** | Single prompt reviewing extracted peak tables, candidate predictions, and rendered spectral plots; a second prompt can follow | about 2 to 3 minutes and 40 cents a sample |
| **Full analysis** | Iterative Python workspace (`run_python` + built-in spectral/chemical helpers) that inspects raw 1D/2D data, proposes unlisted structures, runs local shift predictions, and submits a verified report. No built-in cost or time cap (stop anytime). | about 11 to 21 minutes and US$5 to 6 a sample |
| **Copy & Paste** | Exports a self-contained prompt bundle you can paste into any web chat interface (no API key required) | Free |

## Setting Up an API Key

API access is billed separately from consumer chat subscriptions (e.g., Claude Pro/Max). For Anthropic (`sk-ant-...`):

1. Create an account at [platform.claude.com](https://platform.claude.com/) and add prepaid billing credits under **Billing**.
2. Create a key under **API keys**.
3. In Shift Happens, open **Set up the LLM** on the start screen (or **Copy and paste / API key** in an experiment), paste the key, and click **Save** (optionally **Test key**, free).

Keys are stored only in **Windows Credential Manager** or **macOS Keychain**.

## Supported Providers & Model Selection

Shift Happens also accepts keys from **OpenAI**, **Google Gemini**, **OpenRouter**, **xAI**, and **MIT Parley**, and from any other OpenAI-compatible service at an address you enter. In the setup dialog (**Set up the LLM** on the start screen, or **Key and what is sent…** in the **Consultation** menu), the **Models** card selects the model and reasoning effort used for Quick analysis, Full analysis, and follow-up questions.
