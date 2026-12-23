# Shift Happens

Automatic structure elucidation of crude reaction mixtures from unprocessed 1D/2D NMR spectra and LC–MS runs.

Drop in your raw spectra and reaction scheme. Shift Happens enumerates plausible species (starting materials, products, side products, reagents, solvents), predicts their shifts locally, matches them against your spectra, reports relative molar ratios, and recommends a follow-up experiment when candidates overlap. It runs locally on Windows and macOS; none of your data leaves your computer unless you choose to use an LLM or switch on the PubChem lookup (an installed kit also checks GitHub for a newer version once a day).

## Download & Install

No administrator rights are required. The installer downloads Python, packages, and local shift-prediction models (~1.3 GB) into your user folder, verifies SHA-256 checksums, and opens the app.

### macOS (Apple silicon 14+ or Intel 13.3+)

Install from Terminal. Open Terminal (`Cmd+Space`, type `Terminal`, press Return), paste this line, and press Return:

```bash
curl -fsSL https://github.com/ElkinGroup/Shift-Happens/releases/latest/download/install-macos.sh | bash
```

Leave the Terminal window open until it says Shift Happens is installed. The app then opens by itself and is in `~/Applications`.

### Windows 10 / 11 (64-bit)

1. Download `ShiftHappens-windows-kit.zip` (~54 MB) from the [latest release](../../releases/latest).
2. Unzip the kit and open **Install Shift Happens**.
3. Because the installer is unsigned, confirm the one-time Windows prompt: **More info** → **Run anyway**.

*Or from PowerShell (no prompt; verifies SHA-256):* `irm https://github.com/ElkinGroup/Shift-Happens/releases/latest/download/install-windows.ps1 | iex`

Step-by-step clicks, and the `ShiftHappens-macos-kit.zip` download as an alternative on a Mac: [Install guide](docs/install.md).

## First Steps

1. On the start screen, click **Mitsunobu example (1D + 2D NMR)** or **Photoredox example (NMR + LC-MS)** to explore a completed analysis.
2. For your own reaction, drop raw NMR/LC–MS files and a reaction scheme onto the start screen ([supported file formats](docs/file-formats.md)).
3. Click **Quick analysis** to run local shift prediction, peak matching, and quantification ([how it works & verdict definitions](docs/how-it-works.md)).

## Using a Language Model (Optional)

Local analysis requires no API key and sends none of your data off your machine. To identify unlisted side products or inspect complex mixtures in depth, you can optionally connect an API key (Anthropic, OpenAI, Gemini, OpenRouter, or MIT Parley) or use the free **copy-and-paste** chat route:

- **Quick analysis:** one prompt reviewing extracted peak tables and plots (about 40 cents and 2 to 3 minutes a sample).
- **Full analysis:** iterative Python workspace exploring raw spectra and writing a verified report (about US$5 to 6 and 11 to 21 minutes a sample; no built-in cost or time cap; stop anytime).

Setup instructions, billing notes, and model selection: [LLM setup guide](docs/llm.md).

## What Leaves Your Computer

- **Local mode:** None of your data leaves your computer (zero telemetry).
- **Optional LLM modes:** The reaction scheme with its conditions and your notes, the listed structures with their names, and the peak tables are sent to the provider you chose; Full analysis also sends what the model's code prints and plots from the spectra, and in a batch the other reactions' names. Spectra files and file paths stay on your computer. In the chat pane, **Search the web** is ticked by default and sends the model's search words to the provider's search service. A picture (a photo or screenshot) of a scheme or spectrum is read by sending it to the provider. The setup screen and the Full analysis dialog say what is sent before the first call. API keys are stored only in Windows Credential Manager or macOS Keychain.
- **PubChem lookup (off by default):** When switched on in **About**, or by the one-time question the app asks after the first analysis, the InChIKey of each listed compound is sent to PubChem to ask whether the compound is known.
- **Updates:** An installed kit asks public GitHub Releases once a day for a newer version; the check can be switched off in **About**.

## Benchmarks, Data & Development

- **Benchmarks & paper reproduction:** [ElkinGroup/Shift-Happens-Benchmarks](https://github.com/ElkinGroup/Shift-Happens-Benchmarks)
- **Running from source, headless CLI & tests:** [Developer guide](docs/develop.md)

## Citing, License & Support

- **Cite:** See [`CITATION.cff`](CITATION.cff). This release is archived at [doi:10.5281/zenodo.25333088](https://doi.org/10.5281/zenodo.25333088), and the data of the paper at [doi:10.5281/zenodo.25333041](https://doi.org/10.5281/zenodo.25333041). The manuscript citation will be added upon publication.
- **License:** MIT License ([`LICENSE`](LICENSE)). The standalone `nmrshiftdb2` Java bridge (`scripts/ShiftdbBridge.java`) runs as a separate subprocess under AGPL-3.0-or-later ([`packaging/licenses/ShiftdbBridge-NOTICE.txt`](packaging/licenses/ShiftdbBridge-NOTICE.txt)); third-party model and library licenses are listed in [`packaging/licenses/INVENTORY.md`](packaging/licenses/INVENTORY.md).
- **Issues & feedback:** Open an issue on [GitHub Issues](../../issues).
