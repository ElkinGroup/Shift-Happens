# How Shift Happens Works

1. **Candidate Enumeration:** From the drawn starting materials, reagents, solvents, and optional expected products, Shift Happens generates plausible products and side products using reaction-class templates.
2. **Local Shift Prediction:** Shifts are predicted offline using CSP5 (solvent-conditioned 1H/13C), NMRNet (boron-containing species), and nmrshiftdb2 HOSE-code lookup (via a separate AGPL-3.0 Java subprocess).
3. **1D/2D Conditioning & Fitting:** Raw FIDs are phased, referenced, baseline-corrected, and decomposed into multiplets and 2D spin systems (`COSY`, edited `HSQC`, `HMBC`, `ROESY`). Joint mixture fitting estimates relative molar ratios.
4. **Optional LLM Review (Quick or Full Analysis):** When unassigned peaks remain or candidates overlap, the LLM inspects the extracted tables/plots (Quick) or queries raw spectra and submits new unlisted candidates to local CSP5 prediction (Full Analysis).
5. **Next-Experiment Recommendation:** When candidates remain ambiguous, Shift Happens recommends a targeted 2D experiment or solvent switch predicted to separate their overlapping signals.

## Verdict Definitions

| Verdict | Meaning |
|---|---|
| **Found** | Diagnostic signals match measured 1D/2D peaks uniquely (not explained by another listed compound), with consistent relative areas. |
| **Likely** | Strong multi-signal or LLM-corroborated support where minor overlap or shift-prediction uncertainty remains. |
| **Possibly** | Partial evidence (e.g., single-channel match, shared/overlapping signals with look-alikes, or LC–MS mass match only). |
| **Not found** | Diagnostic predicted signals are absent from the measured spectra. |
| **Not checked** | No shift prediction or no compatible spectrum is available to test the compound. |
