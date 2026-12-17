# Shift Happens: license inventory

This file lists what the Shift Happens install kits carry and what their install scripts fetch, the license of each
part, and what that license asks of whoever passes it on. It travels in each kit's `licenses` folder, next to the
license texts it names, and the install puts that folder beside the installed program.

- **The two routes:** the Windows kit (`ShiftHappens-<version>-windows-kit.zip`, `install.ps1`) and the Mac kit
  (`ShiftHappens-<version>-macos-kit.zip`, `install.sh`, with an Apple-silicon and an Intel route). Since 2026-11-22
  they are the only routes; no installer or frozen program is built.
- **Read from:** `main` on 2026-11-22: the kit builders (`packaging/windows/make_kit.py`, `packaging/macos/make_kit.py`),
  the install scripts, the hashed package lists and the predictor setup scripts. The license facts of the packages
  come from the frozen Windows program of 3722629 (the same versions) and, for the Intel route, from conda-forge's
  package records. Nothing here is legal advice. Where a license was not confirmed from a license file or the
  publisher's own page, the row says so.
- **The app's own license** is MIT (`LICENSE` at the top of the repository and in the wheel, `LICENSE.txt` in a
  kit's `licenses` folder; copyright Massachusetts Institute of Technology); `ShiftdbBridge.java` and the classes
  compiled from it are AGPL-3.0-or-later (`ShiftdbBridge-NOTICE.txt`, `AGPL-3.0.txt`), and the `nmrshiftdb2`-derived shift tables
  (`fluorine_ranges.json`, `fluorine_shifts.json`, `reported_shifts.zip`) contain information from nmrshiftdb2
  (`https://nmrshiftdb.nmr.uni-koeln.de`) made available under the `nmrshiftdb2` Database License
  (`nmrshiftdb2-Database-License.txt`).

**What changed with the kits.** A kit passes on only the project's own files, the data tables made for it, the
Ketcher editor and, in the Mac kit, the rainbow-api reader (section 1 and 2). Everything else (Python, the packages,
Qt, PyTorch, the predictors, their models and Java) is downloaded by the install script on the user's computer from
its publisher, checked against a SHA-256 pinned in the kit (section 3). The project does not convey those copies, so
the notice and source duties that come with conveying them do not fall on it; each copy arrives with the license
files its publisher ships. Two terms still bind the app whoever downloads (section 4).

**How to read the obligations.** "Keep notice" means the copyright notice and license text must travel with every
copy. Rows marked **LIMITS THE APP** contain a term that restricts how the app itself may be licensed or distributed;
section 4 collects them. SPDX is the standard short name for a license (spdx.org/licenses); "LicenseRef" marks a
license that has no SPDX name.

## 1. In both kits: the project's own work

| Component | Version | What it is | Where in the kit | License | What passing it on requires |
|---|---|---|---|---|---|
| Shift Happens application code (Python package `reactionnmr`, distribution `reactionnmr-bridge`) | 1.0.0 | the whole program: import, analysis, window, report | `reactionnmr_bridge-<version>-py3-none-any.whl` | MIT (`LICENSE`); its metadata has License-Expression: MIT | Bounded by section 4 |
| nmrshiftdb2 bridge, as source and compiled (`ShiftdbBridge.java`, and its two classes as Java 8 compiles them in the Windows kit and Java 17 in the Mac kit) | as built | a small Java program that calls the nmrshiftdb2 predictor's `PredictionTool.predict()` and CDK classes; the install checks the classes against SHA-256 values pinned in `setup_shiftdb.py`, copies them beside the predictor with their source, and runs them in one Java process with the predictor | `ShiftdbBridge.java`, `bridge/java8/` or `bridge/java17/` | AGPL-3.0-or-later (`ShiftdbBridge-NOTICE.txt`) | **LIMITS THE APP.** The kit carries no predictor code; the bridge and the AGPL-3.0 predictor are combined only on the user's computer, and the bridge's source and classes are distributed together under AGPL-3.0-or-later |
| Install and setup scripts (`install.ps1` and `Install Shift Happens.exe`, built from `Setup.cs`, or `install.sh` with the Mac installer app's `window.js` and Info.plist; `setup_csp5.py`, `setup_nmrnet.py`, `setup_shiftdb.py`), the hashed package lists | as built | fetch, check and install the parts of section 3 | kit folder | none declared (app's own) | As for the app |
| Logo and icons | as built | window, launcher and kit icon | in the wheel and `ShiftHappens.ico` / `.icns` | none declared; drawn for the app by its author | As for the app |
| User guide and START-HERE | as built | how to install and use the app | `START-HERE.html`, `user-guide/`, and in the wheel | none declared (app's own) | As for the app |
| Preloaded example datasets (`mitsunobu.rnmr.zip`, `photoredox.rnmr.zip`) | 1.0.0 | unpurified Mitsunobu coupling in THF (1D/2D NMR + reference tubes) and photoredox coupling well (1D/2D NMR + LC-MS) | in the wheel, `reactionnmr/data/` | MIT (`LICENSE`) | Project's own example datasets from the paper |
| Tables written by hand for the app | as built | name abbreviations (HATU, LDA ...) in the structure search; which impurity proton sits on which carbon | in the wheel, `name_search.py` and `common_impurities.json` | MIT (`LICENSE`) | As for the app |

## 2. In both kits: third-party work the project passes on

| Component | Version | What it is | Where in the kit | License | What passing it on requires |
|---|---|---|---|---|---|
| Lowe, Chemical reactions from US patents (1976-Sep2016), as `compound_lookup.zip` | figshare 10.6084/m9.figshare.5104873 | reagent by-product table; 91,378 compounds of the signal-group lookup | in the wheel, `reactionnmr/data/` | CC0-1.0 (as recorded in the app; the figshare page refused automated reading on 2026-11-22) | None; citation is customary (done in the app) |
| Wikidata | fetched 2026-11-22 | names, synonyms and CAS numbers in `named_compounds.zip` | in the wheel, `reactionnmr/data/` | CC0-1.0 | None; sources listed in `licenses/named-compounds-SOURCES.txt` |
| EPA DSSTox (CompTox Chemicals Dashboard) | release of 2025-12-09 | checks CAS numbers in `named_compounds.zip` and adds reagents | as above | CC0-1.0 per `named-compounds-SOURCES.txt`; a US federal government work | None |
| ¹⁹F shift tables from nmrshiftdb2 (`fluorine_ranges.json`, `fluorine_shifts.json`) | made 2026-11-21 | ranges, medians and counts of ¹⁹F environments (2,085 in the ranges table, 4,388 in the shifts table) from 926 assigned structures; no structures | in the wheel, `reactionnmr/data/` | nmrshiftdb2 Database License (derived from ODbL 1.0; LicenseRef) | **LIMITS THE APP.** If these tables are a Derivative Database: share-alike (license 4.4) and an offer of the tables or the method that made them (4.7). If they are a Produced Work: a notice naming nmrshiftdb2 (4.3). Either way, section 4.5 applies if the app relies on them |
| Measured shifts from nmrshiftdb2 (`reported_shifts.zip`, made by `scripts/build_reported_shifts.py`) | made 2026-12-01 | measured ¹H and ¹³C spectra of 41,801 compounds, with their InChIKeys and solvents (calculated spectra left out); given to Claude for a listed compound nmrshiftdb2 holds | in the wheel, `reactionnmr/data/` | nmrshiftdb2 Database License (derived from ODbL 1.0; LicenseRef) | **LIMITS THE APP.** A substantial extract, so a Derivative Database: share-alike (license 4.4), an offer of the table or the script that made it (4.7), and a notice naming nmrshiftdb2 (4.3) |
| Trace-impurity shifts (Fulmer et al., Organometallics 2010, 29, 2176) | as `common_impurities.json` | shifts of solvents and common impurities | in the wheel | published measured values, cited; no license stated | None stated; cited in the app |
| Ketcher (EPAM Systems), standalone build | 3.21.0 | the Draw tab of "Add a structure" | in the wheel, `reactionnmr/ui/workbench/ketcher/` (12 of the release zip's 32 files, unchanged; `SOURCE.txt` lists those left out) | Apache-2.0 | Keep LICENSE and NOTICE (done); state changes (`SOURCE.txt`: files left out, none changed). Its NOTICE names the licenses of the parts it includes (FreeBSD Documentation, MIT, X11, AFL-3.0, Apache-1.0, Apache-2.0, BSD-2/3-Clause, ISC, LGPL-2.1, MPL-1.0, Unlicense, public domain); the kit passes them on as EPAM ships them |
| Parts inside Ketcher's scripts | as built by EPAM | Indigo toolkit compiled to WebAssembly, Miew 3D viewer 0.11.1, three.js, React, lodash, SheetJS crc32 | `ketcher/static/js/` | Indigo and Miew: EPAM projects, license not confirmed from the files; three.js, React, lodash: MIT (per the `*.LICENSE.txt` files) | Keep the `*.LICENSE.txt` files (done) |
| rainbow-api, Python files only (Mac kit) | 1.5.5 | reads Agilent LC-MS files; Intel Macs have no rainbow wheel, so the kit carries a pure-Python one built from the tested installation (its compiled accelerators left out, which rainbow reads files without) | `rainbow_api-1.5.5-py3-none-any.whl` | LGPL-3.0-or-later | Keep notice and the LGPL and GPL texts (its `COPYING`, `COPYING.LESSER` in the wheel; `licenses/LGPL-3.0.txt`, `licenses/GPL-3.0.txt`). Its source is the wheel itself (unmodified Python files) and github.com/evanyeyeye/rainbow. Installed as plain files, so a user can replace it (LGPL-3.0 section 4) |
| License texts | as published | the app's own license (`LICENSE.txt`); AGPL-3.0, GPL-3.0, LGPL-2.1, LGPL-3.0 (from gnu.org); `nmrshiftdb2-Database-License.txt`; the bridge's notice (`ShiftdbBridge-NOTICE.txt`); Ketcher's license and notice (`Ketcher-LICENSE.txt`, `Ketcher-NOTICE.txt`, copies of the two files in the wheel); the sources of the name table (`named-compounds-SOURCES.txt`); the license of a spectrum set the repository's tests use (`nmrmix-LICENSE.txt`, section 6); this inventory | `licenses/` | the texts' own terms (verbatim copying allowed) | None |

## 3. Fetched by the install on the user's computer

Each part is checked against a SHA-256 pinned in the kit before it is used. All but the prediction models come from their publishers alone. The models are fetched first from this project's GitHub release, which makes the project a distributor of those copies, and from their publishers when that fails: `models-predictors-1` holds the CSP5 wheel and its solvent models unchanged (MIT), and `models-nmrnet-1` holds the NMRNet weights without their optimizer state (CC BY 4.0: a changed copy, with the credit and the change stated in `prediction/nmrnet/licenses/SOURCES.txt` and in the app's Acknowledgements). Paths are
under the program folder: `%LOCALAPPDATA%\Shift Happens\program` on Windows, `~/Library/Application Support/Shift
Happens/program` on a Mac.

| Component | Version | What it is | Source | License |
|---|---|---|---|---|
| uv | 0.13.7 | installs Python and the packages | github.com/astral-sh/uv releases | MIT OR Apache-2.0 |
| CPython from python-build-standalone (Windows, Apple silicon) | 3.13.1 | the Python interpreter | fetched by uv | PSF-2.0 with its bundled libraries' licenses (OpenSSL Apache-2.0, libffi MIT, bzip2, xz, zlib, SQLite public domain, and on Windows the Microsoft C++ runtime under Microsoft's terms) |
| micromamba (Intel Macs) | 2.10.0-0 | installs Python and the compiled packages from conda-forge | github.com/mamba-org/micromamba-releases | BSD-3-Clause |
| Python packages (Windows: `requirements-windows-x64.txt`; Apple silicon: `requirements-macos-arm64.txt`) | the tested versions | the app's runtime: Qt for Python 6.11.2, NumPy 2.5.3, SciPy 1.18.1, RDKit 2026.3.6, PyTorch 2.15.0 (CPU), pandas, scikit-learn, PyQtGraph, nmrglue, imagecodecs, lxml, contourpy, Matplotlib 3.11.2, keyring, the Anthropic SDK 2.12.0 and their dependencies | pypi.org | Each package's own: mostly MIT, BSD-2/3-Clause, Apache-2.0, PSF-2.0; MPL-2.0 AND MIT for tqdm; Qt for Python LGPL-3.0-only OR GPL-2.0/3.0 (the app uses the LGPL-3.0 option); rainbow-api LGPL-3.0-or-later. Native parts carry further licenses (OpenBLAS, the GCC runtime with its exception, cairo and FreeType in RDKit, Chromium and its LGPL-2.1 parts in Qt WebEngine, Mesa's software OpenGL on Windows). The license files arrive with each package |
| Python and compiled packages from conda-forge (Intel Macs: `environment-macos-x86_64.txt`, 165 packages) | the tested versions; PyTorch 2.14.1 | as above: Python 3.13, NumPy, SciPy, RDKit, PyTorch (CPU), pandas, scikit-learn, imagecodecs, lxml, Pillow, pydantic-core, jiter, MarkupSafe, Matplotlib (`matplotlib-base`) and their libraries | conda.anaconda.org/conda-forge | each package's upstream license (as above; llvm-openmp Apache-2.0 WITH LLVM-exception); conda-forge's recipes BSD-3-Clause |
| Matplotlib and the packages it adds (in all three lists: the two pip lists, and conda-forge's for Intel Macs) | Matplotlib 3.11.2, cycler 0.12.1, fonttools 4.66.1 (4.68.0 from conda-forge), kiwisolver 1.5.1, pyparsing 3.3.3, packaging 26.3 | the plots of the Analysis's workspace (`overview.png`, `plot_windows`) and of the model's own code; added 2026-12-03 | pypi.org; conda.anaconda.org/conda-forge | Matplotlib: the Matplotlib License, a PSF-2.0-based permissive license (LicenseRef-Matplotlib; per its `LICENSE` file), with its bundled fonts: DejaVu (Bitstream Vera license; DejaVu changes public domain), STIX (SIL OFL-1.1), the Computer Modern fonts (BaKoMa Fonts License) and the other bundled parts whose notices its 1,253-line `LICENSE` file collects. cycler BSD-3-Clause; fonttools MIT; kiwisolver BSD-3-Clause; pyparsing MIT; packaging Apache-2.0 OR BSD-2-Clause (from each package's metadata and license files, read 2026-12-03). The license files arrive with each package |
| The rest on Intel Macs (`requirements-macos-x86_64.txt`) | the tested versions | pure-Python packages and Qt for Python 6.11.2 | pypi.org | as above |
| CSP5 code and quantile models | 0.2.19 | predicts ¹H and ¹³C shifts with uncertainty | this project's release `models-predictors-1`, else pypi.org (the csp5 wheel) | MIT (Benji Rowlands) |
| CSP5 solvent ¹H models (12 solvents) | Zenodo record 19486118, v1 | solvent-specific ¹H predictions | this project's release `models-predictors-1`, else zenodo.org | MIT (Zenodo record, read 2026-11-22); the license of the 2.5 million training spectra was not checked |
| NMRNet model code and Uni-Core | GitHub Colin-Jay/NMRNet at `454c34f`; dptech-corp/Uni-Core at `ace6fae` | NMRNet and the model code it runs on | raw.githubusercontent.com | MIT |
| NMRNet weights (liquid ¹H and ¹³C, fold 0) | Zenodo record 19142375 | the trained NMRNet models | this project's release `models-nmrnet-1` (optimizer state removed), else zenodo.org | CC-BY-4.0; attribution written to `prediction/nmrnet/licenses/SOURCES.txt` by the setup script and given in the app's Acknowledgements |
| nmrshiftdb2 predictor (`predictorh.jar`, `predictorc.jar`) | SVN revision 2665 | independent reference check and fallback for ¹H and ¹³C shifts | svn.code.sf.net (nmrshiftdb2) | AGPL-3.0 (program code; text in each jar); its data under the nmrshiftdb2 Database License (row below) |
| nmrshiftdb2 database (HOSE-code tables inside the two jars) | SVN revision 2665 | the data the predictor looks up | as above | nmrshiftdb2 Database License; **LIMITS THE APP** (section 4) |
| Chemistry Development Kit (17 jars), Guava 17.0, JGraphT, Beam 1.3.3, vecmath | from nmrshiftdb2 SVN revision 2665 | libraries of the predictor and the bridge | as above | CDK LGPL-2.1; Guava Apache-2.0; JGraphT LGPL-2.1 (for releases of that era; not confirmed from the jar); Beam BSD-2-Clause; vecmath a permissive notice by Kenji Hiranabe (by upstream record) |
| Eclipse Temurin Java runtime | Windows: 8u504-b01; Macs: 17.0.21.1+2 | runs the predictor and the bridge | github.com/adoptium | GPL-2.0-only WITH Classpath-exception-2.0, with the parts in its `THIRD_PARTY_README`; the Classpath exception means programs run on it are not bound by the GPL |

## 4. Terms that limit how the app may be licensed or distributed

1. **nmrshiftdb2 Database License, section 4.5:** "If you build a software which relies on the database ... this
   software must be licensed under an Open Source Initiative-approved license." This binds the app if it relies on
   the database or on the ¹⁹F tables made from it, whoever downloads the database.
2. **nmrshiftdb2 Database License, sections 4.3, 4.4 and 4.7** for the ¹⁹F tables the kit carries (share-alike, or a
   notice), and section 4.3 for anyone who publicly uses predicted shifts (a notice naming nmrshiftdb2).
3. **nmrshiftdb2 predictor, AGPL-3.0.** A program combined with it into one work may only be conveyed under AGPL-3.0
   terms with its source. The kits convey no predictor code; the standalone bridge (`ShiftdbBridge.java`) is distributed
   under AGPL-3.0-or-later (`ShiftdbBridge-NOTICE.txt`) and runs in a separate Java subprocess on the user's computer.
4. **LGPL-3.0 (rainbow-api in the Mac kit):** the kit passes it on as plain, replaceable files with its source; the
   app's terms must not forbid users to modify it for their own use or to reverse engineer to debug such changes
   (LGPL-3.0 section 4).
5. **CC BY 4.0 (NMRNet weights):** no terms may restrict others' use of the weights.

## 5. Gaps, and differences from the app's Acknowledgements

- Ketcher's NOTICE names the licenses of its parts by link only, as EPAM ships it; which script holds an LGPL-2.1 or
  MPL-1.0 part was not traced.
- The CDK jars are SNAPSHOT builds whose exact source revision is not recorded; the predictor's source is the
  SourceForge SVN revision the setup script names.
- Acknowledgements dialog: PyTorch is given as "BSD-3-Clause and the licenses of its bundled parts"; the package
  metadata begins with Apache-2.0 (Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause
  AND BSL-1.0 AND ISC AND MIT AND Zlib). PyTorch's own LICENSE file is BSD-3-Clause style, so the wording is
  defensible but differs. The dialog credits a selection: CPython, Guava, JGraphT, Beam, vecmath, Indigo and Miew are
  not in it.

## 6. In the repository only, not in the kits

| Component | Version | What it is | Where | License | What passing it on requires |
|---|---|---|---|---|---|
| Simmler et al., 294_ArtemLSU, raw JEOL NMR data of an *Artemisia dracunculus* (tarragon) fraction (J. Nat. Prod. 2019, 82, 3321), as `tarragon.rnmr.zip` | Harvard Dataverse 10.7910/DVN/QZH2DP | the ¹H, HSQC and HMBC spectra of the fraction, imported and compared by the app; an example the tests open | `tests/fixtures/examples/` | CC0-1.0 (as recorded in the project's reference list; the Dataverse page was not read again) | None; cited here |
| Chaux, Piersanti, Shintu and Yemloul, NMR Spectra (¹H and HSQC) of terpenes | Zenodo 10.5281/zenodo.4897295 (2021) | ¹H and HSQC spectra of five terpene mixtures of known composition (Cherni et al., Faraday Discuss. 2019, 218, 459): peaks and binned areas of the five in `terpene_mixtures.json`, and mixture 1 as a batch bundle, `terpene-mixture.zip` (intensities rounded, the HSQC averaged over 2 × 2 points) | `tests/fixtures/`, `tests/fixtures/examples/` | CC-BY-4.0 | Credit, the license and a statement of the changes: in each file's own source note |
| Venetos et al., spectra of crude reaction mixtures (J. Chem. Inf. Model. 2024, doi 10.1021/acs.jcim.3c01864), as `crude_benchmark.json` | github.com/mVenetos97/nmrmix | two measured 500 MHz ¹H spectra of crudes (a borylation and a Wittig reaction) with the paper's reported relative fractions | `tests/fixtures/` | BSD-3-Clause, copyright 2023 Maxwell C. Venetos | Keep the copyright notice and the license text (`packaging/licenses/nmrmix-LICENSE.txt`; named in the file's source note) |
| Huszár, Mucsi and Keglevich, Molecules 2025, 30, 1045 (doi 10.3390/molecules30051045), as `literature_reference.json` | section 3.2.1 of the article | the reported ¹H and ¹³C shifts of triphenylphosphine oxide in CDCl₃, transcribed (no spectrum) | `tests/fixtures/` | CC-BY-4.0 | Credit, the license and a statement of the change: in the file's `source` record |
| The project's own example data (`mitsunobu-crude.zip`, `photoredox-crude.zip`; `mitsunobu.rnmr.zip`) | 1.0.0 | the two examples as batch bundles (¹H and an HSQC reduced in size, with `scheme.txt`), and the Mitsunobu example as an experiment the tests open | `examples/`; `tests/fixtures/examples/` | MIT (`LICENSE`) | As for the app |
