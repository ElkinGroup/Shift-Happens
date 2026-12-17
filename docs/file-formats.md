# Supported File Formats

Drop files or folders directly onto the Shift Happens start screen, or use **Add files or folders…**. Each drop creates an experiment saved in a `Shift Happens` folder in your user folder (in `Documents/Shift Happens` if you already keep experiments there).

- **1D & 2D NMR:** Bruker directories and `.zip` archives (`1H`, `13C`, `19F`, `31P`, `COSY`, `HSQC` / multiplicity-edited `HSQC`, `HMBC`, `NOESY` / `ROESY`, `15N HMBC`), Varian/Agilent, JEOL, Spinsolve, MestReNova (`.mnova`), and JCAMP-DX (`.dx`, `.jdx`).
- **LC–MS:** Agilent OpenLab result sets, ChemStation folders, and open `.mzML` files. An Agilent MassHunter `.D` folder is not read: export the run as `.mzML` (MassHunter Qualitative Analysis or ProteoWizard msconvert) and add that file.
- **Reaction Schemes & Structures:** ChemDraw (`.cdxml`, `.cdx`), `.rxn`, `.mol`, `.sdf` and SMILES (`.smi`, `.smiles`) files are read directly; a scheme can also be pasted from ChemDraw or as reaction SMILES, or drawn. A photo or screenshot of a scheme is read by the language model (**Scheme ▾ → Upload scheme from image…**), and you confirm what it read before it is added. PDF and Office files are not read.

A multi-reaction batch takes one folder or zip per reaction, each holding its spectra, its LC-MS runs and a `scheme.txt`; the two bundles in `examples/` show the layout.
