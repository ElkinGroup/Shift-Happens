# Shift Happens logo

The mark is a squircle tile in the brand gradient with one white Lorentzian peak. The files
were drawn by `make_logo_sheet_single.py` and taken from the approved sheet without the backgrounds it showed them on.

| File | What it is | Use it for |
|---|---|---|
| `icon.svg` | the tile, white peak | the app icon at 32 px and above: window, taskbar, installer, Mac `.icns` |
| `icon-small.svg` | the tile with a bolder peak | below 32 px (16 and 24 px icons, favicons): the thicker line survives scaling |
| `icon-ink.svg` | the tile in ink (#0F172A) | one-colour printing and embossing |
| `peak.svg` | the bare peak in the brand gradient | light, plain backgrounds |
| `peak-white.svg` | the bare peak in white | night (#0B1430) or the brand gradient |
| `peak-line.svg` | a thin deep-blue peak | small marks in running text or on paper |
| `peak-blue.svg` | the peak in copper blue alone | one-colour use |
| `lockup-light.svg` | tile and "Shift Happens", no background | headers on white or light grey |
| `lockup-dark.svg` | the same on night | dark backgrounds |

Rules from the sheet:
- Keep clear space of a quarter of the icon's width on every side.
- On photographs or busy backgrounds use the tile, never the bare peak.
- Do not recolour the gradient, rotate the mark or add effects.

Brand colours: deep copper blue #1E3FC4 (tetraammine), copper blue #1597E5 (sulfate), electric cyan #22D3EE,
ink #0F172A, night #0B1430. The gradient runs deep, copper blue at 58 %, cyan. In the app they are `theme.COLORS`
(`brand_deep`, `brand_blue`, `brand_cyan`); `theme.app_icon()`, `theme.logo_pixmap()` and `theme.Lockup` draw the
mark from these files. The lockups' words are set in Segoe UI; on screen `theme.Lockup` uses the system font.
