"""The Analysis: with an API key, the model works through the experiment's own data as an independent analyst does,
with its own Python on copies of the data, and submits one structured report: a button of the app
that can run everything the independent analysts ran.

One conversation from start to report: the model is in charge, its code is the main instrument (the code tool
comes with the app's library), and the one structured report it writes is the result. The run builds the workspace
(``workspace.build``) in a temporary folder, sends its brief as the first message, and offers run_python in that
folder, the fixed tools the app's process must answer (``FIXED``, and ``BATCH`` in a screen) and submit_report. A
submitted report is kept at once (``analysis_report.keep``) as the workspace's report.json; the app answers it with its
checks (``closing``) and the run goes on until they hold nothing open. No cost cap or time limit holds it;
past the turns or the model's context only
submit_report is offered, and the next report kept is final. The folder is deleted when the run ends.
"""
from __future__ import annotations

import base64
import json
import re
import threading
import time

from . import ai_services
from .result_text import WORDS

# The mode's name on its button. The origin is stored with
# each structure and read as stored by the verdict rule (``evidence.origin``), ``composition.ORIGIN_WORDS``, the
# session's ``ORIGINS`` and the structure bank: each of them accepts both, so a structure listed before the rename
# keeps its rank and its check line.
ORIGIN = "suggested by the Analysis"
ORIGINS = (ORIGIN, "suggested by the detailed analysis")
KIND = "detailed-analysis"      # the record kind: one report per run, the latest is shown
COST_KIND = "detailed analysis"  # in this computer's ledger of calls (``consult.KINDS``)
# Two passes (2026-12-16): the whole analysis at EFFORT, then, where its report leaves unknowns with candidate
# structures or sets, a second run at SECOND_EFFORT on those alone (``run``, ``open_questions``, ``SECOND_METHOD``).
# On 25 simulated mixtures that day, one run each: 102 of 114 species verified at $5.28 a mixture, against 93 at $5.30 for one pass at high.
EFFORT = "medium"
SECOND_EFFORT = "high"
# Each call's thinking comes back summarized, for the run's record only (70 % of a run's output was
# thinking nobody could read). Billing is the same.
THINKING = {"type": "adaptive", "display": "summarized"}
REPORT_FILE = "report.json"   # whatever submit_report brings is kept here in the workspace (``analysis_report.EDIT_REPORT``)
# A request the model declines is flagged to the user and continues with Opus. The API reruns a
# declined request on the next model of this list and serves the rest of the conversation from it. The list is named:
# the API's own default routing has no fallback for the category this app has met (reasoning extraction). These two
# are what the Models API allows for this model, the newer first.
FALLBACKS = [{"model": "claude-opus-5"}, {"model": "claude-opus-4-8", "thinking": {"type": "adaptive"}}]   # 4.8 thinks only when told to
FALLBACK_BETA = "server-side-fallback-2026-07-01"
IF_DECLINED = "If the LLM declines a request, the run continues on a fallback model; its window and the report then say so."
MAX_TOKENS = 64000         # of one turn, thinking included; every request streams
MOST_PICTURES = 12         # figures of the model's code one run is shown (a picture is about 500 tokens)
MOST_TURNS = 400           # requests in one run: the only limit of a run, past it only the report can be submitted
REQUEST_LIMIT_S = 300      # one streamed request
POLL_S = .5                # how often ``run`` says how far the run is and asks whether it was cancelled
STOP_WAIT_S = 10.          # how long a cancelled run's open request is waited for before what it kept is taken
CONTEXT_LIMIT = 700_000    # tokens read by one request, of the model's 1,000,000: past it only the report can be submitted
LAST_CHANCES = 3           # requests that accept only submit_report before a run without a report ends
CONFIDENCES = ("certain", "probable", "possible")
# How far a compound's configuration is settled, apart from the confidence in its identity (to
# distinguish more clearly between confidence in molecular connectivity, dr, and stereochemical assignment).
CONFIGURATIONS = {"assigned": "Configuration assigned", "relative": "Relative configuration only", "open": "Configuration not assigned"}
ROLES = ("intended product", "side product", "starting material left", "reagent or its by-product",
         "solvent, standard or contaminant")
MEDIUM_ROLE = ROLES[-1]    # recorded for the report, never listed as a proposal: the app's knowns cover these
SECTIONS = ("sample and amount basis", "data and quality", "what happened", "contradicts the scheme", "open question",
            "mass balance", "isomer ratios", "co-products", "duplicates and controls", "next experiment",
            "what changed")   # for a run that continues an earlier one after spectra were added
CREDIT_TIMES = 3.          # a signal holding this many times the hydrogens its compound's amount allows is not all that compound's
# The comparison's states that support a compound. States, not words: "apart" (it fits, but every signal it has is
# shared) carries the same word as "tentative" and supports nothing.
SUPPORTED = ("found", "tentative", "lcms")
NOT_CONFIRMED = "asserted by the full analysis, not confirmed by the app's check"
NOT_COMPARED = "asserted by the full analysis, not yet compared by the app"

# The system text of the Analysis. It says how to work, as an independent analyst does with two or three scripts;
# the first message (``workspace.brief``) says what is there. The decisions it carries: find the mass balance and
# hunt down what is missing; work on the spectra themselves; explain every peak from 5x the noise, never relative; the
# word scale (certain, probable, possible, absent: Found, Likely, Possibly, Not found); amounts never without a basis; overview, quantity, carbon types, then candidates.
METHOD = """\
You are an expert in structure elucidation by NMR and LC-MS, synthesis and mechanism. Determine what this sample \
holds, how much, and what happened, as far as the data allow. Correctness and honest uncertainty \
matter more than a tidy story.

The app has prepared the data, not conclusions: check its numbers where a conclusion rests on them. Work as an \
analyst does: scripts with run_python that import app and measure many things at once (integrals, amounts, line \
fits, cross-peaks), printing numbers. Look at the spectra: the whole 1H at a large vertical scale \
first, then what numbers cannot decide (a shoulder, a multiplet merged or split); a few chosen pictures.

The order matters: overview, then quantity, then carbon types, and only then candidates and prediction.
1. Overview and quality: referencing, phase, line shape, noise. Reference on a compound known to be there (a \
residual solvent line moves in a polar medium) and carry the offset to the maps of the same sample. Reference tubes \
and other timepoints are evidence too: match a compound by signals it shows in both.
2. Quantity before identity: check the internal standard's signals against each other (a slowly relaxing singlet \
reads low) and use the free, fully relaxed one (see standard_calibration in deconvolved_1h.json if signals.json lacks H-counts); then each large signal's hydrogens per standard, largest first. \
Knowns fall out by place and size: solvents, standard, water, grease, 13C satellites (0.55 % each, half of 1J(CH) \
either side), wings of large lines, t1 ridges.
3. Carbon types and fragments: spin systems by couplings, whole-number integral ratios, COSY, edited HSQC, and HMBC \
to quaternary carbons. A fragment with its hydrogens and carbon types is a result before any structure is.
4. Only now candidates. The listed compounds were suggested from the scheme before the data were read: test them, \
with starting materials, reagents and by-products, against the fragments and amounts; do not read the spectra \
through them. Then structures from the chemistry for what is left: from the solvent, base, counter-ion or work-up, \
the co-product of every step. Where no structure can be written, report the unknown by its fragments, its amount and \
what would name it. Predicted shifts are a guide (0.1 to 0.3 ppm in 1H, 2 to 4 ppm in 13C), never evidence.
5. Assign every compound in full: call assign for each structure you hold and give every hydrogen-bearing position \
and every carbon its measured signal. Before the report, print app.coverage of a light draft: what the 1H arrays still hold above five times the noise, largest first, \
and the 13C lines and HSQC cross-peaks no compound uses; each belongs to a compound, found or not. \
Close the gaps, then write report.json and submit it by name. Extracting everything the data hold comes first; cost comes second. \
Work in a few thorough code turns rather than many small ones: Message 1 already includes the LC-MS component summary, picked 13C/19F/31P/11B lines, other tubes, and preassigned C1..Cn match index, so start Turn 1 directly on resolving open spin systems, testing side-product hypotheses (pass semicolon-separated SMILES to assign or predict_shifts in bulk), checking 2D/ROESY correlations, and measuring overlap-free integrals. For metal complexes and organometallics, always inspect upfield < 0 ppm (-0.5 to -35 ppm) for metal hydrides/agostic C-H (cis vs trans 2J_HP, 2J_HH, 195Pt satellites), check 31P/19F/11B for coordinated ligands and counterions (PF6-, BF4-, OTf-, BArF-), check LC-MS intact M+ cations and metal isotope envelopes, and remember coordination shifts ligand 1H/13C resonances by 0.3-2.5 ppm vs free-ligand HOSE lookups (rely on 2D connectivity, symmetry, and integration as primary proof). Build report.json with app.compile_report(compounds=[{name, smiles, role, confidence, rests_on, amount, amount_basis, signals, assignments: [{atoms, nucleus, shift, signal, shared}], forms, reason}], absent=[...], sets=[...], unknowns=[...], owners={...}, unit=..., sample=..., axis_note=..., mass_balance=..., next_experiments=[...]) and call submit_report("report.json") immediately once BLOCKING SUBMIT ITEMS is 0 (do not loop on non-blocking spread notes).

Find the mass balance and hunt down anything that is missing: each input against what is found of it, each \
region's hydrogens against your compounds', the largest gap first.

Try to explain all peaks explicitly. Every signal from five times its spectrum's noise ends owned: by a compound \
(with its hydrogens), the solvent, a satellite or an artifact, or an unknown with its fragment, size and what was \
tried. No cut relative to other peaks.

Every amount has its basis: mol per mol of the standard or of a named compound (a yield only where the loading is \
known). How far a configuration is settled is not confidence: give it in configuration (assigned, relative, open) \
with configuration_basis, draw in smiles only the stereochemistry the data show, and give each ratio of isomers (dr, \
E/Z) in isomer_ratios with the signals it was read from. Confidence is for a compound's identity, on the evidence of all its samples: give each compound and set \
ALL independent kinds of evidence it rests on (own_1h_multiplets, h_ratio, hsqc, hmbc_or_cosy, roesy_or_noesy, \
c13_lines, f19_or_p31, mass_major_ion, second_tube_same_ratio, reference_spectrum) and assign EVERY observable 1H, \
protonated and quaternary 13C, and heteronuclear (19F/31P/11B) peak so no compound stays at Likely when evidence \
proves Found, or at Possibly when evidence proves Likely. Never flood compounds with speculative Possible entries: \
put ruled-out candidates in absent (with at_most bounds), group indistinguishable isomers that fit real peaks or a \
major chromatographic component into one entry in sets (with told_apart_by), and record unresolved minor spin \
systems in unknowns (with up to 3 hypothetical candidates and what settles them). A signal weak in one tube is \
a discrepancy, not a contradiction.

Keep results apart from interpretation, each claim with its measurement; where two readings remain, give both and \
what would tell them apart.

The report is the result: submit it when the analysis is done, then answer the app's checks by editing \
it and submitting again. Its mass_balance is the summary the chemist reads first: \
what the sample is, what happened, the main compounds with amounts, what stays uncertain. Say which steps \
of the stated conditions the data show were done (a step is not assumed because it is drawn), where the data \
contradict the scheme, and the fewest measurements that would settle each open point.
"""
LCMS_METHOD = """
The chromatography and mass-spectrometry run (LC-MS, UPLC-MS, HPLC, GC-MS, GC, or direct MS). Real chromatographic \
peaks only: retention time, UV or TIC share and UV maximum, the neutral mass from its adduct family (ESI: say how many \
ions agree) or 70 eV EI molecular radical cation M+ and diagnostic EI fragments (GC-MS: M+ may be weaker than a \
base-peak fragment such as [M-Br]+, [M-CH3]+, or m/z 91; flag siloxane column bleed at m/z 207/281/355), isotope \
pattern (Cl, Br, B, Si, metals), in-source fragments as neutral losses, both polarities. A compound may show only an \
in-source fragment of a group it has (ESI: Boc or t-butyl C4H8 or C5H8O2, an alcohol water to its cation, a silyl \
ether its silanol, an acetal its alcohol, Cbz benzyl alcohol, Fmoc C14H10, a primary amine NH3, an acid CO2 from \
[M-H]-): at S/N 25 or more with no parent ion, that is its mass seen (mass_major_ion). Ions present through the run \
are background; a UV peak with no ion is a compound that does not ionize. A unit-resolution single quadrupole gives \
masses to about 0.2 to 0.3; formulas are proposals; use the nitrogen rule. Ion height and UV/TIC share do not measure \
molar amount. A large component (among the largest by UV or TIC area) is never left as a mass: write it as compounds \
of the flask (two units joined with loss or gain of two hydrogens, a unit with the solvent or a reagent, an \
over-oxidized or reduced product, a protecting group lost or moved) and give the one or two that fit best as possible, \
each with the measurement that would tell it apart. When the experiment has NO NMR spectra (chromatography/MS only): \
skip NMR-only helpers, inspect app.components(), app.lcms_run(), app.mass_spectrum(), app.uv_spectrum() and \
app.search_pool(mass=...), record each peak in assignments with nucleus "LC-MS", "GC-MS", "MS" or "UV" and shift \
"<rt> min, <ions>, <UV/TIC share>", put indistinguishable regio/stereoisomers sharing a peak into sets, mark \
unambiguous unshared peak+MS matches probable (Likely) and reference-matched runs certain (Found), and claim every \
major (>= 5 %) non-background peak in compounds, sets, unknowns or owners ({"lcms <rt>": "solvent"|"artifact"|"residue"}).
"""
BATCH_METHOD = """
This reaction is one of a screen: its sibling vials (duplicates, controls, single-substrate vials) are evidence \
with it. A compound that also forms without a reactant does not contain it; a weak signal its duplicate lacks is \
doubtful.
"""
ROESY_METHOD = """
The ROESY or NOESY map. Do not read through-space proximity from peak heights alone: integrate 2D cross-peak \
volumes against geminal CH2 references (1.78 A) with app.roesy_distances, which separates opposite-sign through-space \
peaks from same-sign chemical exchange (rotamers/conformers) and suppresses t1 ridges. Where stereocenters, \
diastereomers, ring faces or diastereotopic groups (every resolved CH2 pair and gem-dimethyl) are present, pass all \
candidate stereoisomers and all diastereotopic pairs (plus optional Karplus j_restraints) into app.score_roesy, inspect \
both result['rankings'] (rmse_violation, strain_kcal, resolved_smiles) and result['diastereotopic'] (pro-R/pro-S and \
syn/anti/cis/trans labels, flip_cost_A, settled), commit to the winning stereoisomer's resolved_smiles when distance \
bounds and low strain separate it from alternatives, and report stereospecific labels for every settled diastereotopic \
pair.
"""
# The full analysis writes the full assignments, the 2D maps included, of the compounds it calls Found or Likely:
# it reads which structures are listed and decides what more needs annotating. Always on, with no box to tick.
WRITING_METHOD = """
The chemist reads mass_balance first, in the app's overview, and the other sentences of the report (reason, \
forms_by, amount_basis, each unknown, each next experiment) beside the structures, without your working notes. Write \
them for that reader (a summary full of "A", "B" and "S1" is unreadable):
- Name a compound by the name the report gives it or by what sets it apart ("the lactone", "the cyclic \
ketal"), never by a letter or number you used while working (A, B, C3, M102). Name a spectrum by its kind ("the \
edited HSQC", "the 600 MHz 1H"), not by a label such as S1.
- The conclusion comes before its evidence. One idea per sentence, plain verbs, no chains of nouns, no sentence \
that only announces the next.
- Every number says what was counted and in what unit ("about 4 H more than the phenyl and NH hydrogens explain", \
not "the excess 10").
mass_balance is short lines, each on a line of its own, in this order, with these labels where they apply; leave \
out a line that has nothing to say:
first, with no label, the conclusion in one or two sentences: what the sample mainly is, and whether what was drawn \
or expected is there;
"Main compound:" and "Minor:", each compound with its amount per mole of the unit;
"Where the material went:", for a reaction: each input against what is found of it;
"Do the integrals add up?", the regions that agree and those that do not, in hydrogens;
"Still unexplained:", the signals with no structure and the questions these data cannot decide, each with what would \
decide it;
"Not assigned:", the positions of a certain or probable compound left unassigned, and why.
"""
ASSIGN_METHOD = """
Assignments in full. Read the structures the chemist listed and the spectra recorded, and decide for each compound \
what needs annotating. For every compound you report as certain or probable, and only those, the assignments are \
complete across every spectrum recorded: each 1H signal, each 13C, 19F and 31P line, and its chromatographic peak. \
Each NMR assignment also gives atom_numbers: the places of its atoms in the compound's smiles exactly as you write it \
in the report, counted from 1 over its atoms in the order RDKit reads them (Chem.MolFromSmiles(smiles), atom index + \
1). A hydrogen is given by the atom it sits on; symmetry-equivalent atoms are all given. Check the numbers with RDKit \
in your code before you submit. A compound that is possible keeps only the signals it rests on. Say on the \
"Not assigned:" line of mass_balance which spectra or positions of a certain or probable compound you left \
unassigned and why (overlap, below the noise, not resolved).
"""
MAPS_METHOD = """
The 2D maps are assigned too, for the same compounds. A cross-peak is one assignment: nucleus is the map's kind as the \
workspace names it (HSQC, HMBC, COSY, TOCSY, NOESY, ROESY, ...), shift its two coordinates in ppm, the 1H one first \
("3.81, 52.1"; on a 1H-1H map "7.70, 6.45"), atom_numbers the atom on each axis, the 1H axis first: a \
one-bond cross-peak gives its carbon twice ([12, 12]), a long-range one the hydrogen's carbon then the far carbon \
([12, 8]); for symmetry-equivalent positions every such pair in turn ([5, 5, 19, 19]). Measure each cross-peak in the \
map itself; do not derive it from the 1D shifts, and leave out one you cannot find.
"""


# the labeled lines the Overview shows under the conclusion; the others are read in the full report
# (after a summary of seven lines and 588 words: the Overview shows four lines, the rest is in the report)
OVERVIEW_LABELS = ("main compound:", "minor:", "still unexplained:")
SUMMARY_LABEL = re.compile(r"([A-Z][A-Za-z ,'-]{1,38}[:?]) +(?=\S)")


def summary_parts(text: str) -> list[tuple[str, str]]:
    """A report's summary as the parts it was written in, one per line (``WRITING_METHOD``): ``[(label, words)]``, the
    label as written ("Main compound:", "Do the integrals add up?"), "" for a line that starts with none. A summary
    saved as one paragraph is one part."""
    parts = []
    for line in (text or "").splitlines():
        line = line.strip()
        if line:
            match = SUMMARY_LABEL.match(line)
            parts.append((match.group(1), line[match.end():]) if match else ("", line))
    return parts


def method(lcms: bool = True, batch: bool = False, roesy: bool = False, maps: bool = False) -> str:
    """``METHOD`` as one run is given it: the LC-MS passage only with an LC-MS run in the experiment, the passage on
    sibling vials only in a batch, the ROESY/NOESY passage only with a ROESY or NOESY map; then the passage on full
    assignments, and the one on cross-peaks only with a 2D map; before those two, how to write what the chemist reads."""
    return (METHOD + (LCMS_METHOD if lcms else "") + (BATCH_METHOD if batch else "") + (ROESY_METHOD if roesy else "")
            + WRITING_METHOD + ASSIGN_METHOD + (MAPS_METHOD if maps else ""))


SECOND_METHOD = """
Second pass. A first pass over this same data has already been made; its report is report.json in the workspace, and the first message lists what it recorded and what it left open. Do not redo it. The compounds it recorded stand as written: leave them in report.json unchanged unless your work below contradicts one, and say so if it does. Your work is the open questions only: the unknowns with candidate structures and the sets. For each one, go to the measured data (the 2D maps first) and test every candidate structure against it: the signals that candidate requires and the others do not. Where the data decide, record that structure as a compound with its amount and the deciding signals; where a candidate you did not have fits better, draw it and test it the same way. Where the data do not decide, keep the unknown or the set and say what measurement would. Then edit report.json and submit the complete report.
"""


def open_questions(report: dict | None) -> dict:
    """What a report leaves for a second pass: ``{"unknowns": those with candidate structures, "sets": its sets}``,
    each as the report wrote it; both empty when the report settles everything it found (or there is none)."""
    report = report if isinstance(report, dict) else {}
    return {"unknowns": [item for item in report.get("unknowns") or [] if isinstance(item, dict) and item.get("candidates")],
            "sets": [item for item in report.get("sets") or [] if isinstance(item, dict)]}


def second_brief(report: dict) -> str:
    """The first pass's result as the second pass's first message carries it, after the brief."""
    def brief(item, keys):
        return {key: item[key] for key in keys if item.get(key)}
    asked = open_questions(report)
    recorded = [brief(item, ("name", "smiles", "confidence", "amount")) for item in report.get("compounds") or [] if isinstance(item, dict)]
    left = {"unknowns": [brief(item, ("name", "fragment", "amount", "amount_basis", "signals", "candidates", "reason")) for item in asked["unknowns"]],
            "sets": [brief(item, ("name", "members", "amount", "amount_basis", "reason")) for item in asked["sets"]]}
    return (f"Compounds recorded by the first pass:\n{json.dumps(recorded, ensure_ascii=False)}\n\n"
            f"Open questions left by the first pass:\n{json.dumps(left, ensure_ascii=False)}")


LAST_TURN = ("The run's turn limit or the model's context limit is reached: no more code can be run. Call submit_report "
             "now, from what you have measured, and say in it what was not reached.")
ONLY_REPORT = "Not run: the run's limit is reached and only submit_report remains."
VERDICTS = ("present", "absent", "not examined")

# The tools of the one conversation. run_python is the main instrument; the fixed tools are those the app's process
# must answer (most fixed tools went): the shift predictor, and in a screen the other vials, which
# the workspace does not hold. check_candidate went with the rest: code compares the predicted shifts itself.
FIXED = ("predict_shifts", "assign")
BATCH = ("sibling", "ion_across_vials", "signal_across_vials")
NO_REPORT = ("The run ends with the report, and none was submitted. Submit it now with submit_report, from what you have; it "
             "is the only tool offered.")
CODE_NEEDED = ("The full analysis needs the code tool: the model reads the data with its own Python in a workspace of copies. Turn "
               "on \"Let the model write and run its own Python on copies of the spectra\" and start again.")


def tools(built: dict, parallel: bool = False) -> list[dict]:
    """The tools of every request of a run on the workspace ``built``: run_python, the fixed tools and submit_report;
    in the parallel structure also delegate and return_entry, one list for the lead and its workers alike
    (``parallel.TOOLS``)."""
    from . import analysis_report, consult_tools
    from . import parallel as structure
    by_name = {tool["name"]: tool for tool in consult_tools.DETAILED_TOOLS}
    code = {"name": "run_python", "eager_input_streaming": True,
            "description": "Run Python in the workspace folder the first message describes: its files, and the app's readers as "
                           "`import app` (help(app) lists them). numpy, scipy, matplotlib (Agg), rdkit and nmrglue import. One Python "
                           "runs every call: variables, imports and files stay for the next call, and several calls in one turn run in "
                           "order on it. Every turn re-reads the whole conversation: measure many things in one call, and send calls "
                           "that do not wait on each other in one turn. A call stopped at the limit starts the "
                           "next on a fresh Python. What it prints comes back (the first "
                           f"{consult_tools.MOST_DETAILED} characters; on an error the traceback); a figure saved as figure.png comes "
                           f"back as a picture. Each call is stopped after {consult_tools.CODE_SECONDS:g} s.",
            "input_schema": {"type": "object", "properties": {"code": {"type": "string", "description": "Python source, run as a script."}},
                             "required": ["code"], "additionalProperties": False}}
    return ([code] + [by_name[name] for name in FIXED + (BATCH if built["batch"] else ())] + [analysis_report.SUBMIT_TOOL]
            + (structure.TOOLS if parallel else []))


def _sent(value):
    """A value of a request as the SDK sends it: a response's block by the SDK's own dump, a stand-in's by its fields."""
    import pydantic
    if isinstance(value, pydantic.BaseModel):
        from anthropic._utils._json import openapi_model_dump
        return openapi_model_dump(value)
    return vars(value)


def plain(value):
    """``value`` (a request's fields, messages that hold the SDK's response blocks) as the JSON the request sends:
    what a saved point holds (``DetailedAnalysis._point``), so that a run resumed from it sends the same bytes."""
    return json.loads(json.dumps(value, default=_sent, ensure_ascii=False))


class _Block:
    """A content block of a saved turn read back as plain JSON, with the attributes the run reads of a response's."""

    def __init__(self, item: dict):
        self.__dict__.update(item)

    def __getattr__(self, name):   # a field the block does not have, as the SDK's blocks answer it
        return None


def _some(number: int, word: str) -> str:
    """"1 signal", "3 signals"."""
    return f"{number} {word}{'' if number == 1 else 's'}"


def _canonical(smiles):
    from . import consult
    if "*" in str(smiles or ""):
        return None
    return consult._canonical(str(smiles or "").strip())


def _notice(comparison: dict) -> str:
    """The line the lead reads in its next tool result once the app's comparison is in the workspace
    (``DetailedAnalysis.add_comparison``): which files changed and what they now say, so the conversation reads them
    again instead of relying on what it read before; "" where nothing changed."""
    parts = [f"{what}: {', '.join(str(one) for one in items)}" for what, items in (
        ("files rewritten", comparison.get("files")),
        ("compounds newly listed", [f"{one.get('label')} {one.get('name')}" for one in comparison.get("added") or []]),
        ("labels now naming another compound", comparison.get("relabeled")),
        ("spectra whose axis moved", comparison.get("moved"))) if items]
    if not parts:
        return ""
    return ("\n[The app's comparison has arrived in the workspace. " + "; ".join(parts)
            + ". Read these files again before relying on what you read from them earlier.]")

class DetailedAnalysis:
    """One run on a thread of its own. ``progress()`` may be read at any time; ``cancel()`` stops it at once and keeps
    the report if one was submitted; ``result()`` waits for the end, saves the run's own fields with its record
    (``analysis_report.keep``, called with the report and ``"run"``: ``outcome``'s fields and the run's id) and returns
    ``{"status", "message", "kept" (``keep``'s answer for the run's record, None when none was kept), "turns", "requests": [{"name", "input", "error", "answer",
    "characters", "picture_bytes", "seconds"}], "calls" (per request its tokens, cache, seconds and effort), "submissions": [{"at_seconds",
    "turn", "error", "final", "answer", "seconds" (the app's), "keep_seconds", "checks_seconds", "items", "open" (items that hold
    the run), "answered" (of the earlier round's), "file", "report" (as submitted)}],
    "seconds", "model",
    "input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens", "dollars", "request_id",
    "question", "fallback" (the model that took over after a declined request, else None), "timing", "workspace", "error" (the reason a failed run's request gave, else
    None), "delegations" (in the parallel structure, each delegate call's workers: ``parallel.delegate``), "early" (the
    knowns worker started with the lead: ``parallel.Early``; else None)}``. ``status``:
    "finished", "cancelled", "stopped" (at the turns or the model's context:
    ``message`` says which; only the report could be submitted after it), "cut off", "declined" or "failed"; a
    record saved before the run's end reads "running" (``_run``). ``dollars`` is None for a model the app has no
    prices for.

    ``parallel``: the parallel structure: the conversation is the lead, which may hand the
    per-compound work to workers with delegate (``parallel``); False, the default, is the single conversation."""

    def __init__(self, controller, key, client=None, turns=MOST_TURNS, list_structures=None, parallel=False, points=None, resume=None,
                 first=None):
        from .models import new_id
        # the second pass: ``first`` is the first pass's ``{"report", "dollars", "seconds", "turns"}``; its cost and
        # time count into this run's, whose report replaces the first's
        self._first_pass = first
        self._controller, self._path, self._listing, self._parallel = controller, controller.store.path, list_structures, bool(parallel)
        self._live_client = client is None
        self._points, self._resume = points, resume   # the development harness's hooks (``_point``, ``run``)
        self._passed = {resume["point"]} if resume else set()
        self._system, self._offered, self._delegations, self._working = None, None, [], None   # the lead's and workers' alike; ``parallel``
        self._small = None   # entries of a delegate call refused as a small crude (``parallel.FEWEST_ENTRIES``)
        self._early = None   # the knowns worker started with the lead (``parallel.Early``)
        self._turns, self._id = int(turns), new_id()
        self.question, self.folder, self._built, self._report, self._kept = None, None, None, (first or {}).get("report"), None
        self._usage, self._calls, self._requests, self._lines = [0, 0, 0, 0], [], [], []   # input, output, cache write, cache read
        self._stopped, self._asked, self._error, self._stop, self._outcome, self._submitted = "", False, None, None, None, 0
        self._streams, self._client, self._pictures, self._packets = set(), None, 0, {}
        self._timing = {"read_seconds": 0.}
        self._submissions = []   # each submit_report's time, answer and error
        self._open, self._said = None, set()   # the items of the last checks that hold the run (None before the first); ids said once
        self._steps = {}   # the submit_report being answered: its report and the seconds of its steps
        # the service, model and effort of the run: Fable 5.2 at the pass's effort, or its equal on this key, or the
        # chemist's own (ai_services.pick); ``frontier`` False is warned of before the run, never refused
        self._chosen = ai_services.current()
        self.picked = ai_services.pick("full", SECOND_EFFORT if first else EFFORT, self._chosen)
        self._model, self._effort = self.picked["model"], self.picked["effort"]
        self._name = ai_services.name(self._chosen, self._model)
        self._dollars, self._fell_back = 0., ""   # the cost so far, each request at its model's prices; the model that took over
        self._done, self._cancel, self._lock = threading.Event(), threading.Event(), threading.Lock()
        self._prepared = threading.Event()   # the workspace is built (or its build failed): ``add_comparison`` waits for it
        self.comparison = None   # ``add_comparison``'s answer once the app's comparison is in the workspace
        self._notice = ""   # one line about the comparison for the lead's next tool result (``_answer``)
        self._started = self._ended = self._clock = time.monotonic()
        threading.Thread(target=self._loop, args=(key, client), name="detailed analysis", daemon=True).start()

    def spent(self) -> float | None:
        """The run's cost so far in US dollars, the first pass's with it; None for a model the app has no prices for."""
        from . import consult
        if consult.price(0, 0, self._model) is None:
            return None
        return self._dollars + ((self._first_pass or {}).get("dollars") or 0.)

    def _cost(self) -> str:
        """The cost so far in words."""
        from . import consult
        spent = self.spent()
        return "cost not known" if spent is None else f"about {consult.money(spent)}"

    def _count(self, final) -> tuple[int, float]:
        """Add one request's tokens and cost, each attempt at the prices of the model that ran it (a declined attempt
        and the fallback that answered are separate entries of ``usage.iterations``); returns the tokens it read and
        its dollars."""
        from . import consult
        usage = getattr(final, "usage", None)
        attempts = [item for item in getattr(usage, "iterations", None) or [] if getattr(item, "type", "") in ("message", "fallback_message")]
        read, dollars = 0, 0.
        for item in attempts or [usage]:
            counts = [getattr(item, name, 0) or 0 for name in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                                                               "cache_read_input_tokens")]
            model = getattr(item, "model", None) or getattr(final, "model", None) or self._model
            cost = consult.price(counts[0], counts[1], model, counts[2], counts[3])
            if cost is None:   # a served name the table lacks: the run's model's prices; a model without prices, nothing
                cost = consult.price(counts[0], counts[1], self._model, counts[2], counts[3]) or 0.
            dollars += cost
            read = counts[0] + counts[2] + counts[3]
            with self._lock:
                self._usage = [total + count for total, count in zip(self._usage, counts)]
        with self._lock:
            self._dollars += dollars
        return read, dollars

    def _say(self, line: str) -> None:
        with self._lock:
            self._lines.append(line)

    def _reached(self, read: int) -> str:
        """Why only the report can be submitted from the next request on ("reached its limit of 400 turns"), "" while
        the run may go on."""
        if len(self._calls) >= self._turns - LAST_CHANCES:
            return f"reached its limit of {self._turns} turns"
        if read > CONTEXT_LIMIT:
            return "neared the model's context limit"
        return ""

    def _loop(self, key, client):
        import shutil
        import tempfile
        from pathlib import Path

        from . import workspace
        from .store import Store
        try:
            if client is None:
                if not key:
                    raise ai_services.Missing("no key")
                client = ai_services.client(key, REQUEST_LIMIT_S, max_retries=2, chosen=self._chosen, model_=self._model)
            self._client = client
            self._say("Preparing the workspace: spectra, signal table, C-H table, LC-MS runs, scheme")
            self.folder = Path(tempfile.mkdtemp(prefix="sh-analysis-"))
            self.folder.rmdir()   # the name only: the workspace made ahead is moved here, or one is built
            with Store(self._path) as store:
                self._built = workspace.take_ahead(store, self.folder)
                if self._built is None:
                    self._built = workspace.build(store, self.folder)
                else:   # the predictor its assign calls use starts now, as build starts it
                    from .adapters.combined import warm
                    from .providers import load_settings
                    warm(load_settings(store).get("nmr_solvent"), providers=("CSP5",))
                self._packets[(str(store.path), store.revision)] = self._built["data"]   # the fixed tools read the same packet
            self._prepared.set()
            self.question = workspace.brief(self._built)
            if self._first_pass:
                (self.folder / REPORT_FILE).write_text(json.dumps(self._first_pass["report"], indent=1, ensure_ascii=False), encoding="utf-8")
                self.question += "\n\n" + second_brief(self._first_pass["report"])
                self._say("Second pass: the questions the first pass left open")
            self._clock = time.monotonic()
            self._timing["read_seconds"] = round(self._clock - self._started, 1)
            self._timing["workspace_seconds"] = self._built.get("seconds")
            if self._resume and self._resume.get("folder"):   # the workspace's files as they were at the saved point
                shutil.copytree(self._resume["folder"], self.folder, dirs_exist_ok=True)
            self._converse(list(self._resume["request"]["messages"]) if self._resume else [{"role": "user", "content": self._first()}])
        except Exception as error:   # said in one sentence by result(); a report submitted is kept
            self._error = error
        finally:
            self._prepared.set()   # a failed build: nothing to add to
            if self._early is not None:   # still working where the run ended without its merge: stopped before its source goes
                self._early.worker.stop()
                self._early.thread.join(STOP_WAIT_S)
            if self.folder is not None:
                from . import consult_tools
                consult_tools.stop_code(self.folder)   # its Python child first, so nothing writes into the folder being removed
                shutil.rmtree(self.folder, ignore_errors=True)
            self._ended = time.monotonic()
            self._done.set()

    def add_comparison(self) -> dict | None:
        """The app's comparison, amounts and balance into this run's workspace, for a run started on the analysis's
        data-first stage (``workspace.add_comparison``): call it on any thread but the
        window's once the analysis has saved them. It waits for the workspace's build and returns its answer, also kept
        as ``comparison``; None when the run ended or its build failed (the folder is gone)."""
        from . import workspace
        from .store import Store
        self._prepared.wait()
        if self._built is None or self._done.is_set():
            return None
        try:
            with Store(self._path) as store:
                self.comparison = workspace.add_comparison(store, self._built)
        except OSError:   # the run ended meanwhile and its folder was removed
            return None
        with self._lock:
            if self.comparison.get("files"):
                self._packets.clear()   # the fixed tools read the packet again, as the comparison left the store
            self._notice = _notice(self.comparison)
        return self.comparison

    def _first(self):
        """The first message: the brief, with the workspace's overview picture of the spectra where it drew one."""
        from pathlib import Path
        drawn = self._built.get("overview")
        if not drawn or not Path(drawn).is_file():
            return self.question
        from . import consult_tools
        picture = base64.b64encode(consult_tools.fit_picture(Path(drawn).read_bytes())).decode()
        blocks = [{"type": "text", "text": self.question}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": picture}}]
        zoom = self._built.get("zoom_grid")
        if self._live_client and zoom and Path(zoom).is_file():
            zpic = base64.b64encode(consult_tools.fit_picture(Path(zoom).read_bytes())).decode()
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": zpic}})
        return blocks

    def _converse(self, messages) -> None:
        """The one conversation, request by request, until the final report is kept, or the model ends without a report
        after it was asked for one (``NO_REPORT``), or the run is cancelled. From the request after a limit is reached
        only the report can be submitted (``LAST_TURN``), for at most ``LAST_CHANCES`` requests."""
        from . import analysis_report
        from . import parallel as structure
        has_roesy = any(str(entry.get("kind") or "").upper() in ("ROESY", "NOESY") for entry in self._built.get("spectra") or [])
        has_maps = any(len(entry.get("isotopes") or []) == 2 for entry in self._built.get("spectra") or [])
        text = method(bool(self._built["lcms"]), bool(self._built["batch"]), has_roesy, has_maps) + (SECOND_METHOD if self._first_pass else "")
        self._system = [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]
        self._offered = offered = tools(self._built, self._parallel)
        if self._parallel:   # the knowns worker starts with the lead's first request, on the settings just made
            structure.begin(self, messages)
        resumed = None   # a saved point's last turn, whose calls are answered before the next request
        if self._resume:
            saved = self._resume["request"]
            if plain(self._system) != saved["system"] or plain(offered) != saved["tools"]:
                raise ValueError("The saved history's system text or tools differ from this code's: its thinking cannot be continued.")
            if messages and messages[-1]["role"] == "assistant":
                resumed = [_Block(item) for item in messages[-1]["content"]]
        last = 0   # the requests that offered only the report
        while not self._cancel.is_set():
            if last >= LAST_CHANCES:
                return
            only = bool(self._stopped or self._asked)
            if resumed is not None:
                content, resumed, read = resumed, None, 0
            else:
                last += only
                final, call, read = self._stream(messages)
                with self._lock:
                    self._calls.append(call)
                self._stop = final.stop_reason
                content = self._content(final)
                said = "".join(block.text for block in content if block.type == "text").strip()
                if said:
                    self._say(said)
                messages.append({"role": "assistant", "content": content})   # its thinking goes back as it came
                if final.stop_reason != "tool_use":
                    if final.stop_reason != "end_turn" or self._report is not None or self._asked:
                        return
                    self._asked = True   # it ended in words without a report: once more, for the report
                    self._say("No report was submitted: the next turn asks for it")
                    messages.append({"role": "user", "content": NO_REPORT})
                    continue
            calls = {block.name for block in content if block.type == "tool_use"}
            if (self._parallel and structure.DELEGATE_TOOL["name"] in calls and self._point("handoff", messages)
                    or analysis_report.SUBMIT_TOOL["name"] in calls and self._point("report", messages)):
                return
            results, kept = [], False
            for block in content:
                if block.type != "tool_use":
                    continue
                if self._cancel.is_set():
                    return
                if block.name == analysis_report.SUBMIT_TOOL["name"]:
                    began, self._steps = time.monotonic(), {}
                    merged = (structure.merge_early(self, block.input)
                              if self._early is not None and self._early.record["merged"] is None else None)
                    answer, failed, final = (*merged, False) if merged else self._submit(block.input)
                    if merged:   # not kept: the lead submits again with the knowns in report.json
                        self._steps["knowns_merged"] = True
                    picture, kept = None, kept or final
                    with self._lock:   # whether the unused-signal answer fired, and what was refused; the report as submitted
                        # and the app's seconds on it (keeping it, checking its unused regions), for the time between submit and the end
                        self._submissions.append({"at_seconds": round(time.monotonic() - self._clock, 1), "turn": len(self._calls),
                                                  "error": failed, "final": final, "answer": answer[:600],
                                                  "seconds": round(time.monotonic() - began, 2), **self._steps})
                elif only:   # the tools list stays as offered: a thinking block is bound to it, and a shorter list was refused (HTTP 400)
                    answer, failed, picture = ONLY_REPORT, True, None
                elif self._parallel and block.name in structure.NAMES:   # the workers run here; the lead waits for them
                    (answer, failed), picture = structure.lead_call(self, messages, content, block), None
                else:
                    answer, failed, picture = self._answer(block, offered)
                results.append({"type": "tool_result", "tool_use_id": block.id, **({"is_error": True} if failed else {}),
                                "content": [{"type": "text", "text": answer}, {"type": "image", "source": {
                                    "type": "base64", "media_type": "image/png", "data": base64.b64encode(picture).decode()}}]
                                if picture is not None else answer})
            if kept:   # the run ends with its report
                return
            stopped = "" if self._stopped else self._reached(read)
            if stopped:
                self._stopped = stopped
                self._say(f"The run {stopped}: writing the report")
                results.append({"type": "text", "text": LAST_TURN})
            messages.append({"role": "user", "content": results})   # every result of one turn in one message

    def _settings(self) -> dict:
        """Every field of the run's requests but the messages: one system text and tools list for the lead and every
        worker (a thinking block is bound to both, ``parallel``)."""
        from . import consult
        # FALLBACKS are what the Models API allows for Fable 5.2: another model gets the API's own default routing
        fallbacks = {"fallbacks": FALLBACKS, "betas": [FALLBACK_BETA]} if self._model == consult.MODEL else {}
        return {"model": self._model, "max_tokens": MAX_TOKENS, "output_config": {"effort": self._effort}, "thinking": THINKING,
                "system": self._system, "tools": self._offered, "tool_choice": {"type": "auto"}, "cache_control": {"type": "ephemeral"},
                **fallbacks}

    def _point(self, point: str, messages) -> bool:
        """At a saved point of the run ("handoff": the lead's first delegate call; "report": its first submit_report),
        hand ``points`` the exact request that continues from it, ``{"point", "at_seconds", "request": _settings() and
        the messages to this turn, as plain JSON}``, and the workspace folder; True when it says to stop the run here."""
        if self._points is None or point in self._passed:
            return False
        self._passed.add(point)
        saved = {"point": point, "at_seconds": round(time.monotonic() - self._clock, 1), "request": plain(dict(self._settings(), messages=messages))}
        if self._points(point, saved, self.folder):
            self._say(f"Stopped at the {point}, as asked")
            self._cancel.set()
            return True
        return False

    def _warm(self, messages, use_id: str) -> dict:
        """One request of no output (``max_tokens`` 0) that writes the cache of ``messages`` (the lead's history to its
        delegate call, whose last block carries a cache breakpoint: ``parallel._shared``) before the workers read it;
        the delegate call's result is a placeholder after the breakpoint, and the request carries no automatic
        breakpoint, which would key the entry to it. ``{"seconds", "cache_write_tokens", "cache_read_tokens",
        "dollars", "error"}``; a refused request is recorded, and the workers then write the cache themselves."""
        from . import parallel as structure
        if self._chosen["provider"] != "anthropic":   # a request of no output is Anthropic's; elsewhere the workers write the cache
            return {"seconds": 0., "error": f"not asked of {self._chosen['name']}"}
        began, request = time.monotonic(), dict(self._settings(), max_tokens=0)
        request.pop("cache_control")
        request["messages"] = list(messages) + [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": use_id, "content": structure.WARMING}]}]
        try:
            final = self._client.beta.messages.create(**request)
        except Exception as error:   # a warming request is help, never a reason to stop the run
            return {"seconds": round(time.monotonic() - began, 1), "error": str(getattr(error, "message", "") or error)[:300]}
        _, dollars = self._count(final)
        usage = final.usage
        return {"seconds": round(time.monotonic() - began, 1), "cache_write_tokens": getattr(usage, "cache_creation_input_tokens", None),
                "cache_read_tokens": getattr(usage, "cache_read_input_tokens", None), "dollars": round(dollars, 4), "error": None}

    def _stream(self, messages, streams: set | None = None, model: str | None = None) -> tuple:
        """One streamed request with the run's settings (``_settings``): (the final message, the call's record, the
        tokens it read), its tokens and cost added to the run's. The stream is held in the run's open streams, and in
        ``streams`` where given, so that a cancel closes it. ``model``: another model for this request (a worker on
        ``parallel.KNOWNS_MODEL``), with the API's default fallbacks: the run's list names models below Fable."""
        asked_at, held = time.monotonic(), [self._streams] + ([streams] if streams is not None else [])
        other = self._chosen["provider"] != "anthropic"   # another service runs every request on its one chosen model
        settings = self._settings() if not model or other else dict(self._settings(), model=model, fallbacks="default")
        import httpx2 as httpx
        retry_delays = (2.0, 5.0, 10.0, 20.0) if self._live_client else (2.0, 5.0)
        for attempt in range(len(retry_delays) + 1):
            try:
                with self._client.beta.messages.stream(**settings, messages=messages) as stream:
                    with self._lock:
                        for open_ in held:
                            open_.add(stream)
                    try:
                        for _ in stream.text_stream:   # the reply is read from the final message; this keeps the stream moving
                            pass
                        final = stream.get_final_message()
                    finally:
                        with self._lock:
                            for open_ in held:
                                open_.discard(stream)
                break
            except Exception as err:
                status_code = getattr(err, "status_code", None) or getattr(err, "status", None)
                err_low = str(err).lower()
                transient = (isinstance(err, httpx.HTTPError)
                             or (isinstance(err, ai_services.ProviderError) and (
                                 err.status is None or err.timed_out
                                 or any(k in err_low for k in ("incomplete chunked", "peer closed", "connection", "timed out", "overloaded"))))
                             or type(err).__name__ in ("APIConnectionError", "APITimeoutError", "RemoteProtocolError", "ReadError")
                             or any(k in err_low for k in ("incomplete chunked", "peer closed connection"))
                             or status_code in (408, 429, 500, 502, 503, 504, 529))
                if not (self._live_client and transient and attempt < len(retry_delays) and not self._cancel.is_set()):
                    raise
                time.sleep(retry_delays[attempt])
        read, dollars = self._count(final)
        return final, {"status": "answered", "model": getattr(final, "model", None) or self._model, "request_id": getattr(stream, "request_id", None),
                       "input_tokens": getattr(final.usage, "input_tokens", None),
                       "output_tokens": getattr(final.usage, "output_tokens", None),
                       "cache_write_tokens": getattr(final.usage, "cache_creation_input_tokens", None),
                       "cache_read_tokens": getattr(final.usage, "cache_read_input_tokens", None),
                       "seconds": round(time.monotonic() - asked_at, 1), "effort": self._effort, "dollars": round(dollars, 4),
                       # the summarized thinking, for whoever reads the record: never shown in the window
                       "thinking_blocks": sum(block.type == "thinking" for block in final.content),   # none, or summaries left empty
                       "thinking": "\n\n".join(getattr(block, "thinking", "") or "" for block in final.content if block.type == "thinking")}, read

    def _content(self, final) -> list:
        """The reply's blocks as they go back into the conversation. A request the model declined was answered by the
        fallback: what the first model wrote before the hand-over (its thinking, its requests for data) is neither run
        nor sent back; the marker stays where it stands. The first hand-over is said once."""
        served = getattr(final, "model", None) or self._model
        marks = [index for index, block in enumerate(final.content) if block.type == "fallback"]
        # another service may name its model otherwise ("openai/gpt-5.5", a dated version): only Anthropic's falls back
        if (marks or served != self._model and self._chosen["provider"] == "anthropic") and not self._fell_back:
            self._fell_back = served
            self._say(f"{ai_services.first(self._name)} declined a request: a fallback model continues the run.")
        return [block for index, block in enumerate(final.content)
                if not marks or index >= marks[-1] or block.type not in ("thinking", "redacted_thinking", "tool_use")]

    def _run(self, ended: bool = False) -> dict:
        """The run's own fields for its record: ``outcome``'s, with its id and whether it has ended. A record saved
        at a submission, while the run goes on, has the status "running" and ``RUNNING`` for its message: the outcome
        is the ended run's, and a run that is closed before its end leaves this record."""
        fields = {key: value for key, value in self.outcome().items() if key not in ("kept", "question")}
        if not ended:
            fields.update(status="running", message=RUNNING)
        if self._first_pass and fields["dollars"] is not None:   # the first pass logged its own cost: this record's is the second pass's, ``first_pass`` beside it
            fields["dollars"] = self._dollars
        return dict(fields, run_id=self._id, ended=ended)

    def _submit(self, given) -> tuple[str, bool, bool]:
        """(what the model is told, whether it failed, whether the run ends with it) for one submit_report call. What
        arrives is kept as ``REPORT_FILE`` in the workspace, so a correction is an edit to it (runs
        that typed the report inline typed it two or three times). A report the app cannot take is refused with the
        reason. One it takes is kept at once and checked (``_closing``): the run goes on while the checks hold open items."""
        from . import analysis_report
        given, refusal = self._read(given)
        if given is None:
            return refusal, True, False
        self._steps["report"] = given
        began = time.monotonic()
        try:
            kept = analysis_report.keep(self._controller, dict(given, run=self._run()), self._listing)
        except (TypeError, ValueError, IndexError, KeyError) as error:   # said to the model, which may submit again
            self._say(f"The report was refused: {error}")
            return str(error), True, False   # it ends with EDIT_REPORT
        with self._lock:
            self._kept, self._report, self._submitted = kept, given, self._submitted + 1
        self._timing.setdefault("report_at", round(time.monotonic() - self._clock, 1))
        answer = (f"Report taken: {_some(kept.get('compounds') or 0, 'compound')}"
                  + (f"; the app could not read the structures of {', '.join(kept['refused'])}" if kept.get("refused") else "") + ".")
        self._steps["keep_seconds"] = round(time.monotonic() - began, 2)
        self._say(answer)
        began = time.monotonic()
        digest = "" if self._stopped else self._closing(given)   # past a limit no code can put it right
        self._steps["checks_seconds"] = round(time.monotonic() - began, 2)
        from .consult_tools import MOST_DETAILED
        if len(digest) > MOST_DETAILED:
            digest = digest[:MOST_DETAILED] + "\n[cut at this length]"
        return (f"{answer}\n\n{digest}\n\n{analysis_report.EDIT_REPORT}", False, False) if digest else (answer + " It is final.", False, True)

    def _read(self, given) -> tuple[dict | None, str]:
        """(the report a submit_report call brings, "") with it kept as ``REPORT_FILE`` in the workspace, or (None, why
        it cannot be read)."""
        from pathlib import Path

        from . import analysis_report
        name = ""
        if isinstance(given, dict) and given.get("file"):
            name = str(given["file"])
            path = self.folder / name
            if Path(name).name != name or not path.is_file():
                return None, f"There is no file {name} in the workspace; write it with run_python. {analysis_report.EDIT_REPORT}"
            self._steps["file"] = name
            try:
                given = json.loads(path.read_text(encoding="utf-8"))
            except ValueError as error:
                return None, f"{name} is not JSON ({error}). {analysis_report.EDIT_REPORT}"
        if not isinstance(given, dict):
            return None, f"The report could not be read as JSON. {analysis_report.EDIT_REPORT}"
        if name != REPORT_FILE:   # typed into the call, or another file: kept as report.json, to be edited from here on
            (self.folder / REPORT_FILE).write_text(json.dumps(given, indent=1, ensure_ascii=False), encoding="utf-8")
        return given, ""

    def _closing(self, report) -> str:
        """The app's checks of a kept report (``closing.checks``) as the digest to answer with, "" when the report is
        final: the first report kept is always answered; a later one is final when nothing holds the run
        (``closing.required``) or it answers none of the earlier round's items (``closing.answered``). The run goes
        on until every item from 50x the noise or 2 % of the free 1H area is answered."""
        from . import closing
        from .store import Store
        try:
            with Store(self._path) as store:
                digest, items = closing.checks(self.folder, report, store, data=self._built["data"], said=self._said)
        except Exception as error:   # a check beside the report, never a reason to lose it: said once, then the report is final
            import traceback
            traceback.print_exc()
            self._steps["checks_error"] = str(error)[:300]
            if self._open is not None:
                return ""
            self._open = []   # the next submission is final
            return (f"The app's checks of the report failed ({str(error)[:200]}); the report is kept. Check it yourself with "
                    "app.coverage(\"report.json\") and submit it again: that submission is final.")
        held = [item for item in items if closing.required(item)]
        done = closing.answered(self._open, items) if self._open is not None else None
        self._steps.update(items=len(items), open=len(held), answered=None if done is None else len(done))
        if not held or (done is not None and not done):
            return ""
        self._open = held
        self._said |= {item["id"] for item in items if not closing.required(item)}
        self._say(f"The app checked the report: {_some(len(held), 'item')} to answer")
        return digest

    def _answer(self, block, offered, folder=None, requests: list | None = None, who: str = "") -> tuple[str, bool, bytes | None]:
        """(what the model is told, whether it failed, a picture to show it) for one call of a data tool: run_python in
        the workspace, a fixed tool through ``consult_tools.answer``. A worker (``parallel``) gives its own folder, its
        record's list of requests and its name for the lines of the run."""
        from . import consult_tools
        picture, began = None, time.monotonic()
        if block.name == "run_python":
            self._say(who + consult_tools.describe(block.name, block.input))
            try:
                answer, failed = consult_tools.run_code(folder or self.folder, (block.input or {}).get("code")), False
            except ValueError as error:   # its error, a timeout or a flood of output: said to the model, which may try again
                answer, failed = f"run_python failed: {error}", True
            picture = consult_tools.take_picture()
        elif block.name in {tool["name"] for tool in offered}:
            self._say(who + consult_tools.describe(block.name, block.input))
            answer, failed = consult_tools.answer(self._path, block.name, block.input, consult_tools.MOST_DETAILED, self._packets)
        else:
            answer, failed = f"There is no tool {block.name}.", True
        characters = len(answer)
        if len(answer) > consult_tools.MOST_DETAILED:
            answer = answer[:consult_tools.MOST_DETAILED] + "\n[cut at this length: print less at a time]"
        with self._lock:
            shown = picture is not None and self._pictures < MOST_PICTURES
            self._pictures += shown
            (self._requests if requests is None else requests).append({"name": block.name, "input": block.input, "error": failed, "answer": answer[:600],
                                   "characters": characters, "picture_bytes": len(picture) if shown else 0,
                                   "seconds": round(time.monotonic() - began, 2)})
        if picture is not None and not shown:
            answer += f"\nNo picture: this run has shown its {MOST_PICTURES} pictures; print the numbers instead."
        if folder is None:   # the lead: the comparison's notice once, after what it asked for
            with self._lock:
                notice, self._notice = self._notice, ""
            answer += notice
        return answer, failed, picture if shown else None

    def cancel(self):
        self._cancel.set()
        with self._lock:
            out = list(self._streams)
        for stream in out:
            try:
                stream.close()
            except Exception:   # it ended meanwhile
                pass

    def ready(self) -> bool:
        return self._done.is_set()

    def progress(self) -> dict:
        """``{"turn", "seconds", "dollars", "lines": what it looked at and said, oldest first, "words": one line
        for a status cell}`` of the run so far."""
        with self._lock:
            lines, working = list(self._lines), self._working and list(self._working)
        ended = (self._ended if self._done.is_set() else time.monotonic()) + ((self._first_pass or {}).get("seconds") or 0.)
        turn = len(self._calls) + (0 if self._done.is_set() else 1)
        stage = ("report kept" if self._done.is_set() and self._report is not None
                 else f"{working[0]} tasks with workers, {working[1]} done" if working
                 else "writing the report" if self._stopped or self._asked else "second pass" if self._first_pass else "")
        return {"turn": turn, "seconds": ended - self._started, "dollars": self.spent(), "lines": lines,
                "words": f"Turn {turn} · {(ended - self._started) / 60:.0f} min · "
                         f"{self._cost() if self._calls else 'nothing spent yet'}"
                         + (f" · {stage}" if stage else "")}

    def _snapshot(self, records):
        """A copy of workers' records (the delegations', the knowns worker's): workers of a cancelled run may still
        write theirs while the run's record is saved, which failed the save; a copy taken while
        one changes is taken again."""
        import copy
        for _ in range(20):
            try:
                with self._lock:
                    return copy.deepcopy(records)
            except RuntimeError:   # a dict or list changed size during the copy
                time.sleep(.01)
        return type(records)()

    def outcome(self) -> dict:
        """The run as it stands (``result``'s dict); final once the run has ended."""
        from . import consult
        cancelled = self._cancel.is_set()
        failed = self._error is not None and not cancelled
        status = ("cancelled" if cancelled else "failed" if failed else "declined" if self._stop == "refusal"
                  else "cut off" if self._stop == "max_tokens" else "stopped" if self._stopped else "finished")
        before = self._first_pass or {}
        own = (self._ended if self._done.is_set() else time.monotonic()) - self._started
        seconds = own + (before.get("seconds") or 0.)
        code = sum(item["name"] == "run_python" for item in self._requests)
        made = (f"{ai_services.first(self._name)} worked {_some(len(self._calls), 'turn')}, ran its own code {_some(code, 'time')} and made "
                f"{_some(len(self._requests) - code, 'other data request')}"
                + (f" in a second pass on what the first pass of {_some(before.get('turns') or 0, 'turn')} left open; both took" if before else " in")
                + f" {seconds / 60:.0f} min, {self._cost()}"
                if self._calls else "No request was answered")
        if self._fell_back:
            made += f"; {self._name} declined a request on the way and a fallback model wrote what followed"
        kept = " It submitted no report." if self._report is None else " Its report is kept."
        message = {"finished": f"{made}.{kept}",
                   "cancelled": f"The full analysis was cancelled. {made}.{kept}",
                   "failed": f"{consult._failure(self._error, self._name, self._chosen['name']).replace('The consultation failed', 'The full analysis failed') if failed else ''}"
                             f" {made}.{kept}".strip(),
                   "declined": f"{ai_services.first(self._name)} declined to continue; the question is not sent again in other words. {made}.{kept}",
                   "cut off": f"{made}. Its last reply was cut off.{kept}",
                   "stopped": f"{made}; it {self._stopped} and was asked for its report.{kept}"}[status]
        built = self._built or {}
        return {
            "status": status, "message": message, "kept": self._kept,
            "turns": len(self._calls), "requests": self._requests, "calls": self._calls, "submissions": self._submissions,
            "seconds": seconds, "model": self._model,
            "input_tokens": self._usage[0] if self._calls else None, "output_tokens": self._usage[1] if self._calls else None,
            "cache_write_tokens": self._usage[2], "cache_read_tokens": self._usage[3], "dollars": self.spent() if self._calls else None,
            "request_id": next((call["request_id"] for call in self._calls if call["request_id"]), None),
            # a second pass's record names the first pass's (its own record, which stays) with what that pass took
            "first_pass": {key: before.get(key) for key in ("record_id", "dollars", "seconds", "turns")} if before else None,
            "question": self.question, "fallback": self._fell_back or None, "delegations": self._snapshot(self._delegations), "small_crude_entries": self._small,
            "early": self._snapshot(self._early.record) if self._early is not None else None,
            "timing": dict(self._timing, ended=round(own - (self._clock - self._started), 1)),   # seconds from the first request
            "workspace": {"bytes": built.get("bytes"), "seconds": built.get("seconds"), "characters": len(self.question or "")},
            # the labels it knew the spectra by: its evidence says "S4; also S3" (``assignments.labelled``)
            "spectra": {item["label"]: item["experiment_id"] for item in (built.get("data") or {}).get("spectra", [])},
            # the API's own reason for a request it would not take, for whoever looks into a failure; it holds no data
            "error": str(getattr(self._error, "message", "") or self._error)[:500] if failed else None}

    def result(self, timeout: float | None = None) -> dict:
        """The outcome, once the run has ended, with the run's own fields saved (``keep`` once more, ``ended`` True): with
        the report when one was submitted, alone for a run that was answered and submitted none. ``timeout``: seconds
        to wait for a cancelled run whose request does not let go (the wait is not repeated)."""
        from . import analysis_report
        if self._outcome is not None:
            return self._outcome
        if not self._done.wait(timeout):
            self._ended = time.monotonic()
        if self._calls:
            try:
                self._kept = analysis_report.keep(self._controller, dict(self._report or {}, run=self._run(ended=True)), self._listing)
            except Exception:   # the record of the last report taken stands; the run's own fields are said in its message
                import traceback
                traceback.print_exc()
        self._outcome = self.outcome()
        return self._outcome


RUNNING = "This report was saved as it was submitted; the run had not ended."   # the message of a record whose run goes on
SENT = ("Sends to your LLM provider, under your key: the reaction scheme, its conditions and your notes, the listed structures, a list of the "
        "experiment's spectra and of the files prepared from them, the app's own tables (the signals picked in the spectra, the "
        "components of the LC-MS runs, how the predicted shifts of the listed structures match), pictures of the 1H spectrum "
        "(the whole of it and close-ups of its multiplets), and what the model's own code prints as it works on "
        "copies of the spectra and runs on this computer: integrals, fitted lines, stretches of the spectra, maxima of the "
        "2D maps, ion traces, and plots it draws; the same of the other reactions when this one is part of a batch (with "
        "their names). Spectrum files and file names stay on this computer.")
# What a run is said to cost before this computer's ledger holds two runs, whose costs are then the range.
GUESS_USD = (5., 6.)
MEASURED = "On Claude Fable 5.2 a full analysis took 11 to 21 minutes and cost about US$5 to 6 a sample"


def estimate() -> dict:
    """What a run may cost, said before it starts as information, not a limit: ``{"low", "high", "words", "basis"}``."""
    from . import consult
    model = ai_services.model(consult.MODEL, role="full")
    rates = consult.PRICES.get(ai_services.base(model))
    if rates is None:
        return {"low": None, "high": None, "words": "an unknown amount",
                "basis": f"The app has no prices for {model}; the service's own page says what it charges."}
    made = [item["dollars"] for item in consult.calls() if item.get("kind") == COST_KIND and item.get("dollars")
            and item.get("model", consult.MODEL) == model]
    low, high = (min(made), max(made)) if len(made) >= 2 else GUESS_USD
    if len(made) < 2 and ai_services.base(model) != consult.MODEL:   # the guess was measured on Fable 5.2: scaled by the output prices
        scale = rates["output"] / consult.PRICES[consult.MODEL]["output"]
        low, high = low * scale, high * scale
    basis = ((f"As {len(made)} earlier full analyses on this computer cost" if len(made) >= 2 else MEASURED)
             + f"; ${rates['input']:g} and ${rates['output']:g} per million tokens in and out, ${rates['cache_read']:.2f} for what a turn "
               f"reads again (checked {rates['checked']}).")
    words = consult.money_range(low, high) if high > low else f"about {consult.money(high)}"
    return {"low": low, "high": high, "words": words, "basis": basis}


def _list(controller, items) -> list:
    """List structures (``{"text", "name", "origin", "note"}``) through the controller, as the workbench's session
    does: their ids, None in the place of one the structure reader refuses."""
    ids = []
    for item in items:
        try:
            with controller.lock, controller.store.transaction():
                candidate = controller.add_structure(item["text"], item["name"], source=item["origin"])
                candidate = controller.store.put("candidate", dict(candidate, included=True, note=item["note"],
                                                                   origin=candidate.get("origin") or item["origin"]))
            ids.append(candidate["id"])
        except Exception:   # a structure the reader cannot take is left out; the others are listed
            ids.append(None)
    return ids


def run(controller, key, progress=None, cancelled=lambda: False, client=None, list_structures=None, code: bool = True,
        parallel: bool = False, points=None, resume=None, started=None) -> dict:
    """One Analysis of the controller's experiment, every timepoint and run in it, from its first request to its saved
    report. It returns when the run has ended, so it is called on a thread or in a process of the caller's.

    ``key``: the Anthropic API key; without one nothing is sent and the status is "failed". No cost cap or time
    limit holds the run: it ends with its report, past ``MOST_TURNS`` or ``CONTEXT_LIMIT``, or when cancelled. ``progress(said)`` is called every
    ``POLL_S`` with ``DetailedAnalysis.progress``'s dict (``words`` is one line for a status cell). ``cancelled()``: asked as often; True stops the run, and a report submitted is kept. ``client``: a
    stand-in for Anthropic's (tests). ``list_structures``: handed to ``analysis_report.keep``. ``code``: the chemist's
    setting for the code tool; the Analysis works through it, so with it off the run fails at once (``CODE_NEEDED``).
    ``parallel``: the parallel structure (``DetailedAnalysis``); the single conversation by default. ``points`` and
    ``resume``: the development harness's (``DetailedAnalysis._point``): ``points(point, saved, folder)`` is called at
    the hand-off and the first report, and stops the run there when it returns True; ``resume`` (``{"point",
    "request", "folder"}``: a saved point with a copy of its workspace folder) continues a run from it, appending to its
    messages with the same system text and tools. ``started(handle)``: called with the run's ``DetailedAnalysis`` as it
    starts, for a caller that adds the app's comparison to its workspace later (``add_comparison``).

    Two passes: the analysis at ``EFFORT``; then, where its report leaves unknowns with candidates or sets
    (``open_questions``), a second run at ``SECOND_EFFORT`` on those alone, whose report replaces the first's and
    whose cost, time and turns include the first's. A second pass that submits no report leaves the first's standing;
    one that is answered nothing (it failed or was cancelled at its first request) keeps no record, and the first
    pass's record, compounds and cost are returned with the second's status and message.

    The report is kept as it is submitted (``analysis_report.keep``: saved, its compounds listed as ``ORIGIN``); the
    comparison is not run here, so the caller analyzes once more when ``added`` is not empty. Returns ``{"status"
    ("finished", "stopped", "cancelled", "cut off", "declined" or "failed"), "message", "error" (the reason a failed
    request gave, else None), "dollars", "turns", "seconds", "record_id" (None when nothing was answered: no record is
    kept), "added" (ids of the structures newly listed), "refused", "compounds", "unexplained"}``."""
    if not code:
        return {"status": "failed", "message": CODE_NEEDED, "error": None, "dollars": None, "turns": 0, "seconds": 0., "record_id": None,
                "added": [], "refused": [], "compounds": 0, "unexplained": 0}
    def one(first=None):
        handle = DetailedAnalysis(controller, key, client=client, list_structures=list_structures, parallel=parallel, points=points,
                                  resume=resume, first=first)
        if started:
            started(handle)
        pause, stopped = threading.Event(), False
        while not handle.ready():
            if cancelled():
                stopped = True
                handle.cancel()
                break
            if progress:
                progress(handle.progress())
            pause.wait(POLL_S)
        outcome = handle.result(STOP_WAIT_S if stopped else None)
        if progress:
            progress(handle.progress())
        return handle, outcome

    handle, outcome = one()
    kept, dollars = outcome["kept"] or {}, outcome["dollars"]
    added, turns = list(kept.get("added") or []), outcome["turns"]
    asked = open_questions(handle._report)
    if outcome["status"] == "finished" and (asked["unknowns"] or asked["sets"]) and not points and not resume and not cancelled():
        handle, outcome = one({"report": handle._report, "record_id": kept.get("record_id"), "dollars": dollars,
                               "seconds": outcome["seconds"], "turns": turns})
        added, turns = added + [item for item in (outcome["kept"] or {}).get("added") or [] if item not in added], turns + outcome["turns"]
        if (outcome["kept"] or {}).get("record_id"):   # else it was answered nothing: the first pass's record and cost are the run's
            kept, dollars = outcome["kept"], outcome["dollars"]
    return {"status": outcome["status"], "message": outcome["message"], "error": outcome["error"], "dollars": dollars,
            "turns": turns, "seconds": outcome["seconds"], "record_id": kept.get("record_id"), "added": added,
            "refused": kept.get("refused") or [], "compounds": kept.get("compounds") or 0, "unexplained": kept.get("unexplained") or 0}


def latest(store) -> dict | None:
    """The newest saved report of this experiment, or None."""
    found = sorted(store.list(KIND), key=lambda record: record.get("created_at") or "")
    return found[-1] if found else None


AMOUNT = re.compile(r"\s*(?:about|approximately|ca\.?|~|\u2248)?\s*(\d+(?:\.\d+)?)(?:\s*(?:to|-|\u2013)\s*(\d+(?:\.\d+)?))?")
WORD_OF = {"certain": "Found", "probable": "Likely", "possible": "Possibly"}   # a recorded compound's confidence, on the word scale
# a sum stated inside an amount's text, as runs wrote it before record_compound had its set fields: "0.3 to 0.5 (sum with
# the other isomer 0.78 to 0.82)". Two or more compounds that state the same sum were measured together.
SUM_WITH = re.compile(r"\(sum with [^)]*?(\d+(?:\.\d+)?)\s*(?:to|-|\u2013)\s*(\d+(?:\.\d+)?)\)")


def amount_range(text) -> tuple[float, float] | None:
    """The number or range an amount starts with ("0.30 to 0.34", "81", "0.04 (0.027 + 0.012)") as (low, high); None
    when it starts with neither (a bound such as "below 0.01" is no amount) or counts hydrogens ("0.026 H": a live run
    gave a set's sum as "7.7 to 8.8 H of pinacolate CH3", and its tile read 8.25 as moles)."""
    found = AMOUNT.match(str(text or ""))
    if not found or re.match(r"\s*H\b", str(text)[found.end():]):   # "7.7 to 8.8 H of its CH3": hydrogens, not moles
        return None
    low = float(found.group(1))
    high = float(found.group(2)) if found.group(2) else low
    return (low, high) if high >= low else None


def _flat(smiles):
    """The canonical SMILES without its stereochemistry, None for one that cannot be read."""
    from rdkit import Chem
    molecule = Chem.MolFromSmiles(str(smiles or ""))
    if molecule is None:
        return None
    Chem.RemoveStereochemistry(molecule)
    return Chem.MolToSmiles(molecule)


def configuration_text(entry: dict) -> str:
    """A recorded compound's configuration as one sentence ("Relative configuration only: NOE between H2 and H5."),
    "" where the report gave none."""
    words = CONFIGURATIONS.get(entry.get("configuration") or "")
    basis = (entry.get("configuration_basis") or "").strip().rstrip(".")
    return f"{words}{': ' + basis if basis else ''}." if words else ""


def recorded_for(entries: dict, smiles):
    """The entry of ``entries`` ({canonical SMILES: entry}) that is the structure ``smiles``: that very structure, else
    the first that is the same compound drawn with more or less of its stereochemistry (the same atoms and bonds, and
    one of the two leaves open only what the other sets, the rest agreeing). A report's compound without
    stereochemistry stands so for each listed stereoisomer, and a drawing that leaves centres open takes the entry
    that sets them. Two structures that set one centre in opposite ways are two compounds. None when no entry is the
    structure."""
    from rdkit import Chem
    if smiles in entries:
        return entries[smiles]
    flat = _flat(smiles)
    if flat is None:
        return None
    mine = Chem.MolFromSmiles(smiles)
    for key, entry in entries.items():
        if _flat(key) == flat:
            other = Chem.MolFromSmiles(key)
            if other.HasSubstructMatch(mine, useChirality=True) or mine.HasSubstructMatch(other, useChirality=True):
                return entry
    return None


NOTE = re.compile(r"\s+\([^()]*\s[^()]*\)")   # a note in brackets that holds a space: "(internal standard)"


def _short(name: str) -> str:
    """A recorded compound's name without the notes the run put in brackets ("Chloroform (residual of the NMR
    solvent)" is "Chloroform"); brackets that are part of the name stay ("Methyl (E)-cinnamate", "Product 2
    (C10H18O), cis"): cutting at the first bracket named two stereoisomers alike and one ester "Methyl"."""
    return NOTE.sub("", name).strip()


def reading(store) -> dict | None:
    """What the newest Analysis concluded of each listed compound, for the rows and the flask to show
    (rows defer to the Analysis); None when no Analysis is saved.

    ``{"record_id", "created_at", "summary", "reference": the id of the listed compound its amounts are a ratio to (the
    one it set to 1), or None, "by": {candidate id: {"word", "why", "said", "name", "key", "amount": (low, high) or
    None, "amount_text", "amount_basis", "covers": how many listed compounds the recorded compound stands for, "set"
    (what groups them), "set_name" (the name the Analysis gave the set, "" for one read from the amounts' text),
    "check" ({"total", "text", "with"}: the total it shares with the named compounds when each has an amount of its own),
    "set_amount": (low, high) or None, "set_word": the set's own word ("" where the report gave none), "medium": a
    solvent, standard or contaminant, "at_most": the most there can be
    where no amount was measured, or None, "claude_word": Claude's own word where the word is the app's rule's}}, "ledger":
    its ledger of signals, "unlisted": [{"name", "amount", "text"}] for the compounds it recorded that are no listed
    structure, and its unknowns as "Unknown: <fragment>" (``unknown`` True, no structure), "balance": its mass balance,
    one line per group}``.

    A listed compound is the Analysis's when it recorded that structure, or the same compound with more or less of
    its stereochemistry drawn (``recorded_for``; one entry without any then stands for each listed stereoisomer:
    ``covers``). Its word is Not found where the Analysis's verdict is absent or it recorded the structure absent
    (``analysis_report``: its ``absent``), else the recorded compound's confidence (certain Found, probable Likely,
    possible Possibly); a compound the Analysis did not examine has no entry and keeps the app's own word. A verdict
    filed "not examined" for a structure the report does record is passed over: records of earlier
    versions compared the drawings to the letter. ``set`` names the compounds the Analysis could not tell apart and
    measured together, with their sum. The reference is the compound the report names its ``unit``, else the one it
    set to 1."""
    from . import sheet

    record = latest(store)
    if record is None:
        return None
    report = record.get("report") or {}
    compounds = report.get("compounds") or []
    exact = {compound["smiles"]: compound for compound in compounds}
    absent = {compound["smiles"]: compound for compound in report.get("absent") or []}   # looked for and not there (``analysis_report``)
    verdicts = report.get("verdicts") or {}
    by_id = {entry["candidate_id"]: entry for entry in verdicts.values() if entry.get("candidate_id")}
    labels = sheet.labels(store)
    found, covered = {}, {}
    for candidate in store.list("candidate"):
        if not candidate.get("included", True):
            continue
        identifier, smiles = candidate["id"], _canonical(candidate.get("smiles"))
        compound = recorded_for(exact, smiles)
        verdict = by_id.get(identifier)
        if verdict is None:   # a report saved before the verdicts carried ids: by label, while the name still says it is that compound
            entry = verdicts.get(labels.get(identifier)) or {}
            if "candidate_id" not in entry and entry.get("name") == (candidate.get("name") or candidate.get("smiles") or ""):
                verdict = entry
        said = (verdict or {}).get("verdict")
        missing = recorded_for(absent, smiles)
        if said == VERDICTS[2] and (compound is not None or missing is not None):
            verdict = said = None
        if said == VERDICTS[1] or compound is None and missing is not None and said in (None, VERDICTS[1]):
            found[identifier] = {"word": "Not found", "why": (verdict or {}).get("basis") or (missing or {}).get("amount_basis") or (missing or {}).get("reason") or "",
                                 "said": "absent", "name": "", "key": "", "amount": None, "amount_text": "", "amount_basis": "", "covers": 1,
                                 "configuration": "",
                                 "set": "", "set_name": "", "set_text": "", "set_amount": None, "set_word": "", "medium": False,
                                 "check": None, "at_most": (missing or {}).get("at_most"), "claude_word": ""}
        elif compound is not None and said in (None, VERDICTS[0]):
            claude = compound.get("claude_confidence") or compound["confidence"]   # the app's rule gives the word; Claude's beside it
            found[identifier] = {"word": WORD_OF[compound["confidence"]], "why": compound.get("reason") or compound.get("forms_by") or "",
                                 "said": compound["confidence"] + (f" by the app's rule, {claude} by the LLM" if claude != compound["confidence"] else ""),
                                 "claude_word": WORD_OF.get(claude, ""),
                                 "name": _short(compound["name"]), "key": compound["smiles"],
                                 "configuration": configuration_text(compound),
                                 "amount": amount_range(compound.get("amount")), "amount_text": compound.get("amount") or "",
                                 "amount_basis": compound.get("amount_basis") or "", "covers": 1, "set": compound.get("set") or "",
                                 "set_name": compound.get("set") or "", "set_text": compound.get("set_amount") or "", "check": None,
                                 "medium": compound.get("role") == MEDIUM_ROLE, "at_most": compound.get("at_most"),
                                 "set_amount": amount_range(compound.get("set_amount")),
                                 # the set's own word; "" in a report saved before sets had a confidence
                                 "set_word": WORD_OF.get(compound.get("set_confidence") or "", "")}
            covered.setdefault(compound["smiles"], []).append(identifier)
    for members in covered.values():
        for identifier in members:
            found[identifier]["covers"] = len(members)
    stated = {}     # compounds with no set of their own whose amounts state the same sum: measured together
    for compound in compounds:
        said = None if compound.get("set") else SUM_WITH.search(compound.get("amount") or "")
        if said:
            stated.setdefault((float(said.group(1)), float(said.group(2))), set()).add(compound["smiles"])
    for (low, high), members in stated.items():
        if len(members) > 1 and high >= low:
            for entry in found.values():
                if entry["key"] in members:
                    entry.update(set=f"sum {low:g} to {high:g}", set_name="", set_amount=(low, high))
    # A set is for compounds nothing tells apart: only their sum is known, and they are shown as one. Where the Analysis
    # gave its members amounts of their own that differ, they are separate compounds that share a signal: each stands
    # for itself, and the shared total is a check on their amounts, not the amount of anything
    # (three such compounds framed as one with their total made no sense).
    groups = {}
    for entry in found.values():
        if entry["set"]:
            groups.setdefault(entry["set"], {})[entry["key"]] = (entry["amount"], entry["name"])
    for name, members in groups.items():
        if len({amount for amount, _name in members.values()}) > 1:
            for entry in found.values():
                if entry["set"] == name:
                    entry.update(check={"total": entry["set_amount"], "text": entry["set_text"],
                                        "with": [other for key, (_amount, other) in members.items() if key != entry["key"]]},
                                 set="", set_name="", set_text="", set_amount=None, set_word="")
    # what the Analysis recorded and the app does not list (a solvent, standard or contaminant is recorded, never listed:
    # ``keep``): named with the medium in the flask, where the reaction solvent of a live run was missing
    unlisted = [{"name": _short(compound["name"]), "amount": amount_range(compound.get("amount")),
                 "text": compound.get("amount") or ""} for compound in compounds if compound["smiles"] not in covered]
    unlisted += [{"name": f"Unknown: {item['fragment']}", "amount": amount_range(item["amount"]), "text": item["amount"], "unknown": True}
                 for item in report.get("unknowns") or []]   # no structure is drawn for an unknown
    # the compound the amounts are moles per mole of: the one the report names its unit, else the one set to 1
    named = next((compound["smiles"] for compound in compounds if report.get("unit") and compound["name"].lower() == report["unit"].lower()), None)
    unit = [identifier for identifier, entry in found.items() if entry["amount"] == (1., 1.)]
    stated = [identifier for identifier in unit if found[identifier]["key"] == named or "set to 1" in found[identifier]["amount_basis"].lower()]
    return {"record_id": record["id"], "created_at": record.get("created_at") or "", "summary": report.get("summary") or "",
            "reference": stated[0] if stated else unit[0] if len(unit) == 1 else None, "by": found, "ledger": report.get("ledger") or [],
            "unlisted": unlisted, "balance": [item["text"] for item in (report.get("notes") or {}).get("mass balance") or []]}


def _hydrogens_of(row) -> float | None:
    """A ledger row's size in hydrogens of the app's unit, None where the app measured no amounts ("% of the largest")."""
    import re
    found = re.fullmatch(r"([\d.eE+-]+) H", str(row.get("size") or ""))
    return float(found.group(1)) if found else None


def _credit_limits(report: dict, rows: list[dict]) -> dict:
    """``{compound name: (the most hydrogens one signal of it may hold, its amount as written)}``, in the unit of the
    ledger's sizes: its recorded amount (the upper end) times its largest set of equivalent hydrogens times
    ``CREDIT_TIMES``. The ledger's unit and the run's are tied by the compounds the run is certain of (the middle
    ratio of at least three). Empty with fewer, or where the ledger's sizes are not hydrogens. On one vial a compound recorded at 0.01 to 0.05 was credited signals of 0.6
    and 0.9 H, which were two other compounds'."""
    from rdkit import Chem

    from . import equivalence

    def largest(smiles):
        mol = Chem.MolFromSmiles(str(smiles or ""))
        if mol is None:
            return 0
        counts = {}
        for atom, rank in zip(mol.GetAtoms(), equivalence.ranks(mol)):
            if atom.GetAtomicNum() == 6:
                counts[rank] = counts.get(rank, 0) + atom.GetTotalNumHs()
        return max(counts.values(), default=0)

    held = {}
    for row in rows:
        size = _hydrogens_of(row)
        if row["state"] == "explained" and row["note"] == "recorded by the run" and size:
            held.setdefault(row["by"], []).append(size)
    # hydrogens of the ledger's unit per hydrogen of a mole in the run's unit: for each certain compound its largest
    # credited signal over its amount times its largest set of equivalent hydrogens; the middle one of at least
    # three stands (one compound's largest signal may lie under the solvent, and a signal may be read in parts)
    ratios = []
    for compound in report.get("compounds", []):
        amount, most = amount_range(compound.get("amount")), largest(compound.get("smiles"))
        if (compound.get("confidence") == "certain" and compound.get("role") != MEDIUM_ROLE and amount and amount[1] > 0 and most
                and held.get(compound["name"])):   # a solvent's own lines are the app's; the run is credited only its satellites
            ratios.append(max(held[compound["name"]]) / ((amount[0] + amount[1]) / 2 * most))
    if len(ratios) < 2:
        return {}
    scale = sorted(ratios)[len(ratios) // 2]
    limits = {}
    for compound in report.get("compounds", []):
        amount, most = amount_range(compound.get("amount")), largest(compound.get("smiles"))
        if amount and amount[1] > 0 and most:
            limits[compound["name"]] = (amount[1] * most * scale * CREDIT_TIMES, str(compound.get("amount")))
    return limits


LEDGER_PPM = .03   # an open 1H signal this close to a signal of the Analysis's ledger is that signal (composition.MERGE_PPM)


def still_open(ledger: list[dict], signals: list[dict]) -> list[dict]:
    """The app's open signals (``composition.open_signals``) once an Analysis has gone through the spectrum: a 1H signal
    its ledger explains is no longer open (a compound's signals stood in the open list beside its row, which read
    Found); one it left unexplained says what the Analysis made of it. Signals of other spectra, and 1H signals the
    ledger does not hold, stay as the app has them."""
    places = []
    for entry in ledger:
        try:
            places.append((float(entry.get("ppm")), entry))
        except (TypeError, ValueError):
            continue
    kept = []
    for item in signals:
        ppm = item["signal"]["ppm"]
        near = min(places, key=lambda place: abs(place[0] - ppm), default=None) if item["kind"] == "1H" else None
        if near is not None and abs(near[0] - ppm) <= LEDGER_PPM:
            if near[1].get("state") == "explained":
                continue
            if near[1].get("note"):
                item = dict(item, text=f"The full analysis: {near[1]['note']}")
        kept.append(item)
    return kept


def unit(told: dict, wanted=()) -> dict | None:
    """The compound an Analysis's amounts are shown relative to, ``{"id", "factor", "by"}``: the first of ``wanted``
    (the chemist's choice, then the declared internal standard) that the Analysis gave an amount, else the compound the
    Analysis itself set to 1 (the default is what looks like a standard); None when there is none.
    ``factor`` is what its amounts are multiplied by."""
    for place, identifier in enumerate([*wanted, told["reference"]]):
        amount = (told["by"].get(identifier) or {}).get("amount") if identifier else None
        if amount and amount[0] > 0 and told["by"][identifier]["covers"] == 1:
            return {"id": identifier, "factor": 2. / (amount[0] + amount[1]), "by": "chosen" if place < len(wanted) else "analysis"}
    return None


def lead_result(result: dict | None, told: dict | None, shown: dict | None, names: dict | None = None, identifier: str = "") -> dict | None:
    """A compound's result as the screens show it once an Analysis has judged the experiment (rows
    defer to the Analysis). ``told`` is the compound's entry of ``reading``, ``shown`` the unit (``unit``).

    With an entry, the word, state and reason are the Analysis's, marked ``source`` consult.SOURCE_ANALYSIS, and the
    app's own are kept (``rule_word``, ``rule_state``, ``rule_reason``, ``rule_ratio``). Its amount, in the unit, is
    the ratio where the entry stands for this compound alone; for stereoisomers one entry covers, and always for the
    flask, it is in ``analysis`` (``{name, key, low, high, covers, set, set_low, set_high, set_word, set_state, how, place}``; ``place``
    orders the flask's rows: the unit (``identifier`` is it), the compounds, the medium). ``shared`` (``{ratio, low,
    high}``, else None) is the one amount this structure shares with others: its set's sum, or its entry's amount where
    that stands for its stereoisomers together. ``at_most``: the entry's bound in the unit, where it gave no amount
    (shown as "below"), else None. Without an
    entry the result is the app's, but while a unit is shown its ratio is taken out (kept as ``rule_ratio``): the app's
    own amounts are relative to another compound's measurement, and one table holds one unit."""
    from . import consult

    if result is None:
        return None
    if told is None:
        if shown is None or result.get("ratio") is None:
            return result
        return dict(result, rule_ratio=result["ratio"], ratio=None, low=None, high=None, ratio_signals=[], ratio_reference=None,
                    ratio_text="The full analysis gave this compound no amount, and the amounts shown are the full analysis's. "
                               f"The app's own measurement: {result['ratio']:.2f} in its own unit.")
    factor = shown["factor"] if shown else None
    name = (names or {}).get(shown["id"], "the reference") if shown else ""

    def scaled(amount):
        return (None, None) if amount is None or factor is None else (amount[0] * factor, amount[1] * factor)

    low, high = scaled(told["amount"])
    set_low, set_high = scaled(told["set_amount"])
    # the most there can be, where the Analysis measured no amount: the row shows that bound and no amount
    bound = told["at_most"] * factor if told.get("at_most") is not None and low is None and factor is not None else None
    how = (f"by the full analysis: {told['amount_text']}, {told['amount_basis']}".rstrip(", ") if told["amount_text"] else
           f"by the full analysis: at most {bound:.2g}" if bound is not None else "")
    if how and factor not in (None, 1.):
        how += f"; shown here per {name}"
    check = told.get("check")
    if check and check["with"]:   # the signal it shares with other compounds: a check on their amounts, said with them
        total = scaled(check["total"])
        size = (f"{total[0]:.2f}" + (f" to {total[1]:.2f}" if total[1] - total[0] >= .01 else "")) if total[0] is not None else check["text"]
        how += (". " if how else "") + (f"It shares a signal with {' and '.join(check['with'])}: together they come to {size}, "
                                        "a check on their amounts and not the amount of any one of them")
    alone = told["covers"] == 1 and low is not None
    # one amount for several structures: a set's sum, else the amount one entry gives its stereoisomers together
    whole = (set_low, set_high) if set_low is not None else (low, high) if told["covers"] > 1 and low is not None else None
    together = "" if told["covers"] == 1 else " The amount is for its listed stereoisomers together."
    rule = result["word"] + (f", {result['reason']}" if result.get("reason") else "")
    said = f"The full analysis ({told['said']}): {told['why']}".rstrip(": ")
    if told.get("configuration"):
        said = said.rstrip(".") + ". " + told["configuration"]
    return dict(result, source=consult.SOURCE_ANALYSIS, word=told["word"], state=consult.judged_state(told["word"]),
                reason=said + f" {consult.SOURCE_RULE[:1].upper()}{consult.SOURCE_RULE[1:]}: {rule}",
                rule_word=result["word"], rule_state=result["state"], rule_reason=result.get("reason", ""), rule_ratio=result.get("ratio"),
                ratio=(low + high) / 2 if alone else None, low=low if alone else None, high=high if alone else None, ratio_signals=[], at_most=bound,
                ratio_text=(how[:1].upper() + how[1:] + "." + together) if how else "",
                ratio_reference={"id": shown["id"], "by": shown["by"], "source": "analysis"} if shown and low is not None else None,
                analysis={"name": told["name"], "key": told["key"], "low": low, "high": high, "covers": told["covers"], "set": told["set"],
                          "set_name": told["set_name"], "set_text": told["set_text"], "set_word": told["set_word"],
                          "set_state": consult.judged_state(told["set_word"]) if told["set_word"] else "", "text": told["amount_text"],
                          "set_low": set_low, "set_high": set_high, "how": how,
                          "place": 0 if shown and shown["id"] == identifier else 2 if told["medium"] else 1},   # the unit first, the medium last
                shared=None if whole is None else {"ratio": (whole[0] + whole[1]) / 2, "low": whole[0], "high": whole[1]},
                analysis_note=f"The full analysis: {told['word']} ({told['said']}). {consult.SOURCE_RULE[:1].upper()}{consult.SOURCE_RULE[1:]}: {result['word']}.")


def check_line(state: str) -> str:
    """What the app's comparison makes of a compound the detailed analysis asserts, from the comparison's current
    state for it ("" while its result is stale or it was never compared), said with that state's word."""
    if state in ("", "not_checked"):
        return NOT_COMPARED
    return f"{WORDS[state]} by the app's check" if state in SUPPORTED else f"{NOT_CONFIRMED} ({WORDS[state]})"
