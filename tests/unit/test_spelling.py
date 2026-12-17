"""Words for people use the American spelling "analyze"."""
import io
from pathlib import Path
import re
import tokenize

ROOT = Path(__file__).resolve().parents[2]
BRITISH = re.compile(r"\b[Aa]nalys(e|ed|ing|er|ers)\b")    # "analyses", the plural of analysis, is both
WORDS = (tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING))   # an f-string's words arrive apart from Python 3.12 on


def test_no_british_spelling_of_analyze_in_words_for_people():
    """Every string of the app with a space or a capital letter in it (a sentence, a label), and the user guide and
    README. A string that is one lower-case word is a key of a record or a command's name, and may keep its spelling."""
    found = []
    for path in sorted((ROOT / "src" / "reactionnmr").rglob("*.py")):
        for token in tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline):
            if token.type in WORDS and BRITISH.search(token.string):
                bare = token.string.strip("\"'rbfuRBFU")
                if " " in bare or not bare.islower():
                    found.append(f"{path.relative_to(ROOT)}:{token.start[0]} {token.string[:80]}")
    guide = sorted((ROOT / "src" / "reactionnmr" / "user_guide").glob("*.html"))
    for path in (ROOT / "README.md", *guide):
        found += [f"{path.relative_to(ROOT)}: {match.group(0)}" for match in BRITISH.finditer(path.read_text(encoding="utf-8"))]
    assert found == []
