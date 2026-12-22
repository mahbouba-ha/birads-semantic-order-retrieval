"""Files that the PAA submission guidelines ask for in addition to the manuscript, built from the generated main.tex.

  python manuscript/build_submission_extras.py            (after build_manuscript.py)

Writes manuscript/submission_extras/:
  title_page.tex / title_page.pdf   separate title page: title, authors, affiliations, corresponding author's e-mail,
                                    acknowledgements and the Declarations, copied verbatim from main.tex
  Fig1.eps                          the TikZ overview figure (vector), compiled stand-alone with the equation numbers
                                    of main.aux
  Fig2.tif                          the image figure (halftone with lettering: combination art, 600 dpi, RGB 8 bit)
  Fig3.eps, Fig4.eps                the result figures (vector, fonts embedded)
Nothing here is computed: the text and the figures are those of the built manuscript.
"""
import re
import shutil
import subprocess
from pathlib import Path

M = Path(__file__).resolve().parent
SUB = M / "submission"
OUT = M / "submission_extras"


def block(t, start, end):
    i = t.index(start); j = t.index(end, i)
    return t[i:j]


def title_page(t):
    title = re.search(r"\\title\[[^\]]*\]\{(.+?)\}\n", t).group(1)
    front = block(t, r"\author*[", r"\abstract{")
    authors = re.findall(r"\\author\*?\[([\d,]+)\]\{\\fnm\{([^}]*)\} \\sur\{([^}]*)\}\}", front)
    affils = re.findall(r"\\affil\*?\[(\d)\]\{(.+)\}\n", front)
    email = re.search(r"\\email\{([^}]*)\}", front).group(1)
    clean = lambda a: re.sub(r"\\(orgdiv|orgname|orgaddress|city|country|street|postcode)\{", "{", a).replace("{", "").replace("}", "")
    auth = ", ".join(f"{f} {s}\\textsuperscript{{{n}}}" + ("\\textsuperscript{*}" if n.startswith("1") else "") for n, f, s in authors)
    aff = "\n".join(f"\\noindent\\textsuperscript{{{n}}}{clean(a)}\\par" for n, a in affils)
    ack = block(t, r"\bmhead{Acknowledgements}", r"\begin{itemize}")
    tail = t[t.index(r"\bmhead{Acknowledgements}"):]
    decl = block(tail, r"\begin{itemize}", r"\end{itemize}") + r"\end{itemize}"
    aux = (SUB / "main.aux").read_text()
    cites = lambda x: re.sub(r"\\cite\{([^}]+)\}", lambda m: "[" + ", ".join(re.search(r"\\bibcite\{" + re.escape(k.strip()) + r"\}\{(?:\{)?(\d+)", aux).group(1) for k in m.group(1).split(",")) + "]", x)
    ack, decl = cites(ack), cites(decl)
    return rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[T1]{{fontenc}}\usepackage{{lmodern}}\usepackage[utf8]{{inputenc}}\usepackage[margin=25mm]{{geometry}}\usepackage{{hyperref}}
\newcommand{{\bmhead}}[1]{{\par\medskip\noindent\textbf{{#1}}\ }}
\begin{{document}}
\noindent\textbf{{Title page}} \hfill \emph{{Pattern Analysis and Applications}}\par\bigskip
{{\Large\bfseries {title}\par}}\bigskip
\noindent {auth}\par\medskip
{aff}
\medskip\noindent\textsuperscript{{*}}Corresponding author. E-mail: \href{{mailto:{email}}}{{{email}}}\par
\medskip\noindent ORCID: entered for each author in the submission system.\par
{ack}
{decl}
\end{{document}}
"""


def fig1(t):
    tikz = block(t, r"\begin{tikzpicture}", r"\end{tikzpicture}") + r"\end{tikzpicture}"
    aux = (SUB / "main.aux").read_text()
    for lab in re.findall(r"\\ref\{(eq:[^}]+)\}", tikz):
        num = re.search(r"\\newlabel\{" + re.escape(lab) + r"\}\{\{(\d+)\}", aux).group(1)
        tikz = tikz.replace(r"\ref{" + lab + "}", num)
    pre = block(t, r"\usepackage{tikz}", r"\begin{document}")
    pre = "\n".join(line for line in pre.splitlines() if line.startswith((r"\usepackage", r"\usetikzlibrary")))
    return (r"\documentclass[border=2pt]{standalone}" + "\n\\usepackage{amsmath,amssymb}\n" + pre +
            "\n\\makeatletter\\renewcommand\\small{\\@setfontsize\\small\\@ixpt{11}}\\makeatother\n"   # sn-jnl's \small (9 pt)
            "\\begin{document}\n" + tikz + "\n\\end{document}\n")


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{cmd[0]} failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")


def main():
    t = (SUB / "main.tex").read_text()
    OUT.mkdir(exist_ok=True)
    (OUT / "title_page.tex").write_text(title_page(t)); run(["pdflatex", "-interaction=nonstopmode", "title_page.tex"], OUT)
    (OUT / "fig1_standalone.tex").write_text(fig1(t)); run(["pdflatex", "-interaction=nonstopmode", "fig1_standalone.tex"], OUT)
    run(["pdftops", "-eps", "fig1_standalone.pdf", "Fig1.eps"], OUT)
    figs = {f: re.search(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}[^\n]*\n\\caption\{[^\n]*\\label\{" + f + r"\}", t) for f in ("fig:examples", "fig:fidelity", "fig:withintie")}
    src = {k: SUB / v.group(1) for k, v in figs.items()}
    run(["pdftoppm", "-r", "600", "-tiff", "-tiffcompression", "lzw", "-singlefile", str(src["fig:examples"]), str(OUT / "Fig2")], OUT)
    run(["pdftops", "-eps", str(src["fig:fidelity"]), str(OUT / "Fig3.eps")], OUT)
    run(["pdftops", "-eps", str(src["fig:withintie"]), str(OUT / "Fig4.eps")], OUT)
    for f in OUT.glob("*"):
        if f.suffix in (".aux", ".log", ".out") or f.name.startswith("fig1_standalone"):
            f.unlink()
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    shutil.which("pdftops") or SystemExit("poppler-utils needed")
    main()
