"""Example models offered in the web page's menu."""

from .validation import BIRTH_DEATH_TEXT, O2_NONLINEAR_TEXT, REFERENCE_MODEL_TEXT, V5_MODEL_TEXT

GENE_EXPRESSION = """\
# Gene expression: mRNA (M) is transcribed, then translated into protein (P).
# A drug that blocks transcription is added at t = 100.
transcription: -> M; kt
translation: M -> M + P; kp
mRNA_decay: M -> ; dm
protein_decay: P -> ; dp

M = 0
P = 0

kt = 2
kp = 5
dm = 0.2
dp = 0.05

at time > 100: kt = 0
"""

DIMERIZATION = """\
# Two monomers (A) bind to form a dimer (D); the dimer can fall apart again.
# When the dimer first exceeds 40 molecules, monomer production is switched off.
make_A: -> A; ks
bind: 2 A -> D; kb
unbind: D -> 2 A; ku
A_decay: A -> ; kd

A = 0
D = 0

ks = 5
kb = 0.002
ku = 0.05
kd = 0.02

at D > 40: ks = 0
"""

EXAMPLES = {
    "Assignment example (6 reactions)": REFERENCE_MODEL_TEXT,
    "Birth–death (Poisson steady state)": BIRTH_DEATH_TEXT,
    "Birth–death, all A removed at t = 20": V5_MODEL_TEXT,
    "Gene expression with a drug at t = 100": GENE_EXPRESSION,
    "Dimerization with a feedback switch": DIMERIZATION,
    "A + B annihilation (noise shifts the mean away from the ODE)": O2_NONLINEAR_TEXT,
}
