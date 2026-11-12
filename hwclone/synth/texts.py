"""Small built-in text banks used by the synthetic data generators (original sentences)."""

from __future__ import annotations

SENTENCES = [
    "The quick brown fox jumps over the lazy dog while the river keeps flowing past.",
    "Every morning she walked along the quiet harbor and counted the small white boats.",
    "A good notebook is a patient friend that never interrupts your half finished thoughts.",
    "Rain tapped softly on the window as the kettle began its slow familiar song.",
    "Please remember to bring two pencils, a ruler, and a clean sheet of paper tomorrow.",
    "The old library smelled of dust and cedar, and every shelf leaned toward the light.",
    "We measured the length of the table three times and still got three different answers.",
    "Writing by hand slows the mind just enough for the right words to arrive.",
    "Zebras, quokkas, and jaguars were drawn in careful pencil across the margin of the page.",
    "He folded the map along its worn creases and tucked it beside the thermos.",
    "Small steady habits, repeated daily, build skills that sudden bursts of effort cannot.",
    "The experiment began at noon, and by evening the results looked surprisingly consistent.",
    "A violet sky stretched over the valley while the first lanterns flickered on below.",
    "Could you please explain why the second sample behaved so differently from the first?",
    "Fresh bread, ripe pears, and a jar of honey were waiting on the wooden bench.",
    "The train from the north arrives at seven fifteen, but it is often a little late.",
    "Quietly the gardener pruned the roses, humming a tune nobody else remembered.",
    "Numbers can describe a pendulum, yet only a hand can show how it feels to swing.",
    "Between the lines of every letter lives a rhythm that belongs only to the writer.",
    "Keep the pen light, let the wrist move freely, and the words will find their shape.",
    "Windows were open, curtains drifted, and somewhere a radio played an unhurried waltz.",
    "My neighbor grows tomatoes on the balcony and shares the extras with everyone upstairs.",
    "The committee reviewed the proposal carefully before approving a modest first budget.",
    "Long shadows crossed the playground as the last children wandered slowly toward home.",
    "Jumping from stone to stone, the boy crossed the shallow stream without wetting his shoes.",
    "Each experiment should be repeated, recorded, and compared against a fair reference.",
    "Thunder rolled across the hills, and the dog hid beneath the kitchen table again.",
    "Coffee cooled beside the keyboard while the draft grew one patient paragraph at a time.",
    "A clear diagram often explains in a moment what a page of prose struggles to say.",
    "Winter arrived quickly that year, painting the fences white before anyone was ready.",
]

MATH = [
    r"x^2 + 3x - 5 = 0",
    r"\alpha + \beta = \gamma",
    r"\frac{a}{b} = c",
    r"E = mc^2",
    r"\sqrt{x+1} \geq 2",
    r"\int_0^1 x^2 dx = \frac{1}{3}",
    r"\sum_{i=1}^{n} i = \frac{n(n+1)}{2}",
    r"a_1 + a_2 \leq b",
    r"A = \pi r^2",
    r"\theta \approx 0.5",
    r"2 \times 3 = 6",
    r"\sin \theta = \frac{y}{r}",
    r"F = ma",
    r"V = I R",
    r"\Delta x \neq 0",
    r"\lambda = \frac{h}{p}",
    r"e^{i\pi} + 1 = 0",
    r"\omega = 2 \pi f",
]

FREE = [
    "notes for later: buy paper and check the plotter pen",
    "meeting at ten, bring the laptop and the blue folder",
    "ideas: draw a circuit, plot a sine, write a short letter",
    "this is just a quick scribble to test how my handwriting looks",
]

CIRCUIT_PARTS = ["resistor", "inductor", "capacitor", "diode", "led", "lamp"]
GRAPH_CURVES = ["sin", "parabola", "exp", "line"]
