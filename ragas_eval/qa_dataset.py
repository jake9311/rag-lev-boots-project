"""
Stage 1 — curated ground-truth question/answer pairs for the Lev-Boots RAG
evaluation script (RAGAS-style).

Each entry's `answer` is written to be fully supported by the `source_quote`
taken verbatim from the knowledge base (PDFs / articles), so it can be
reviewed for accuracy before being used in later stages (embedding +
comparison against the live RAG system).
"""

QA_PAIRS = [
    {
        "id": 1,
        "question": "What is the Aetheric Field Generator (AFG) and how does it produce lift?",
        "answer": (
            "The AFG is the component housed in the sole of the LevBoot that produces "
            "Localized Gravitational Reversal. It passes high-frequency, modulated current "
            "through the Stabilized Coil Array (SCA), made of a dysprosium alloy, which "
            "generates a controlled, repulsive perturbation in the local spacetime/quantum "
            "field directly beneath the wearer, creating a force vector opposite to gravity."
        ),
        "source": "Research Paper - Gravitational Reversal Physics.pdf (sections 2.1-2.1)",
        "source_quote": (
            "The AFG is housed within the sole of the LevBoot and is the critical component "
            "responsible for LGR. ... The Stabilized Coil Array (SCA): This array utilizes "
            "proprietary dysprosium alloy wiring... This perturbation is structured to yield "
            "a controlled repulsive force directly beneath the wearer, effectively creating an "
            "anti-gravity zone."
        ),
    },
    {
        "id": 2,
        "question": "How long could the original LV-1 \"Daedalus\" prototype hover, and why was it so limited?",
        "answer": (
            "The LV-1 \"Daedalus\" prototype could sustain only about 4.5 minutes of stable "
            "hover. This was because it relied on early, low-density lithium-sulfur / lithium "
            "polymer battery cells that could not supply enough power for longer operation."
        ),
        "source": (
            "White Paper - The Development of Localized Gravity Reversal Technology.pdf (1.2); "
            "corroborated by the OpEd PDF and article-1_military-deployment-report"
        ),
        "source_quote": (
            "Initial field tests utilizing first-generation, low-density lithium polymer "
            "battery packs allowed for a maximal sustained, stable hover time of only 4.5 "
            "minutes at an altitude of 2 meters."
        ),
    },
    {
        "id": 3,
        "question": "What is the civilian altitude limit (the \"Aetheric Cap\"), and what incident led to it being implemented?",
        "answer": (
            "Civilian LevBoots are hard-capped at 30 meters by non-bypassable firmware. This "
            "cap was implemented after a military LV-2 \"Nomad\" operator disabled the soft "
            "altitude limit, ascended past 100 meters, and blacked out from hypoxia; the "
            "Triple-Redundant Auto-Land System (TRAS) saved him, and the incident led directly "
            "to the mandatory 30-meter cap on all civilian models."
        ),
        "source": (
            "White Paper...pdf (3.3) and Research Paper...pdf (3.2/5); "
            "corroborated by article-1_military-deployment-report"
        ),
        "source_quote": (
            "Civilian commercial models (LV-4) are hard-capped at 30 meters via non-modifiable, "
            "cryptographically signed firmware (the \"Aetheric Cap\")... An operator... manually "
            "overrode the soft altitude warning and ascended beyond 100 meters, blacking out due "
            "to hypoxia."
        ),
    },
    {
        "id": 4,
        "question": "What two conditions trigger the Triple-Redundant Auto-Land System (TRAS), and at what rate does it bring the user down?",
        "answer": (
            "TRAS activates when the user's angular tilt exceeds 35 degrees (loss of balance) "
            "or when user input ceases (indicating loss of consciousness), or when main AFG "
            "power fails. Once triggered, it initiates a controlled descent at a fixed rate of "
            "0.5 m/s."
        ),
        "source": "Research Paper - Gravitational Reversal Physics.pdf (section 4)",
        "source_quote": (
            "1. Exceeding 35° Tilt: Indicates loss of user control/balance... 2. User Input "
            "Cessation: Detected via proprietary biometric sensors (loss of consciousness/"
            "blackout)... The standard TRAS descent rate is strictly capped at 0.5 m/s."
        ),
    },
    {
        "id": 5,
        "question": "How long is the mandatory balance training curriculum for new users, and what system reduced it from its original duration?",
        "answer": (
            "New users must complete a 12-hour mandatory balance training curriculum. This was "
            "reduced from an original 40 hours of intensive simulator training thanks to the "
            "Inertial Dampening System (IDS), which continuously corrects the wearer's balance."
        ),
        "source": "White Paper - The Development of Localized Gravity Reversal Technology.pdf (2.1)",
        "source_quote": (
            "Initial simulator testing showed operators required an average of 40 hours of "
            "intensive simulator training... This active compensation system reduced the "
            "practical training time required for basic proficiency... from 40 hours to a "
            "manageable 12 hours."
        ),
    },
    {
        "id": 6,
        "question": "By how much was LevBoot noise output reduced, and what engineering change achieved it?",
        "answer": (
            "Noise output was reduced by 45%, from a peak of about 95 dB down to roughly 52 dB. "
            "This was achieved by redesigning the MTVS boosters with acoustic dampeners "
            "(tuned Helmholtz resonators around each impeller duct) and optimizing impeller "
            "geometry."
        ),
        "source": "White Paper - The Development of Localized Gravity Reversal Technology.pdf (3.1)",
        "source_quote": (
            "Civilian LV-4 models were subsequently redesigned with advanced acoustic "
            "dampeners—specifically, a tuned Helmholtz resonator surrounding each impeller "
            "duct—and impeller geometry optimization. This resulted in a measured 45% "
            "reduction in decibel output (to approximately 52 dB at 1 meter)."
        ),
    },
    {
        "id": 7,
        "question": "How did the price of civilian LevBoots change between their initial commercial rollout and 2040?",
        "answer": (
            "Civilian LevBoots initially cost over $35,000 per pair. By 2040, thanks to "
            "efficiency gains in AFG coil manufacturing, the price dropped to under $4,500."
        ),
        "source": "OpEd - A Revolution at Our Feet.pdf; corroborated by White Paper...pdf (4.2)",
        "source_quote": (
            "When the first commercial LV-4 models appeared, priced in the realm of expensive "
            "sports cars—over $35,000... the price plummeted to under $4,500 by 2040."
        ),
    },
    {
        "id": 8,
        "question": "What efficiency gain did industrial LevBoots (LV-C / LV-3) bring to high-bay warehouse racking access?",
        "answer": (
            "Industrial LevBoots reduced the time required to access high-bay warehouse "
            "racking (up to 15-20 meters high) by an average of 78% compared to conventional "
            "methods like forklifts and scissor lifts."
        ),
        "source": "article-4_warehousing; corroborated by White Paper...pdf (4.1) and OpEd PDF",
        "source_quote": (
            "In a benchmark test comparing human-guided forklift retrieval (Level 3 racking, "
            "12 meters height) versus LV-C retrieval, the LevBoots reduced the total cycle time "
            "by an average of 78%."
        ),
    },
    {
        "id": 9,
        "question": "What caused the military over-ascent incident with the LV-2 \"Nomad\", and how was the soldier saved?",
        "answer": (
            "A soldier authorized to disable the soft altitude cap for atmospheric testing "
            "ascended past 100 meters, and dropping oxygen levels caused hypoxia and loss of "
            "consciousness. The TRAS detected the loss of consciousness (user input cessation), "
            "took over on independent backup power, and brought the soldier down safely at a "
            "controlled 0.5 m/s descent rate."
        ),
        "source": "article-1_military-deployment-report (section 3, \"The Over-Ascent Incident\")",
        "source_quote": (
            "a soldier—authorized to disable the soft cap for atmospheric testing—pushed "
            "the boots into an extreme vertical ascent past 100 meters... the lack of "
            "environmental control led to acute environmental hypoxia, resulting in the "
            "soldier losing consciousness... The soldier was safely returned to the ground."
        ),
    },
    {
        "id": 10,
        "question": "What was the cause of the major MTVS recall described in the consumer safety article, and did it affect the AFG (anti-gravity) system?",
        "answer": (
            "The recall of over 850,000 consumer units was caused by a cost-cutting measure at "
            "a sub-supplier that compromised the thermal coatings on the MTVS booster coil "
            "assembly, leading to thermal runaway and boosters shutting down without warning. "
            "The AFG (the primary anti-gravity generator) was not affected, so no one fell out "
            "of the sky, but the sudden loss of a booster could destabilize the user and force "
            "a TRAS intervention."
        ),
        "source": "article-5_consumer-safety",
        "source_quote": (
            "a cost-cutting measure in a key sub-supplier had compromised the thermal coatings "
            "meant to manage the intense heat... causing the internal cooling systems to fail "
            "and the boosters to overheat and shut down without warning. While the AFG (the "
            "primary anti-gravity generator) remained unaffected—meaning no one simply "
            "dropped out of the sky."
        ),
    },
]
