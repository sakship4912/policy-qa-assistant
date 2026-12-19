"""Generate two small FICTIONAL policy PDFs used by the tests and the demo eval set.

They exist so the project runs end to end before you add real policy wordings.
Every page is marked fictional. Usage:  python scripts/make_demo_policies.py
"""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"

HEALTH = [
    ("Part A: Preamble and Definitions", [
        "This is a FICTIONAL demo policy wording written for software testing. It is not "
        "issued by any insurer. DemoCare Health Shield is an indemnity health insurance "
        "policy. The policy schedule shows the sum insured, the insured persons and the "
        "policy period.",
        "Hospital means any institution registered with the local authorities for in-patient "
        "care that has at least 10 in-patient beds, qualified nursing staff round the clock, "
        "a fully equipped operation theatre, and maintains daily records of patients.",
        "Hospitalisation means admission in a hospital for a minimum period of 24 "
        "consecutive in-patient care hours, except for day care treatment.",
        "Day care treatment means medical treatment or a surgical procedure undertaken under "
        "general or local anaesthesia in a hospital or day care centre in less than 24 hours "
        "because of technological advancement.",
        "Pre-existing disease means any condition, ailment, injury or disease that was "
        "diagnosed by a physician, or for which medical advice or treatment was received, "
        "within 48 months before the first policy issued by the company.",
    ]),
    ("Part B: What is covered", [
        "In-patient hospitalisation: the company will pay reasonable and customary medical "
        "expenses for hospitalisation during the policy period, up to the sum insured.",
        "Room rent is covered up to 1% of the sum insured per day. Intensive care unit (ICU) "
        "charges are covered up to 2% of the sum insured per day. If a room above the limit "
        "is chosen, associated medical expenses are paid in the same proportion.",
        "Pre-hospitalisation medical expenses incurred up to 30 days before the date of "
        "admission are covered. Post-hospitalisation medical expenses incurred up to 60 days "
        "after the date of discharge are covered.",
        "Road ambulance charges are covered up to Rs 2,000 per hospitalisation.",
        "Day care procedures listed in Annexure I are covered up to the sum insured even "
        "though they do not require 24 hours of hospitalisation.",
    ]),
    ("Part C: Waiting periods", [
        "Initial waiting period: expenses for any illness within the first 30 days from the "
        "first policy commencement date are excluded, except claims arising from an accident.",
        "Specified disease waiting period: expenses for treatment of cataract, hernia, "
        "joint replacement (including knee replacement), benign prostatic hypertrophy and "
        "kidney stones are excluded until 24 months of continuous coverage have elapsed.",
        "Pre-existing disease waiting period: expenses related to a pre-existing disease and "
        "its direct complications are excluded until 36 months of continuous coverage have "
        "elapsed since the date of inception of the first policy.",
        "Waiting periods are reduced by the period already served if the insured person "
        "ports from another insurer with continuous coverage.",
    ]),
    ("Part D: Exclusions", [
        "The company is not liable to make any payment for expenses arising from:",
        "1. Cosmetic or plastic surgery, unless needed for reconstruction following an "
        "accident, burns or cancer.",
        "2. Maternity: medical treatment expenses traceable to childbirth, including "
        "caesarean sections, and lawful termination of pregnancy. Ectopic pregnancy is "
        "covered.",
        "3. Intentional self-inflicted injury, or attempted suicide.",
        "4. War, invasion, acts of foreign enemies, nuclear weapons or materials.",
        "5. Dental treatment, unless it requires hospitalisation following an accident.",
        "6. Unproven or experimental treatment.",
        "7. Surgical treatment of obesity, unless the insured person is 18 years or older "
        "and has a body mass index (BMI) of 40 or more.",
    ]),
    ("Part E: Claims, co-payment and renewal", [
        "Cashless claims: for planned hospitalisation, the insured person must notify the "
        "third party administrator (TPA) at least 48 hours before admission. For emergency "
        "hospitalisation, notify the TPA within 24 hours of admission.",
        "Reimbursement claims: submit the claim form and all documents within 30 days of the "
        "date of discharge.",
        "Co-payment: insured persons aged 61 years or above at the time of admission bear "
        "20% of each admissible claim.",
        "No claim bonus: for each claim-free policy year, the sum insured is increased by "
        "10% of the base sum insured, up to a maximum of 50%.",
        "Free look period: you have 15 days from the receipt of the policy document to review "
        "it and cancel it if you are not satisfied.",
        "Renewal: the policy may be renewed within a grace period of 30 days from the due "
        "date. Coverage is not available for the period for which no premium is received.",
    ]),
]

MOTOR = [
    ("Section 0: Definitions and Insured Declared Value", [
        "This is a FICTIONAL demo policy wording written for software testing. It is not "
        "issued by any insurer. DemoDrive Private Car Package Policy.",
        "Insured Declared Value (IDV) means the manufacturer's listed selling price of the "
        "vehicle, adjusted for depreciation according to the age of the vehicle as follows.",
        "Not exceeding 6 months: 5%. Exceeding 6 months but not exceeding 1 year: 15%. "
        "Exceeding 1 year but not exceeding 2 years: 20%. Exceeding 2 years but not exceeding "
        "3 years: 30%. Exceeding 3 years but not exceeding 4 years: 40%. Exceeding 4 years "
        "but not exceeding 5 years: 50%.",
        "The IDV of vehicles older than 5 years is fixed by mutual agreement between the "
        "insurer and the insured.",
    ]),
    ("Section I: Loss of or damage to the vehicle (own damage)", [
        "The company will indemnify the insured against loss of or damage to the vehicle "
        "and its accessories caused by fire, explosion, lightning, burglary, housebreaking or "
        "theft, riot and strike, flood, cyclone, earthquake, and accidental external means.",
        "Compulsory deductible: each own damage claim is subject to a compulsory deductible "
        "of Rs 1,000 for vehicles up to 1500 cc and Rs 2,000 for vehicles above 1500 cc.",
        "Depreciation on parts replaced: rubber, nylon and plastic parts, tyres and batteries "
        "50%; fibreglass components 30%; glass parts nil.",
    ]),
    ("Section II and III: Liability and personal accident", [
        "Section II, liability to third parties: the company will indemnify the insured "
        "against legal liability for death of or bodily injury to any person, without limit, "
        "and for damage to third-party property up to Rs 7.5 lakh.",
        "Section III, personal accident cover for the owner-driver: compulsory cover of "
        "Rs 15 lakh for death or permanent total disability arising from an accident while "
        "driving, mounting or dismounting the insured vehicle.",
    ]),
    ("General exclusions and claims procedure", [
        "The company is not liable for any accidental loss or damage: suffered while the "
        "vehicle is driven by a person under the influence of alcohol or drugs; while driven "
        "by a person without a valid driving licence; outside the geographical area of India; "
        "arising from mechanical or electrical breakdown; or any consequential loss.",
        "Claims: notify the company in writing within 7 days of an accident. In the case of "
        "theft, lodge a police report (FIR) immediately and notify the company within 48 hours.",
        "No claim bonus on the own damage premium: 20% after one claim-free year, 25% after "
        "two, 35% after three, 45% after four and 50% after five consecutive claim-free years.",
    ]),
]


def build(path: Path, title: str, parts) -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, title=title)
    story = []
    for i, (heading, paras) in enumerate(parts):
        if i:
            story.append(PageBreak())
        story.append(Paragraph(f"{title} (FICTIONAL DEMO)", styles["Title"]))
        story.append(Paragraph(heading, styles["Heading2"]))
        for p in paras:
            story.append(Paragraph(p, styles["BodyText"]))
            story.append(Spacer(1, 6))
    doc.build(story)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    build(OUT / "demo_health_policy.pdf", "DemoCare Health Shield", HEALTH)
    build(OUT / "demo_motor_policy.pdf", "DemoDrive Private Car Package", MOTOR)
    print("wrote", sorted(p.name for p in OUT.glob("demo_*.pdf")))
