"""Synthetic, labelled claim dataset.

Real claim documents contain health data, so the eval set is generated. Each scenario is a
claim (claim form + hospital bill, sometimes a discharge summary) built to exercise one policy
rule, with ground truth for:
  - every extracted field                    -> extraction accuracy
  - the expected decision                    -> decision accuracy / automation rate
  - the clause(s) that justify it            -> citation accuracy and retrieval recall

Variety is deliberate: two claim-form layouts with different labels and date formats, two bill
layouts, narrative discharge summaries, and ~25% "scanned" documents (rasterised, rotated, noisy,
no text layer) that must go through the vision model. People, hospitals and policy numbers are
fictional; PIN codes are real city head-office PINs so live verification can be exercised.
"""

from __future__ import annotations

import io
import json
import random
import zlib
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

HOSPITALS = [
    ("Sahyadri Care Hospital", "Shivajinagar, Pune", "411001"),
    ("Lakeview Multispeciality Hospital", "MG Road, Bengaluru", "560001"),
    ("Coastal Medical Centre", "Fort, Mumbai", "400001"),
    ("Yamuna Health Institute", "Connaught Place, New Delhi", "110001"),
    ("Marina General Hospital", "Parrys, Chennai", "600001"),
    ("Deccan Life Hospital", "Abids, Hyderabad", "500001"),
    ("Kalinga Super Speciality", "Old Town, Bhubaneswar", "751001"),
    ("Hooghly Riverside Hospital", "BBD Bagh, Kolkata", "700001"),
]
NAMES = ["Aarav Mehta", "Priya Raghavan", "Rohan Kulkarni", "Ananya Das", "Vikram Sethi", "Meera Pillai",
         "Kabir Malhotra", "Sneha Iyer", "Arjun Reddy", "Ishita Banerjee", "Farhan Qureshi", "Lakshmi Nair",
         "Devansh Joshi", "Neha Chauhan", "Siddharth Rao", "Pooja Hegde", "Rahul Bhatt", "Tanvi Kapoor",
         "Nikhil Verma", "Aditi Ghosh"]
IFSCS = ["SBIN0000001", "HDFC0000001", "ICIC0000001"]

# diagnosis, procedure, base line items
CONDITIONS = {
    "dengue": ("Dengue fever with thrombocytopenia", "Conservative management, IV fluids, platelet monitoring"),
    "appendicitis": ("Acute appendicitis", "Laparoscopic appendectomy"),
    "pneumonia": ("Community acquired pneumonia", "IV antibiotics and nebulisation"),
    "fracture": ("Fracture of right radius following road traffic accident", "Open reduction and internal fixation"),
    "typhoid": ("Enteric fever (typhoid)", "IV antibiotics"),
    "renal_stone": ("Right ureteric calculus", "Ureteroscopic lithotripsy"),
    "gastro": ("Acute gastroenteritis with dehydration", "IV fluids and antiemetics"),
    "viral_fever": ("Acute viral fever", "Supportive treatment"),
    "cataract": ("Senile cataract, left eye", "Phacoemulsification with intraocular lens implant"),
    "hernia": ("Right inguinal hernia", "Laparoscopic hernioplasty with mesh"),
    "piles": ("Grade III haemorrhoids (piles)", "Stapler haemorrhoidopexy"),
    "diabetes_ped": ("Diabetic ketoacidosis in known case of type 2 diabetes mellitus", "Insulin infusion, ICU care"),
    "hypertension_ped": ("Hypertensive emergency in known hypertensive", "IV antihypertensives, ICU monitoring"),
    "chest_pain_eval": ("Atypical chest pain for evaluation", "Investigations only: ECG, 2D echo, TMT, lipid profile"),
    "alcohol": ("Alcoholic liver disease with acute alcohol withdrawal", "Detoxification and supportive care"),
    "lasik": ("Myopia (refractive error) both eyes", "LASIK refractive surgery"),
    "head_injury": ("Head injury after fall from two-wheeler (accident)", "Observation and CT brain"),
}


@dataclass
class Scenario:
    sid: str
    condition: str
    days_after_start: int
    expected_decision: str  # approve | reject | needs_review
    gold_clauses: list[str] = field(default_factory=list)
    note: str = ""
    accident: bool = False
    pre_existing: bool = False
    alcohol: bool = False
    diagnostics_only: bool = False
    addons: list[str] = field(default_factory=list)
    prior_cover_months: int = 0
    stay_days: int = 3
    filing_delay: int = 7
    bad_pincode: bool = False
    bad_ifsc: bool = False
    bill_mismatch: bool = False
    dates_swapped: bool = False


def scenarios() -> list[Scenario]:
    S = Scenario
    return [
        # ---- clean approvals ----
        S("C001", "dengue", 420, "approve", note="plain covered illness"),
        S("C002", "appendicitis", 610, "approve"),
        S("C003", "pneumonia", 380, "approve"),
        S("C004", "typhoid", 900, "approve"),
        S("C005", "renal_stone", 500, "approve"),
        S("C006", "gastro", 200, "approve", stay_days=2),
        S("C007", "dengue", 150, "approve"),
        S("C008", "appendicitis", 75, "approve"),
        S("C009", "fracture", 700, "approve", accident=True),
        S("C010", "pneumonia", 1300, "approve"),
        S("C011", "renal_stone", 95, "approve"),
        S("C012", "typhoid", 330, "approve", stay_days=5),
        # ---- 30-day initial waiting period (Excl03) and its exceptions ----
        S("C013", "viral_fever", 12, "reject", ["Excl03"], "illness within 30 days"),
        S("C014", "gastro", 21, "reject", ["Excl03"], "illness within 30 days"),
        S("C015", "fracture", 9, "approve", note="accident exception to 30-day wait", accident=True),
        S("C016", "head_injury", 18, "approve", note="accident exception to 30-day wait", accident=True, stay_days=1),
        S("C017", "dengue", 20, "approve", note="prior continuous cover > 12 months waives 30-day wait",
          prior_cover_months=24),
        # ---- specific disease waiting period, 12 months (Excl02) ----
        S("C018", "cataract", 180, "reject", ["Excl02"], "cataract within 12 months", stay_days=1),
        S("C019", "hernia", 240, "reject", ["Excl02"], "hernia within 12 months"),
        S("C020", "piles", 300, "reject", ["Excl02"], "piles within 12 months", stay_days=2),
        S("C021", "cataract", 600, "approve", note="cataract after 12 months", stay_days=1),
        S("C022", "hernia", 520, "approve", note="hernia after 12 months"),
        # ---- pre-existing disease, 36 months (Excl01) ----
        S("C023", "diabetes_ped", 420, "reject", ["Excl01"], "PED within 36 months", pre_existing=True),
        S("C024", "hypertension_ped", 700, "reject", ["Excl01"], "PED within 36 months", pre_existing=True),
        S("C025", "diabetes_ped", 1200, "approve", note="PED after 36 months", pre_existing=True),
        S("C026", "hypertension_ped", 500, "approve", note="PED covered by add-on", pre_existing=True,
          addons=["ped_cover"]),
        # ---- permanent exclusions ----
        S("C027", "chest_pain_eval", 400, "reject", ["Excl04"], "diagnostics-only admission",
          diagnostics_only=True, stay_days=1),
        S("C028", "chest_pain_eval", 800, "reject", ["Excl04"], "diagnostics-only admission",
          diagnostics_only=True, stay_days=2),
        S("C029", "alcohol", 450, "reject", ["Excl12"], "alcohol related", alcohol=True, stay_days=6),
        S("C030", "alcohol", 1000, "reject", ["Excl12"], "alcohol related", alcohol=True, stay_days=4),
        S("C031", "lasik", 500, "reject", ["Excl15"], "refractive error", stay_days=0),
        # ---- needs human review ----
        S("C032", "dengue", 400, "needs_review", ["III) CLAIM ADMINISTRATION #4"], "filed 46 days late",
          filing_delay=46),
        S("C033", "appendicitis", 650, "needs_review", ["III) CLAIM ADMINISTRATION #4"], "filed 60 days late",
          filing_delay=60),
        S("C034", "pneumonia", 500, "needs_review", note="invalid hospital PIN code", bad_pincode=True),
        S("C035", "typhoid", 700, "needs_review", note="invalid IFSC", bad_ifsc=True),
        S("C036", "renal_stone", 450, "needs_review", note="bill items do not add up", bill_mismatch=True),
        S("C037", "gastro", 380, "needs_review", note="bill items do not add up", bill_mismatch=True),
        S("C038", "dengue", 550, "needs_review", note="discharge date before admission", dates_swapped=True),
        S("C039", "viral_fever", 15, "approve", note="illness in first 30 days, but prior continuous cover (18m) waives Excl03",
          prior_cover_months=18),
        S("C040", "fracture", 200, "approve", accident=True, stay_days=4),
    ]


def _line_items(sc: Scenario, rng: random.Random) -> list[dict]:
    stay = max(sc.stay_days, 1)
    items = [
        {"description": f"Room rent ({stay} days @ Rs. {rng.choice([2500, 3000, 4000])})", "amount": 0.0},
        {"description": "Medicines and consumables", "amount": float(rng.randint(30, 160) * 100)},
        {"description": "Investigations and diagnostics", "amount": float(rng.randint(20, 90) * 100)},
        {"description": "Doctor consultation charges", "amount": float(rng.randint(10, 40) * 100)},
    ]
    rate = int(items[0]["description"].split("Rs. ")[1].rstrip(")"))
    items[0]["amount"] = float(rate * stay)
    if sc.condition in ("appendicitis", "fracture", "cataract", "hernia", "piles", "renal_stone", "lasik"):
        items.append({"description": f"Surgeon and OT charges - {CONDITIONS[sc.condition][1]}",
                      "amount": float(rng.randint(250, 700) * 100)})
    if sc.condition in ("diabetes_ped", "hypertension_ped"):
        items.append({"description": "ICU charges", "amount": float(rng.randint(150, 400) * 100)})
    if sc.diagnostics_only:
        items = [i for i in items if "Medicines" not in i["description"]]
    return items


def build_ground_truth(sc: Scenario, idx: int, start_year_anchor: date) -> dict:
    rng = random.Random(sc.sid)
    # anchor on the admission date (all events in the past), derive policy start from it
    admission = start_year_anchor - timedelta(days=rng.randint(30, 330))
    policy_start = admission - timedelta(days=sc.days_after_start)
    discharge = admission + timedelta(days=sc.stay_days)
    submission = discharge + timedelta(days=sc.filing_delay)
    if sc.dates_swapped:
        admission, discharge = discharge, admission
    hosp = HOSPITALS[idx % len(HOSPITALS)]
    items = _line_items(sc, rng)
    total = round(sum(i["amount"] for i in items), 2)
    claimed_total = total + (rng.choice([7000.0, 12500.0]) if sc.bill_mismatch else 0.0)
    diag, proc = CONDITIONS[sc.condition]
    fields = {
        "patient_name": NAMES[idx % len(NAMES)],
        "policy_number": f"4016/GHF/{rng.randint(10000000, 99999999)}/00/000",
        "hospital_name": hosp[0],
        "hospital_pincode": "0" + hosp[2][1:] if sc.bad_pincode else hosp[2],
        "admission_date": admission.isoformat(),
        "discharge_date": discharge.isoformat(),
        "claim_submission_date": submission.isoformat(),
        "diagnosis": diag,
        "procedure": proc,
        "is_accident": sc.accident,
        "pre_existing_condition": sc.pre_existing,
        "first_diagnosis_date": (policy_start - timedelta(days=rng.randint(200, 1500))).isoformat()
        if sc.pre_existing else None,
        "alcohol_or_substance_related": sc.alcohol,
        "admission_purpose": "diagnostics_only" if sc.diagnostics_only else "treatment",
        "line_items": items,
        "total_claimed_amount": claimed_total,
        "bank_ifsc": "HDFC1000240" if sc.bad_ifsc else IFSCS[idx % len(IFSCS)],
    }
    return {
        "claim_id": sc.sid,
        "note": sc.note,
        "expected_decision": sc.expected_decision,
        "gold_clauses": sc.gold_clauses,
        "policy_context": {"policy_start_date": policy_start.isoformat(),
                           "prior_continuous_cover_months": sc.prior_cover_months,
                           "sum_insured": 500000, "addons": sc.addons},
        "fields": fields,
        "hospital_address": f"{hosp[1]} - {fields['hospital_pincode']}",
        "layout": {"claim_form": "v1" if idx % 2 == 0 else "v2", "bill": "b1" if idx % 3 else "b2",
                   "discharge_summary": idx % 2 == 1 or sc.diagnostics_only, "scanned_claim_form": idx % 4 == 3},
    }


# ---------------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------------
def _fmt(d: str, style: str) -> str:
    y, m, dd = map(int, d.split("-"))
    dt = date(y, m, dd)
    return {"dmy_slash": dt.strftime("%d/%m/%Y"), "dmy_mon": dt.strftime("%d-%b-%Y"),
            "long": f"{dt.day}{'th' if 11 <= dt.day <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(dt.day % 10, 'th')} "
                    f"{dt.strftime('%B %Y')}"}[style]


def _yn(v: bool | None) -> str:
    return "Yes" if v else "No"


def _draw(lines: list[tuple]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    y = A4[1] - 50
    for text, size, bold, *mono in lines:
        if y < 50:
            c.showPage()
            y = A4[1] - 50
        font = "Courier" if mono and mono[0] else ("Helvetica-Bold" if bold else "Helvetica")
        c.setFont(font, size)
        c.drawString(45, y, text)
        y -= size + 6
    c.save()
    return buf.getvalue()


def render_claim_form(gt: dict) -> list[tuple[str, int, bool]]:
    f = gt["fields"]
    if gt["layout"]["claim_form"] == "v1":
        rows = [
            ("CLAIM FORM - PART A (TO BE FILLED BY THE INSURED)", 13, True),
            ("ICICI Lombard Group Health (Floater) - Reimbursement Claim", 10, False), ("", 6, False),
            ("DETAILS OF INSURED", 11, True),
            (f"Policy No.: {f['policy_number']}", 10, False),
            (f"Name of Patient: {f['patient_name']}", 10, False),
            ("DETAILS OF HOSPITALISATION", 11, True),
            (f"Name of Hospital: {f['hospital_name']}", 10, False),
            (f"Date of Admission: {_fmt(f['admission_date'], 'dmy_slash')}", 10, False),
            (f"Date of Discharge: {_fmt(f['discharge_date'], 'dmy_slash')}", 10, False),
            (f"Diagnosis: {f['diagnosis']}", 10, False),
            (f"Is this due to an accident?: {_yn(f['is_accident'])}", 10, False),
            (f"Is the ailment pre-existing?: {_yn(f['pre_existing_condition'])}", 10, False),
        ]
        if f["first_diagnosis_date"]:
            rows.append((f"Date of First Diagnosis: {_fmt(f['first_diagnosis_date'], 'dmy_slash')}", 10, False))
        rows += [
            (f"Related to alcohol / substance use?: {_yn(f['alcohol_or_substance_related'])}", 10, False),
            ("CLAIM DETAILS", 11, True),
            (f"Total Amount Claimed: Rs. {f['total_claimed_amount']:,.2f}", 10, False),
            ("BANK ACCOUNT DETAILS (FOR NEFT)", 11, True),
            ("Account No.: XXXXXXXX4821", 10, False),
            (f"IFSC Code: {f['bank_ifsc']}", 10, False), ("", 6, False),
            ("DECLARATION BY THE INSURED", 11, True),
            ("I hereby declare that the information furnished in this claim form is true and correct.", 9, False),
            (f"Date of Claim Submission: {_fmt(f['claim_submission_date'], 'dmy_slash')}", 10, False),
            ("Signature of the Insured: ____________________", 10, False),
        ]
        return rows
    # v2: different labels, abbreviations and date style; flags as checkboxes
    acc = "[X] Yes  [ ] No" if f["is_accident"] else "[ ] Yes  [X] No"
    ped = "[X] Yes  [ ] No" if f["pre_existing_condition"] else "[ ] Yes  [X] No"
    alc = "[X] Yes  [ ] No" if f["alcohol_or_substance_related"] else "[ ] Yes  [X] No"
    rows = [
        ("HEALTH INSURANCE - REIMBURSEMENT CLAIM FORM", 13, True),
        ("Section 1: Insured member", 11, True),
        (f"Member / Insured Person: {f['patient_name']}      Certificate / Policy Ref: {f['policy_number']}", 9, False),
        ("Section 2: Hospitalisation", 11, True),
        (f"Hospital: {f['hospital_name']}", 9, False),
        (f"DOA: {_fmt(f['admission_date'], 'dmy_mon')}      DOD: {_fmt(f['discharge_date'], 'dmy_mon')}", 9, False),
        (f"Ailment / Illness: {f['diagnosis']}", 9, False),
        (f"Injury due to accident:  {acc}", 9, False),
        (f"Condition existed before policy start:  {ped}", 9, False),
    ]
    if f["first_diagnosis_date"]:
        rows.append((f"  If yes, first diagnosed on: {_fmt(f['first_diagnosis_date'], 'dmy_mon')}", 9, False))
    rows += [
        (f"Linked to consumption of alcohol/drugs:  {alc}", 9, False),
        ("Section 3: Amount", 11, True),
        (f"Claim amount (INR): {f['total_claimed_amount']:.0f}/-", 9, False),
        ("Section 4: Payment (NEFT) - bank account", 11, True),
        (f"Bank IFSC: {f['bank_ifsc']}      A/c: ********4821", 9, False),
        ("Declaration by the insured: the above is true to the best of my knowledge.", 9, False),
        (f"Submitted on: {_fmt(f['claim_submission_date'], 'dmy_mon')}     Signature: ______", 9, False),
    ]
    return rows


def render_bill(gt: dict) -> list[tuple[str, int, bool]]:
    f = gt["fields"]
    style = gt["layout"]["bill"]
    rows = [(f"{f['hospital_name'].upper()}", 14, True), (gt["hospital_address"], 9, False),
            ("FINAL HOSPITAL BILL / INVOICE", 12, True)]
    if style == "b1":
        rows += [(f"Bill No: HB-{zlib.crc32(gt['claim_id'].encode()) % 99999:05d}     Patient: {f['patient_name']}", 9, False),
                 (f"Admitted: {_fmt(f['admission_date'], 'dmy_slash')}   Discharged: "
                  f"{_fmt(f['discharge_date'], 'dmy_slash')}", 9, False), ("", 6, False),
                 (f"{'Sr. Particulars':<66}{'Amount (INR)':>14}", 8, True, True)]
        for n, it in enumerate(f["line_items"], 1):
            rows.append((f"{n}.  {it['description'][:60]:<62}  {it['amount']:>12,.2f}", 8, False, True))
        total = sum(i["amount"] for i in f["line_items"])
        rows += [("", 6, False), (f"TOTAL AMOUNT: Rs. {total:,.2f}", 10, True),
                 ("GST not applicable on healthcare services.", 8, False)]
    else:
        rows += [(f"Patient Name - {f['patient_name']}", 9, False),
                 (f"Period of stay - {_fmt(f['admission_date'], 'dmy_mon')} to {_fmt(f['discharge_date'], 'dmy_mon')}",
                  9, False), ("", 6, False), ("CHARGES", 10, True)]
        for it in f["line_items"]:
            rows.append((f"- {it['description']} ............ INR {it['amount']:.0f}", 9, False))
        total = sum(i["amount"] for i in f["line_items"])
        rows += [("", 6, False), (f"Net payable: INR {total:.0f}", 10, True)]
    return rows


def render_discharge_summary(gt: dict) -> list[tuple[str, int, bool]]:
    f = gt["fields"]
    hist = []
    if f["pre_existing_condition"]:
        hist.append(f"Known case since {_fmt(f['first_diagnosis_date'], 'long')}, on regular medication.")
    if f["alcohol_or_substance_related"]:
        hist.append("History of chronic alcohol consumption for over ten years.")
    if f["is_accident"]:
        hist.append("Patient was brought to casualty after a road traffic accident.")
    purpose = ("The admission was for evaluation and investigations only; no active treatment was required."
               if f["admission_purpose"] == "diagnostics_only" else "Treated as an inpatient.")
    return [
        (f"{f['hospital_name']}", 13, True), (gt["hospital_address"], 9, False),
        ("DISCHARGE SUMMARY", 12, True),
        (f"Patient: {f['patient_name']}", 9, False),
        (f"Date of admission: {_fmt(f['admission_date'], 'long')}.  Date of discharge: "
         f"{_fmt(f['discharge_date'], 'long')}.", 9, False),
        ("Chief complaints and history of present illness:", 10, True),
        *[(h, 9, False) for h in hist],
        (f"Final diagnosis: {f['diagnosis']}.", 9, False),
        ("Course in hospital:", 10, True),
        (f"{f['procedure']}. {purpose}", 9, False),
        ("Condition at discharge: stable. Advice on discharge: follow up after 7 days.", 9, False),
    ]


def _scan(pdf_bytes: bytes, seed: str) -> bytes:
    """Rasterise, rotate slightly, add noise, save as an image-only PDF (no text layer)."""
    import pypdfium2 as pdfium
    from PIL import ImageFilter

    rng = random.Random(seed)
    pdf = pdfium.PdfDocument(pdf_bytes)
    pages = []
    for i in range(len(pdf)):
        img = pdf[i].render(scale=1.4).to_pil().convert("L")
        img = img.rotate(rng.uniform(-1.5, 1.5), expand=True, fillcolor=255).filter(ImageFilter.GaussianBlur(0.6))
        px = img.load()
        w, h = img.size
        for _ in range(w * h // 60):
            x, y = rng.randrange(w), rng.randrange(h)
            px[x, y] = rng.choice([0, 90, 200])
        pages.append(img.convert("RGB"))
    out = io.BytesIO()
    pages[0].save(out, format="PDF", save_all=True, append_images=pages[1:], resolution=120)
    return out.getvalue()


def generate(out_dir: str | Path, anchor: date = date(2026, 11, 30)) -> Path:
    out = Path(out_dir)
    (out / "claims").mkdir(parents=True, exist_ok=True)
    gt_rows = []
    for idx, sc in enumerate(scenarios()):
        gt = build_ground_truth(sc, idx, anchor)
        cdir = out / "claims" / sc.sid
        cdir.mkdir(exist_ok=True)
        docs = {}
        form = _draw(render_claim_form(gt))
        if gt["layout"]["scanned_claim_form"]:
            form = _scan(form, sc.sid)
        (cdir / "claim_form.pdf").write_bytes(form)
        docs["claim_form.pdf"] = "claim_form"
        (cdir / "hospital_bill.pdf").write_bytes(_draw(render_bill(gt)))
        docs["hospital_bill.pdf"] = "hospital_bill"
        if gt["layout"]["discharge_summary"]:
            (cdir / "discharge_summary.pdf").write_bytes(_draw(render_discharge_summary(gt)))
            docs["discharge_summary.pdf"] = "discharge_summary"
        gt["documents"] = docs
        gt_rows.append(gt)
    path = out / "ground_truth.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in gt_rows) + "\n")
    return path


DOC_FIELDS = {
    "claim_form": ["patient_name", "policy_number", "hospital_name", "admission_date", "discharge_date",
                   "claim_submission_date", "diagnosis", "is_accident", "pre_existing_condition",
                   "first_diagnosis_date", "alcohol_or_substance_related", "total_claimed_amount", "bank_ifsc"],
    "hospital_bill": ["patient_name", "hospital_name", "hospital_pincode", "admission_date", "discharge_date",
                      "line_items"],
    "discharge_summary": ["patient_name", "hospital_name", "hospital_pincode", "admission_date", "discharge_date",
                          "diagnosis", "procedure", "admission_purpose"],
}
