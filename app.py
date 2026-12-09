import streamlit as st
import pandas as pd
import json
import io
import os
import time
import difflib
import re
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

st.set_page_config(page_title="WHO Data Categorization", page_icon="🌍", layout="wide")

# --- API INITIALIZATION ---
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        api_key = None

if not api_key:
    st.error("API ключ не знайдено. Перевірте файл .env локально або налаштування Secrets на Streamlit Cloud.")
    st.stop()

client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(timeout=120000)
)

SAFETY_SETTINGS = [
    types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, threshold=types.HarmBlockThreshold.BLOCK_NONE),
    types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_HARASSMENT, threshold=types.HarmBlockThreshold.BLOCK_NONE),
    types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH, threshold=types.HarmBlockThreshold.BLOCK_NONE),
    types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT, threshold=types.HarmBlockThreshold.BLOCK_NONE),
]

AVAILABLE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
]

VALID_COLD_CHAIN = ["2° to 8°C", "Ambient", "General Cargo", "Freezer", "-20°C"]
VALID_COLD_CHAIN_LOWER = {v.lower() for v in VALID_COLD_CHAIN}
TARGET_KITS_COLS = ["Standard naming", "Subcategory (i/a)", "Cold chain", "Code"]
CHANGE_LOG_COL = "Change Log"

PARTIAL_KIT_RE = re.compile(
    r'(\bwithout\b|\bw/o\b|\bmissing\b|\bonly\b|extended shelf[\s\-]*life|\bsans\b|\bbasket\b|\bwith extra\b|\s\+\s)',
    re.IGNORECASE
)
YEAR_RE = re.compile(r'\b(20\d{2})\b')
ANY_YEAR_TYPO_RE = re.compile(r'\b(10\d{2}|20\d{2})\b')

COLD_CHAIN_MODULE_RE = re.compile(
    r'(cold\s*chain|\bvaccines?\b|\btetanus\s*ig\b|muscle\s*relaxant|\binsulin\b(?!.*syringe))',
    re.IGNORECASE
)
PHARMA_MODULE_RE = re.compile(
    r'\b(medicines?|drugs?|injectables?|oral|pep|malaria|mental\s+health|controlled|antidote)\b',
    re.IGNORECASE
)

CRITICAL_MARKERS = {
    "sam", "malaria", "oral", "injectable", "injectables", "controlled",
    "basic", "supplementary", "cold", "insulin", "syringes", "syringe",
    "equipment", "renewables", "renewable", "drugs", "medicines", "medicine",
    "mild", "severe", "mental", "pep", "glucometer", "vacutainers",
    "collection", "transfusion", "testing", "infusions", "infusion",
    "disinfectants", "gloves", "anaesthesia", "injection", "dressing",
    "burns", "plaster", "sterilisation", "drainage", "sutures", "urine",
    "collars", "splints", "intubation", "amputation", "craniotomy",
    "laparotomy", "debridement", "thoracotomy", "vascular", "gynaecology",
    "embryotomy", "ophthalmic", "orthoplastic", "traction", "airway",
    "central", "periphery", "community",
}
MODULE_TOKEN_RE = re.compile(r'\b(1[abc]\d*|2[abc]\d*|[12]\.\d|set\s*\d+[abc]?\d*)\b', re.IGNORECASE)


# --- HELPER FUNCTIONS ---
def norm_cell(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return ""
    return str(val).strip()


def collapse_spaces(val: str) -> str:
    return re.sub(r"\s+", " ", norm_cell(val).replace("\xa0", " ")).strip()


def clean_standard_naming(name: str) -> str:
    """Removes formatting artifacts: underscores between words, double spaces, space before commas."""
    s = norm_cell(name).replace("\xa0", " ")
    if not s:
        return ""
    s = re.sub(r"(?<=[A-Za-z])_(?=[A-Za-z])", " ", s)
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r",\s*", ", ", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def meaningful_equal(old_val, new_val) -> bool:
    """Returns True if values are identical or differ only by extra whitespace."""
    return collapse_spaces(old_val) == collapse_spaces(new_val)


def normalize_text(s: str) -> str:
    s = str(s).lower().replace("\xa0", " ")
    cyr_map = str.maketrans("авекмнорстхАВЕКМНОРСТХ", "abekmhopctxABEKMHOPCTX")
    s = s.translate(cyr_map)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_code(c: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(c).upper().strip())


def extract_years(s: str) -> set:
    return set(YEAR_RE.findall(str(s)))


def extract_markers(norm_s: str) -> set:
    return set(norm_s.split()) & CRITICAL_MARKERS


def extract_module_tokens(norm_s: str) -> set:
    return {re.sub(r"\s+", "", m.lower()) for m in MODULE_TOKEN_RE.findall(norm_s)}


def build_subcat_lookup(valid_subcats: list) -> dict:
    """Builds case-insensitive and prefix-tolerant lookup map to exact Subcat list values."""
    lookup = {}
    for s in valid_subcats:
        key = re.sub(r"\s+", " ", s.strip().lower())
        lookup[key] = s
        if key.startswith("kits:"):
            lookup.setdefault("kit:" + key[5:], s)
        elif key.startswith("kit:"):
            lookup.setdefault("kits:" + key[4:], s)
    return lookup


def resolve_valid_subcat(candidate: str, subcat_lookup: dict) -> str:
    """Maps any case/spacing variant of a subcategory to its exact canonical string from Subcat list."""
    c = norm_cell(candidate)
    if not c:
        return ""
    if not subcat_lookup:
        return c
    key = re.sub(r"\s+", " ", c.lower())
    if key in subcat_lookup:
        return subcat_lookup[key]
    key_no_space = key.replace(" :", ":").replace(": ", ":")
    for k, orig in subcat_lookup.items():
        if k.replace(": ", ":") == key_no_space:
            return orig
    return ""


def sanitize_cold_chain(candidate_cc: str, text_context: str) -> str:
    """
    Sanitary guard for Cold chain:
    - Cold chain / vaccine / tetanus IG / muscle relaxants / insulin (without syringe) -> '2° to 8°C'.
    - Pharma modules (medicines, drugs, injectable, oral, PEP, malaria, mental health, controlled, antidote)
      must NEVER be assigned 'General Cargo' -> enforced as 'Ambient'.
    """
    cc = norm_cell(candidate_cc)
    ctx = norm_cell(text_context)
    if COLD_CHAIN_MODULE_RE.search(ctx):
        if cc in ("", "Not found", "General Cargo", "Ambient"):
            return "2° to 8°C"
        return cc
    if PHARMA_MODULE_RE.search(ctx):
        if cc == "General Cargo":
            return "Ambient"
    return cc


def row_needs_ai_cleanup(row: pd.Series, outsource_col: str, subcat_lookup: dict) -> list:
    """Identifies whether a Kits row has genuine issues requiring AI/Search verification."""
    out = norm_cell(row.get(outsource_col))
    std = norm_cell(row.get("Standard naming"))
    sub = norm_cell(row.get("Subcategory (i/a)"))
    cc = norm_cell(row.get("Cold chain"))
    code = norm_cell(row.get("Code"))

    reasons = []
    if cc.lower() not in VALID_COLD_CHAIN_LOWER:
        reasons.append("Cold chain відсутній/Not found")
    if not code:
        reasons.append("Code порожній")
    if not std:
        reasons.append("Standard naming порожній")
    if subcat_lookup and not resolve_valid_subcat(sub, subcat_lookup):
        reasons.append("Subcategory поза довідником")

    # Year typo (e.g. 1017) or year conflict between outsource & Standard naming
    y_out = set(ANY_YEAR_TYPO_RE.findall(out))
    y_std = set(ANY_YEAR_TYPO_RE.findall(std))
    if any(y.startswith("10") for y in y_std):
        reasons.append("Опечатка року")
    elif y_out and y_std and not (y_out & y_std):
        reasons.append("Конфлікт року в назві")

    # TESK year mismatch in Subcategory (e.g. TESK 2017 with Kit: tesk 2019 1C)
    out_low = out.lower()
    sub_low = sub.lower()
    if "tesk" in out_low and "tesk" in sub_low:
        out_yr = extract_years(out_low)
        sub_yr = extract_years(sub_low)
        if out_yr and sub_yr and not (out_yr & sub_yr):
            reasons.append("Конфлікт року в Subcategory")

    # Obvious typos or major semantic mismatch between outsource & Standard naming (e.g. PEP vs EQUIPMENT)
    if any(t in std.lower() for t in ("wihout", "blsiters", "whithout", "witout")):
        reasons.append("Опечатка тексту")

    out_m = extract_markers(normalize_text(out))
    std_m = extract_markers(normalize_text(std))
    if ("pep" in out_m and "equipment" in std_m) or ("central" in out_m and "periphery" in std_m) or ("periphery" in out_m and "central" in std_m):
        reasons.append("Невідповідність модуля")

    # Severe Cold chain contradiction (e.g. cold chain item marked General Cargo)
    if cc == "General Cargo" and COLD_CHAIN_MODULE_RE.search(out):
        reasons.append("Помилковий Cold chain")

    return reasons


def extract_json_object(text: str) -> dict:
    """Robustly extracts a JSON object even if wrapped in markdown fences or extra prose."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    if start == -1:
        raise ValueError("JSON object not found in model response.")
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(cleaned[start:i + 1])
    raise ValueError("Unbalanced JSON braces in model response.")


def parse_module_kit_ukr(file_obj) -> list:
    """Dynamically parses all sheets of Module_KitUKR into pre-normalized reference records."""
    xls_r = pd.ExcelFile(file_obj)
    records = []
    code_pattern = re.compile(r"^(KMED|LEQT|KMSI|KSUR)[A-Z0-9\-]{6,}$")
    for sheet in xls_r.sheet_names:
        df_s = pd.read_excel(xls_r, sheet_name=sheet, header=None)
        for _, row in df_s.iterrows():
            for c_idx, val in enumerate(row):
                if isinstance(val, str):
                    v = val.strip()
                    if code_pattern.match(v):
                        ukr = norm_cell(row.iloc[c_idx + 1]) if c_idx + 1 < len(row) else ""
                        eng = norm_cell(row.iloc[c_idx + 2]) if c_idx + 2 < len(row) else ""
                        eng = re.sub(r"\s+", " ", eng.replace("\xa0", " ")).strip()
                        ukr = re.sub(r"\s+", " ", ukr.replace("\xa0", " ")).strip()
                        if v == "KMEDTESM1AI--A1" and (len(eng) < 10 or any("а" <= ch <= "я" for ch in eng.lower())):
                            eng = "(TESK 2019 module 1A) SET, DRUGS, INFUSIONS"
                        if eng:
                            norm_eng = normalize_text(eng)
                            records.append({
                                "sheet": sheet.strip(),
                                "code": v,
                                "norm_code": normalize_code(v),
                                "eng": eng,
                                "norm_eng": norm_eng,
                                "years": extract_years(eng),
                                "markers": extract_markers(norm_eng),
                                "mod_tokens": extract_module_tokens(norm_eng),
                                "ukr": ukr,
                            })
    return records


def infer_deterministic_subcat(ref_eng: str, current_subcat: str, subcat_lookup: dict) -> str:
    """Returns a deterministic Subcategory (i/a) from valid_subcats if unambiguously implied by Module_KitUKR."""
    low = ref_eng.lower()

    def pick(candidate: str) -> str:
        resolved = resolve_valid_subcat(candidate, subcat_lookup)
        return resolved if resolved else current_subcat

    if "iehk" in low:
        return pick("kit: IEHK")
    if "ncdk" in low or "non communicable diseases kit" in low:
        return pick("kit: NCDK")
    if "ped-sam" in low or "paediatric-sam" in low:
        return pick("kit: PED-SAM")
    if "measles" in low:
        return pick("kit: Measles")
    if "cttk" in low or "ctt kit" in low or "collection testing and transfusion" in low:
        return pick("kit: CTTK")
    if "major trauma" in low:
        if "backpack" in low:
            return pick("kit: trauma backpack")
        if norm_cell(current_subcat).lower() in ("kit: trauma", "kit: trauma backpack"):
            return resolve_valid_subcat(current_subcat, subcat_lookup) or current_subcat
        return pick("kit: trauma")
    if "tesk 2019" in low:
        if "module 1a" in low or "mod 1a" in low:
            return pick("Kit: tesk 2019 1A")
        if "module 1b" in low or "mod 1b" in low:
            return pick("Kit: tesk 2019 1B")
        if "module 1c" in low or "mod 1c" in low:
            return pick("Kit: tesk 2019 1C")
        return pick("kit: TESK")
    if "tesk 2024" in low:
        if "mod 2a" in low or "module 2a" in low:
            return pick("Kits: TESK 2024 2A")
        if "mod 2b" in low or "module 2b" in low:
            return pick("Kit: TESK 2024 2B")
        return pick("kit: TESK")
    if "tesk 2022" in low:
        return pick("kit: TESK")
    return resolve_valid_subcat(current_subcat, subcat_lookup) or current_subcat


def match_in_module_kit_ukr(outsource: str, code: str, is_partial: bool, ref_records: list, ref_by_code: dict, ref_by_norm: dict):
    """High-precision deterministic match in Module_KitUKR with strict year, marker, and module-token guards."""
    out_years = extract_years(outsource)
    norm_out = normalize_text(outsource)

    # 1. Exact or normalized code lookup
    candidates = ref_by_code.get(code) or (ref_by_norm.get(normalize_code(code)) if code else None)
    if candidates:
        if len(candidates) == 1:
            cand = candidates[0]
            if out_years and cand["years"] and not (out_years & cand["years"]):
                return None, None
            return cand, "точний код"
        best = max(candidates, key=lambda x: difflib.SequenceMatcher(None, norm_out, x["norm_eng"]).ratio())
        score = difflib.SequenceMatcher(None, norm_out, best["norm_eng"]).ratio()
        if score >= 0.45:
            return best, "код+назва"

    # 2. Check if a known ref code is embedded in outsource naming
    if not is_partial:
        embedded_codes = re.findall(r"\b(KMED|LEQT|KMSI|KSUR)[A-Z0-9\-]{6,}\b", outsource.upper())
        for ec in embedded_codes:
            cands = ref_by_code.get(ec) or ref_by_norm.get(normalize_code(ec))
            if cands and len(cands) == 1:
                cand = cands[0]
                if not (out_years and cand["years"] and not (out_years & cand["years"])):
                    return cand, "код у назві"

    # 3. High-confidence guarded text match (>= 0.94)
    if not is_partial and ref_records:
        out_markers = extract_markers(norm_out)
        out_mods = extract_module_tokens(norm_out)

        best = None
        best_score = 0.0
        for r in ref_records:
            if out_years and r["years"] and not (out_years & r["years"]):
                continue
            if out_markers and not out_markers.issubset(r["markers"]):
                continue
            if out_mods and r["mod_tokens"] and not (out_mods & r["mod_tokens"]):
                continue

            sm = difflib.SequenceMatcher(None, norm_out, r["norm_eng"])
            if sm.quick_ratio() < 0.94:
                continue
            sc = sm.ratio()
            if sc > best_score:
                best_score = sc
                best = r

        if best and best_score >= 0.94:
            return best, f"назва ({best_score:.0%})"

    return None, None


def build_internal_consensus(kits_df: pd.DataFrame, outsource_col: str) -> dict:
    """Builds unanimous, sanitized Cold chain mapping by exact Code from verified rows in Master Dictionary."""
    code_to_cc = {}
    for _, r in kits_df.iterrows():
        c = norm_cell(r.get("Code"))
        cc = norm_cell(r.get("Cold chain"))
        if c and cc.lower() in VALID_COLD_CHAIN_LOWER:
            ctx = f"{norm_cell(r.get(outsource_col))} {norm_cell(r.get('Standard naming'))}"
            safe_cc = sanitize_cold_chain(cc, ctx)
            code_to_cc.setdefault(c, set()).add(safe_cc)
    return {c: next(iter(vals)) for c, vals in code_to_cc.items() if len(vals) == 1}


def extract_grounding_sources(response) -> str:
    """Extracts grounding source titles/URLs or search queries if Google Search Grounding was invoked."""
    urls = []
    try:
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            gm = getattr(candidates[0], "grounding_metadata", None)
            if gm:
                chunks = getattr(gm, "grounding_chunks", None) or []
                for ch in chunks:
                    web = getattr(ch, "web", None)
                    if web:
                        title = getattr(web, "title", "") or ""
                        uri = getattr(web, "uri", "") or ""
                        if title or uri:
                            urls.append(f"{title} ({uri})" if title and uri else (title or uri))
                if not urls:
                    queries = getattr(gm, "web_search_queries", None) or []
                    if queries:
                        urls.append("Search: " + ", ".join(str(q) for q in queries[:2]))
    except Exception:
        pass
    return "; ".join(urls[:3])


def build_diff_summary(orig_row: pd.Series, curr_row: pd.Series) -> str:
    """Formats concise 'Col: Old -> New' summary for meaningfully changed target fields."""
    parts = []
    for col in TARGET_KITS_COLS:
        old_v = norm_cell(orig_row.get(col))
        new_v = norm_cell(curr_row.get(col))
        if not meaningful_equal(old_v, new_v):
            old_disp = old_v if old_v else "∅"
            new_disp = new_v if new_v else "∅"
            if len(old_disp) > 45:
                old_disp = old_disp[:42] + "..."
            if len(new_disp) > 45:
                new_disp = new_disp[:42] + "..."
            parts.append(f"{col}: '{old_disp}' → '{new_disp}'")
    return "; ".join(parts)


def compute_changed_cells(orig_df: pd.DataFrame, curr_df: pd.DataFrame, kits_indices) -> set:
    """Computes exact set of (row_index, col_name) meaningfully changed cells in Kits rows (+ Change Log)."""
    changed = set()
    for idx in kits_indices:
        row_changed = False
        for col in TARGET_KITS_COLS:
            if col in orig_df.columns and col in curr_df.columns:
                if not meaningful_equal(orig_df.at[idx, col], curr_df.at[idx, col]):
                    changed.add((idx, col))
                    row_changed = True
        if row_changed and CHANGE_LOG_COL in curr_df.columns and norm_cell(curr_df.at[idx, CHANGE_LOG_COL]):
            changed.add((idx, CHANGE_LOG_COL))
    return changed


def export_kits_excel(all_sheets: dict, target_sheet_name: str, updated_df: pd.DataFrame, changed_cells: set) -> bytes:
    """Exports all workbook sheets, highlighting ONLY meaningfully changed cells (+ Change Log) in green."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        workbook = writer.book
        green_fmt = workbook.add_format({
            "bg_color": "#C6EFCE",
            "font_color": "#006100",
        })
        for s_name, s_df in all_sheets.items():
            df_to_write = updated_df if s_name == target_sheet_name else s_df
            df_to_write.to_excel(writer, sheet_name=s_name, index=False)
            if s_name == target_sheet_name and changed_cells:
                ws = writer.sheets[s_name]
                col_idx_map = {c: i for i, c in enumerate(df_to_write.columns)}
                if CHANGE_LOG_COL in col_idx_map:
                    ws.set_column(col_idx_map[CHANGE_LOG_COL], col_idx_map[CHANGE_LOG_COL], 60)
                for (r_idx, c_name) in changed_cells:
                    if c_name in col_idx_map and r_idx in df_to_write.index:
                        val = df_to_write.at[r_idx, c_name]
                        val_out = "" if pd.isna(val) else val
                        ws.write(int(r_idx) + 1, col_idx_map[c_name], val_out, green_fmt)
    return output.getvalue()


# --- SIDEBAR ---
with st.sidebar:
    st.header("⚙️ Налаштування")
    app_mode = st.radio(
        "Режим роботи:",
        ["📦 Категорія Kits (Master Dictionary)", "🌍 Стандартна каталогізація (REVIEW)"],
        index=0
    )
    selected_model = st.selectbox(
        "Модель Gemini:",
        options=AVAILABLE_MODELS,
        index=0,
        help="Рекомендовано gemini-3.5-flash-lite ($0.30/$2.50 за 1M токенів, 5000 безкоштовних Google Search/міс.)."
    )
    if app_mode == "📦 Категорія Kits (Master Dictionary)":
        use_google_search = st.checkbox(
            "🔎 Увімкнути Google Search Grounding",
            value=True,
            help="Пошук старих кітів у каталогах WHO, MSF UniCat, ICRC/IFRC (5000 запитів/міс. безкоштовно на Gemini 3.x)."
        )
        only_problematic_ai = st.checkbox(
            "💰 Обробляти ШІ лише проблемні рядки",
            value=True,
            help="Економить ~30–40% API: пропускає рядки, які вже мають валідні Code, Cold chain, Subcategory і не містять опечаток чи конфлікту років."
        )
        max_api_calls = st.number_input(
            "🛡️ Ліміт API-запитів за один запуск",
            min_value=1,
            max_value=1000,
            value=50,
            step=10,
            help="Запобіжник бюджету: почніть із 10–50 рядків для перевірки якості, потім збільште для решти."
        )


# ==============================================================================
# MODE 1: KITS CATEGORIZATION (MASTER DICTIONARY + MODULE_KITUKR)
# ==============================================================================
if app_mode == "📦 Категорія Kits (Master Dictionary)":
    st.title("📦 WHO Project: Обробка категорії Kits")
    st.markdown(
        "Програмно відбираються **виключно рядки `Category = Kits`** з аркуша `Master Dictionary` "
        "(фільтри в Excel не мають значення). Змінені комірки та колонка пояснень **`Change Log`** маркуються зеленим."
    )

    col_u1, col_u2 = st.columns(2)
    with col_u1:
        master_file = st.file_uploader("1. Завантажте головний файл (Master Database .xlsx)", type=["xlsx"], key="kits_master_uploader")
    with col_u2:
        ref_file = st.file_uploader("2. Завантажте еталонний файл (Module_KitUKR .xlsx)", type=["xlsx"], key="kits_ref_uploader")

    if master_file is not None and ref_file is not None:
        try:
            file_sig = f"{master_file.name}_{master_file.size}_{ref_file.name}_{ref_file.size}"
            if st.session_state.get("kits_file_sig") != file_sig:
                with st.spinner("Завантаження аркушів Master Database та парсинг Module_KitUKR..."):
                    xls_master = pd.ExcelFile(master_file)
                    all_sheets = {}
                    for s_name in xls_master.sheet_names:
                        all_sheets[s_name] = pd.read_excel(xls_master, sheet_name=s_name)

                    target_sheet = "Master Dictionary" if "Master Dictionary" in all_sheets else xls_master.sheet_names[0]
                    df_md = all_sheets[target_sheet].reset_index(drop=True)
                    for c in df_md.columns:
                        df_md[c] = df_md[c].astype(object)
                    if CHANGE_LOG_COL not in df_md.columns:
                        df_md[CHANGE_LOG_COL] = ""

                    # Safe detection of outsource naming column (protects against accidental A1 header edit)
                    outsource_col = next(
                        (c for c in df_md.columns if "outsource" in str(c).lower() or "partner naming" in str(c).lower()),
                        df_md.columns[0]
                    )

                    valid_kit_subcats = []
                    if "Subcat list" in all_sheets:
                        df_sub = all_sheets["Subcat list"]
                        if "Category" in df_sub.columns and "Item" in df_sub.columns:
                            valid_kit_subcats = sorted(
                                df_sub[df_sub["Category"].astype(str).str.strip().str.lower() == "kits"]["Item"]
                                .dropna().astype(str).str.strip().unique().tolist()
                            )

                    ref_records = parse_module_kit_ukr(ref_file)
                    ref_by_code = {}
                    ref_by_norm = {}
                    for r in ref_records:
                        ref_by_code.setdefault(r["code"], []).append(r)
                        ref_by_norm.setdefault(r["norm_code"], []).append(r)

                    kits_mask = df_md["Category"].astype(str).str.strip().str.lower() == "kits"
                    kits_indices = df_md[kits_mask].index.tolist()

                    st.session_state.kits_file_sig = file_sig
                    st.session_state.kits_all_sheets = all_sheets
                    st.session_state.kits_target_sheet = target_sheet
                    st.session_state.kits_outsource_col = outsource_col
                    st.session_state.kits_orig_df = df_md.copy(deep=True)
                    st.session_state.kits_df = df_md.copy(deep=True)
                    st.session_state.kits_indices = kits_indices
                    st.session_state.kits_valid_subcats = valid_kit_subcats
                    st.session_state.kits_subcat_lookup = build_subcat_lookup(valid_kit_subcats)
                    st.session_state.kits_ref_records = ref_records
                    st.session_state.kits_ref_by_code = ref_by_code
                    st.session_state.kits_ref_by_norm = ref_by_norm
                    st.session_state.kits_processed = {idx: False for idx in kits_indices}
                    st.session_state.kits_ai_cache = {}
                    st.session_state.kits_export_bytes = None
                    st.session_state.kits_last_run_msg = None

            df_md = st.session_state.kits_df
            orig_df = st.session_state.kits_orig_df
            outsource_col = st.session_state.kits_outsource_col
            kits_indices = st.session_state.kits_indices
            valid_subcats = st.session_state.kits_valid_subcats
            subcat_lookup = st.session_state.kits_subcat_lookup
            ref_records = st.session_state.kits_ref_records
            ref_by_code = st.session_state.kits_ref_by_code
            ref_by_norm = st.session_state.kits_ref_by_norm

            if outsource_col != "outsource naming":
                st.warning(f"⚠️ Увага: заголовок колонки A у файлі визначено як `{repr(outsource_col)}` замість `outsource naming`. Робота продовжена з колонкою A.")

            changed_cells = compute_changed_cells(orig_df, df_md, kits_indices)
            changed_data_cells = {(r, c) for (r, c) in changed_cells if c != CHANGE_LOG_COL}
            changed_rows_set = {r for (r, _) in changed_data_cells}
            processed_count_total = sum(1 for idx in kits_indices if st.session_state.kits_processed.get(idx, False))
            unprocessed_indices = [idx for idx in kits_indices if not st.session_state.kits_processed.get(idx, False)]

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Всього рядків у базі", f"{len(df_md):,}")
            m2.metric("Рядків Kits (у роботі)", len(kits_indices))
            m3.metric("Еталонних кодів (Module_KitUKR)", len(ref_records))
            m4.metric("Оброблено Kits", f"{processed_count_total} / {len(kits_indices)}")
            m5.metric("Змінено комірок даних", len(changed_data_cells))

            if st.session_state.get("kits_last_run_msg"):
                msg_type, msg_text = st.session_state.kits_last_run_msg
                if msg_type == "success":
                    st.success(msg_text)
                elif msg_type == "warning":
                    st.warning(msg_text)
                else:
                    st.info(msg_text)

            st.subheader("1. Запуск обробки категорії Kits")
            run_local_only = st.checkbox(
                "Тільки локальний етап (Рівень 1 + Рівень 2, 0 API-запитів)",
                value=False,
                help="Миттєво оновлює надійні збіги з Module_KitUKR (без підміни років) із 0 витрат API."
            )

            if len(unprocessed_indices) > 0:
                btn_label = (
                    f"⚡ Запустити локальний етап (0 API) для {len(unprocessed_indices)} рядків"
                    if run_local_only
                    else f"🚀 Обробити Kits (залишилось {len(unprocessed_indices)}, ліміт API: {int(max_api_calls)})"
                )
                if st.button(btn_label, type="primary"):
                    my_bar = st.progress(0, text="Підготовка бази консенсусу...")
                    status_placeholder = st.empty()

                    kits_view = df_md.loc[kits_indices]
                    unanimous_cc = build_internal_consensus(kits_view, outsource_col)

                    df_kb = kits_view[
                        kits_view["Code"].notna()
                        & kits_view["Cold chain"].astype(str).str.strip().str.lower().isin(VALID_COLD_CHAIN_LOWER)
                    ].copy()

                    api_calls_made = 0
                    local_resolved_now = 0
                    local_partial_now = 0
                    skipped_clean_now = 0
                    cache_hits_now = 0
                    consecutive_errors = 0
                    stop_processing = False
                    limit_reached = False
                    total_batch = len(unprocessed_indices)

                    for step, idx in enumerate(unprocessed_indices):
                        if stop_processing:
                            break

                        row = df_md.loc[idx]
                        outsource = norm_cell(row.get(outsource_col))
                        curr_std = norm_cell(row.get("Standard naming"))
                        curr_sub = norm_cell(row.get("Subcategory (i/a)"))
                        curr_cc = norm_cell(row.get("Cold chain"))
                        curr_code = norm_cell(row.get("Code"))
                        is_partial = bool(PARTIAL_KIT_RE.search(outsource))
                        cc_needs_fill = (curr_cc == "" or curr_cc.lower() == "not found")

                        # --- LEVEL 1: Guarded Deterministic Module_KitUKR match ---
                        matched_ref, match_type = match_in_module_kit_ukr(
                            outsource, curr_code, is_partial, ref_records, ref_by_code, ref_by_norm
                        )

                        working_std = curr_std
                        working_code = curr_code
                        working_sub = curr_sub
                        working_cc = curr_cc
                        reason_parts = []

                        if matched_ref:
                            working_code = matched_ref["code"]
                            if not is_partial:
                                working_std = matched_ref["eng"]
                            working_sub = infer_deterministic_subcat(matched_ref["eng"], curr_sub, subcat_lookup)
                            reason_parts.append(f"Module_KitUKR ({match_type}, аркуш '{matched_ref['sheet']}')")

                            # --- LEVEL 2: Sanitized internal consensus + explicit WHO cold chain/pharma rules ---
                            if cc_needs_fill:
                                ref_ctx_text = f"{outsource} {matched_ref['eng']}"
                                if COLD_CHAIN_MODULE_RE.search(ref_ctx_text):
                                    working_cc = "2° to 8°C"
                                    reason_parts.append("Cold chain: правило WHO (2° to 8°C)")
                                elif working_code in unanimous_cc:
                                    cand_cc = sanitize_cold_chain(unanimous_cc[working_code], ref_ctx_text)
                                    working_cc = cand_cc
                                    if cand_cc != unanimous_cc[working_code]:
                                        reason_parts.append(f"Cold chain: фарм-фільтр ({working_cc})")
                                    else:
                                        reason_parts.append(f"Cold chain: консенсус бази ({working_cc})")
                                elif PHARMA_MODULE_RE.search(ref_ctx_text):
                                    working_cc = "Ambient"
                                    reason_parts.append("Cold chain: фарм-модуль (Ambient)")

                        cc_resolved = (working_cc != "" and working_cc.lower() in VALID_COLD_CHAIN_LOWER)
                        sub_resolved = bool(resolve_valid_subcat(working_sub, subcat_lookup)) if subcat_lookup else bool(working_sub)

                        if matched_ref and not is_partial and cc_resolved and sub_resolved:
                            if not meaningful_equal(curr_std, working_std):
                                df_md.at[idx, "Standard naming"] = working_std
                            df_md.at[idx, "Code"] = working_code
                            df_md.at[idx, "Subcategory (i/a)"] = working_sub
                            if cc_needs_fill and working_cc:
                                df_md.at[idx, "Cold chain"] = working_cc

                            diff_txt = build_diff_summary(orig_df.loc[idx], df_md.loc[idx])
                            df_md.at[idx, CHANGE_LOG_COL] = f"[Локально | {'; '.join(reason_parts)}] {diff_txt}" if diff_txt else ""
                            st.session_state.kits_processed[idx] = True
                            local_resolved_now += 1
                            if step % 25 == 0 or step == total_batch - 1:
                                my_bar.progress((step + 1) / total_batch, text=f"Локально: {step + 1}/{total_batch} | API: {api_calls_made}")
                            continue

                        if run_local_only:
                            if matched_ref:
                                df_md.at[idx, "Code"] = working_code
                                if not is_partial and not meaningful_equal(curr_std, working_std):
                                    df_md.at[idx, "Standard naming"] = working_std
                                if working_sub != curr_sub:
                                    df_md.at[idx, "Subcategory (i/a)"] = working_sub
                                if cc_needs_fill and working_cc and working_cc.lower() in VALID_COLD_CHAIN_LOWER:
                                    df_md.at[idx, "Cold chain"] = working_cc
                                diff_txt = build_diff_summary(orig_df.loc[idx], df_md.loc[idx])
                                if diff_txt:
                                    df_md.at[idx, CHANGE_LOG_COL] = f"[Частково локально | {'; '.join(reason_parts)} | потребує ШІ] {diff_txt}"
                                local_partial_now += 1
                            if step % 25 == 0 or step == total_batch - 1:
                                my_bar.progress((step + 1) / total_batch, text=f"Локальний прохід: {step + 1}/{total_batch}")
                            continue

                        # --- LEVEL 2.2: Skip already clean non-Module_KitUKR rows if budget saver enabled ---
                        if only_problematic_ai and not matched_ref:
                            issues = row_needs_ai_cleanup(row, outsource_col, subcat_lookup)
                            if not issues:
                                st.session_state.kits_processed[idx] = True
                                skipped_clean_now += 1
                                if step % 25 == 0 or step == total_batch - 1:
                                    my_bar.progress((step + 1) / total_batch, text=f"Пропущено чистих: {skipped_clean_now} | API: {api_calls_made}")
                                continue

                        # --- LEVEL 2.5: Session Deduplication Cache ---
                        cache_key = (normalize_text(outsource), working_code, cc_needs_fill, bool(matched_ref))
                        if cache_key in st.session_state.kits_ai_cache:
                            cached = st.session_state.kits_ai_cache[cache_key]
                            # Respect Module_KitUKR lock
                            if matched_ref:
                                df_md.at[idx, "Code"] = matched_ref["code"]
                                if not is_partial and not meaningful_equal(curr_std, matched_ref["eng"]):
                                    df_md.at[idx, "Standard naming"] = matched_ref["eng"]
                                elif is_partial and cached.get("standard_naming") and not meaningful_equal(curr_std, cached["standard_naming"]):
                                    df_md.at[idx, "Standard naming"] = cached["standard_naming"]
                            else:
                                if cached.get("standard_naming") and not meaningful_equal(curr_std, cached["standard_naming"]):
                                    df_md.at[idx, "Standard naming"] = cached["standard_naming"]
                                if cached.get("code"):
                                    df_md.at[idx, "Code"] = cached["code"]

                            if cached.get("subcategory"):
                                resolved_c_sub = resolve_valid_subcat(cached["subcategory"], subcat_lookup)
                                if resolved_c_sub:
                                    df_md.at[idx, "Subcategory (i/a)"] = resolved_c_sub
                            if cc_needs_fill and cached.get("cold_chain") in VALID_COLD_CHAIN:
                                df_md.at[idx, "Cold chain"] = cached["cold_chain"]

                            diff_txt = build_diff_summary(orig_df.loc[idx], df_md.loc[idx])
                            df_md.at[idx, CHANGE_LOG_COL] = f"[ШІ-кеш | {cached.get('source', '')}] {cached.get('reason', '')} ({diff_txt})" if diff_txt else ""
                            st.session_state.kits_processed[idx] = True
                            cache_hits_now += 1
                            if step % 10 == 0 or step == total_batch - 1:
                                my_bar.progress((step + 1) / total_batch, text=f"Кеш: {step + 1}/{total_batch} | API: {api_calls_made}")
                            continue

                        # Check hard API budget limit
                        if api_calls_made >= int(max_api_calls):
                            limit_reached = True
                            break

                        # --- LEVEL 3: Gemini API + Google Search Grounding ---
                        status_placeholder.info(f"🔎 [{api_calls_made + 1}/{int(max_api_calls)}] Аналіз ШІ: {outsource[:70]}...")

                        norm_out = normalize_text(outsource)
                        out_years = extract_years(outsource)

                        # Filter Module_KitUKR candidates by compatible year
                        compat_ref = [
                            r for r in ref_records
                            if not (out_years and r["years"] and not (out_years & r["years"]))
                        ]
                        scored_ref = sorted(
                            compat_ref,
                            key=lambda x: difflib.SequenceMatcher(None, norm_out, x["norm_eng"]).ratio(),
                            reverse=True
                        )[:3]

                        if matched_ref:
                            ref_ctx = (
                                f"LOCKED MODULE_KITUKR REFERENCE (DO NOT CHANGE Code or base Standard naming):\n"
                                f"- Locked Code: '{matched_ref['code']}'\n"
                                f"- Locked Base Standard naming: '{matched_ref['eng']}' (Sheet: {matched_ref['sheet']})\n"
                            )
                        elif scored_ref:
                            ref_ctx = "SAME-YEAR MODULE_KITUKR CANDIDATES (Use ONLY if exact same kit & module):\n"
                            for r in scored_ref:
                                ref_ctx += f"- Code: '{r['code']}' | Standard naming: '{r['eng']}' (Sheet: {r['sheet']})\n"
                        else:
                            ref_ctx = "MODULE_KITUKR: No matching year/family in Module_KitUKR. Use Google Search for official WHO/MSF/Red Cross catalogue data.\n"

                        # Build year-filtered Master Dictionary RAG context
                        kb_ctx = ""
                        if not df_kb.empty:
                            kb_lines = []
                            if working_code:
                                same_code_rows = df_kb[df_kb["Code"].astype(str).str.strip() == working_code]
                                for _, kr in same_code_rows.head(2).iterrows():
                                    k_out = norm_cell(kr[outsource_col])
                                    k_yrs = extract_years(k_out)
                                    if out_years and k_yrs and not (out_years & k_yrs):
                                        continue
                                    kb_lines.append(
                                        f"- Outsource: '{k_out}' -> Std: '{clean_standard_naming(kr['Standard naming'])}', "
                                        f"Subcat: '{norm_cell(kr['Subcategory (i/a)'])}', Cold chain: '{norm_cell(kr['Cold chain'])}', Code: '{norm_cell(kr['Code'])}'"
                                    )
                            words = set(re.findall(r"\b[a-zA-Z0-9]{4,}\b", outsource.lower()))
                            kb_series = df_kb[outsource_col].dropna().astype(str)
                            if words:
                                m_kb = kb_series.str.lower().apply(lambda x: any(w in x for w in words))
                                subset = kb_series[m_kb].tolist()
                            else:
                                subset = kb_series.tolist()
                            if out_years:
                                subset = [s for s in subset if not (extract_years(s) and not (out_years & extract_years(s)))]
                            close_kb = difflib.get_close_matches(outsource, subset, n=3, cutoff=0.35)
                            for cm in close_kb:
                                mr = df_kb[df_kb[outsource_col].astype(str) == cm].iloc[0]
                                line = (
                                    f"- Outsource: '{cm}' -> Std: '{clean_standard_naming(mr['Standard naming'])}', "
                                    f"Subcat: '{norm_cell(mr['Subcategory (i/a)'])}', Cold chain: '{norm_cell(mr['Cold chain'])}', Code: '{norm_cell(mr['Code'])}'"
                                )
                                if line not in kb_lines:
                                    kb_lines.append(line)
                            if kb_lines:
                                kb_ctx = "VERIFIED SAME-YEAR MASTER DICTIONARY CONTEXT:\n" + "\n".join(kb_lines[:4]) + "\n"

                        cold_chain_instruction = (
                            'Current Cold chain is missing or "Not found". Determine the correct storage condition: '
                            '"2° to 8°C" (cold chain / vaccines / insulin without syringes / tetanus IG / muscle relaxants), '
                            '"Ambient" (ALL medicines/drugs/PEP/oral/injectable/malaria/mental health/controlled modules without cold chain — NEVER "General Cargo" for medicines!), '
                            '"General Cargo" (equipment, instruments, renewables, logistics, syringes-only, documents, PPE). '
                            'If genuinely unverifiable, return "Not found".'
                            if cc_needs_fill
                            else f'Current Cold chain is ALREADY verified as "{curr_cc}". Return "{curr_cc}" unchanged.'
                        )

                        code_lock_rule = (
                            f'- Code is LOCKED from Module_KitUKR as "{matched_ref["code"]}". Return "{matched_ref["code"]}" unchanged.'
                            if matched_ref
                            else (
                                f'- Current Code is "{working_code}". If empty or clearly wrong, USE GOOGLE SEARCH to verify the exact official WHO / MSF UniCat / ICRC / IFRC code for THIS EXACT VERSION/YEAR. '
                                f'NEVER copy a code from a different year (e.g. do NOT put an IEHK 2017 code on IEHK 2021). NEVER invent a code; if unverified, return "{working_code}".'
                            )
                        )

                        prompt = f"""
You are a WHO Humanitarian Logistics & Medical Kits Catalogue specialist (WHO, MSF UniCat, ICRC/IFRC Red Cross, UNFPA, UNICEF).
Standardize the following item from Category "Kits":

- Original outsource naming: "{outsource}"
- Current Standard naming: "{curr_std}"
- Current Subcategory (i/a): "{curr_sub}"
- Current Cold chain: "{curr_cc}"
- Current Code: "{working_code}"
- Is partial/modified kit (w/o, without, only, extended shelf-life, + extra item): {is_partial}

{ref_ctx}
{kb_ctx}

STRICT RULES:
1. Standard naming:
   - NEVER upgrade or downgrade a kit year (e.g. TESK 2017 MUST remain TESK 2017; IEHK 2021 MUST remain IEHK 2021).
   - If LOCKED MODULE_KITUKR REFERENCE is provided above and is_partial=False, return the exact Locked Base Standard naming unchanged.
   - If is_partial=True, start with the official standardized kit/module name and keep the exact exclusion/addition note cleanly at the end (fix typos like "wihout" -> "without", "blsiters" -> "blisters").
   - For older/external kits not in Module_KitUKR, USE GOOGLE SEARCH (if enabled) to verify official WHO / MSF UniCat / Red Cross naming. Fix obvious typos (e.g. "IEHK 1017" -> "IEHK 2017").
   - Formatting: single spaces only (NO double spaces, NO underscores between words like RENEWABLE_SUPPLIES).
2. Code:
   {code_lock_rule}
3. Cold chain:
   - {cold_chain_instruction}
   - Allowed values ONLY: ["2° to 8°C", "Ambient", "General Cargo", "Freezer", "-20°C", "Not found"].
4. Subcategory (i/a):
   - Select EXACTLY ONE value from this approved Subcat list (match exact spelling/case; fix wrong TESK year/module like TESK 2017 2C -> "Kit: tesk 2017 2C"):
   {valid_subcats}
5. change_reason:
   - Write a concise explanation in Ukrainian (1-2 short sentences, max 180 chars) explaining WHY each field was changed, referencing the exact catalogue/logic.

Return ONLY a valid JSON object (no commentary outside JSON) with these exact keys:
{{
  "analysis": "Brief step-by-step verification",
  "standard_naming": "Standardized English kit name",
  "subcategory": "Exact value from approved list",
  "cold_chain": "Exact allowed Cold chain value",
  "code": "Verified official code or empty string",
  "source": "Brief source name (e.g. Module_KitUKR, WHO Catalogue, MSF UniCat, ICRC)",
  "change_reason": "Коротке пояснення українською, чому внесено саме ці зміни"
}}
"""

                        gen_cfg_kwargs = {
                            "temperature": 0.1,
                            "safety_settings": SAFETY_SETTINGS,
                        }
                        if use_google_search:
                            gen_cfg_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
                        else:
                            gen_cfg_kwargs["response_mime_type"] = "application/json"

                        gen_cfg = types.GenerateContentConfig(**gen_cfg_kwargs)

                        max_retries = 3
                        success = False
                        for attempt in range(max_retries):
                            try:
                                response = client.models.generate_content(
                                    model=selected_model,
                                    contents=prompt,
                                    config=gen_cfg
                                )
                                if response and response.text:
                                    res = extract_json_object(response.text)
                                    ai_std = clean_standard_naming(res.get("standard_naming"))
                                    ai_sub_raw = norm_cell(res.get("subcategory"))
                                    ai_sub = resolve_valid_subcat(ai_sub_raw, subcat_lookup)
                                    ai_cc_raw = norm_cell(res.get("cold_chain"))
                                    ai_code = norm_cell(res.get("code"))
                                    ai_src = norm_cell(res.get("source")) or selected_model
                                    ai_reason = norm_cell(res.get("change_reason")) or norm_cell(res.get("analysis"))[:180]
                                    grounding_urls = extract_grounding_sources(response)

                                    # 1. Apply Standard naming & Code with Module_KitUKR Lock
                                    if matched_ref:
                                        df_md.at[idx, "Code"] = matched_ref["code"]
                                        if not is_partial:
                                            if not meaningful_equal(curr_std, matched_ref["eng"]):
                                                df_md.at[idx, "Standard naming"] = matched_ref["eng"]
                                        elif ai_std and not meaningful_equal(curr_std, ai_std):
                                            df_md.at[idx, "Standard naming"] = ai_std
                                    else:
                                        if ai_std and not meaningful_equal(curr_std, ai_std):
                                            df_md.at[idx, "Standard naming"] = ai_std
                                        if ai_code:
                                            df_md.at[idx, "Code"] = ai_code

                                    # 2. Apply case-insensitive resolved Subcategory
                                    if ai_sub:
                                        df_md.at[idx, "Subcategory (i/a)"] = ai_sub

                                    # 3. Apply sanitized Cold chain (only if missing/Not found)
                                    if cc_needs_fill:
                                        ctx_for_cc = f"{outsource} {norm_cell(df_md.at[idx, 'Standard naming'])}"
                                        sanitized_cc = sanitize_cold_chain(ai_cc_raw, ctx_for_cc)
                                        if sanitized_cc in VALID_COLD_CHAIN:
                                            df_md.at[idx, "Cold chain"] = sanitized_cc

                                    diff_txt = build_diff_summary(orig_df.loc[idx], df_md.loc[idx])
                                    src_full = f"{ai_src} | {grounding_urls}" if grounding_urls else ai_src
                                    if diff_txt:
                                        df_md.at[idx, CHANGE_LOG_COL] = f"[ШІ | {src_full}] {ai_reason} ({diff_txt})"
                                    else:
                                        df_md.at[idx, CHANGE_LOG_COL] = ""

                                    st.session_state.kits_processed[idx] = True
                                    st.session_state.kits_ai_cache[cache_key] = {
                                        "standard_naming": df_md.at[idx, "Standard naming"],
                                        "subcategory": df_md.at[idx, "Subcategory (i/a)"],
                                        "cold_chain": df_md.at[idx, "Cold chain"],
                                        "code": df_md.at[idx, "Code"],
                                        "source": src_full,
                                        "reason": ai_reason,
                                    }

                                    if norm_cell(df_md.at[idx, "Code"]) and norm_cell(df_md.at[idx, "Cold chain"]).lower() in VALID_COLD_CHAIN_LOWER:
                                        df_kb = pd.concat([df_kb, df_md.loc[[idx]]])

                                    api_calls_made += 1
                                    consecutive_errors = 0
                                    success = True
                                    break
                                else:
                                    status_placeholder.warning(f"⚠️ Порожня відповідь. Спроба {attempt + 1}/{max_retries}")
                                    time.sleep(2)

                            except Exception as e:
                                err_str = str(e).lower()
                                if "429" in err_str or "quota" in err_str or "exhausted" in err_str:
                                    status_placeholder.warning(f"⏳ Ліміт швидкості API (429). Пауза 60 сек... (Спроба {attempt + 1}/{max_retries})")
                                    time.sleep(60)
                                elif "billing" in err_str and "per day" not in err_str and "per minute" not in err_str:
                                    st.error(f"🛑 Критична помилка білінгу (API Key). Деталі: {e}")
                                    stop_processing = True
                                    break
                                else:
                                    if attempt < max_retries - 1:
                                        status_placeholder.warning(f"⚠️ Помилка: {e}. Повтор через 5 сек...")
                                        time.sleep(5)
                                    else:
                                        status_placeholder.error(f"🛑 Пропущено рядок {idx} після {max_retries} спроб. Помилка: {e}")
                                        df_md.at[idx, CHANGE_LOG_COL] = f"[API Error]: {str(e)[:120]}"

                        if stop_processing:
                            break

                        if not success:
                            consecutive_errors += 1
                            if consecutive_errors >= 3:
                                st.error("🛑 Отримано 3 помилки API поспіль. Цикл примусово зупинено зі збереженням усього прогресу.")
                                stop_processing = True
                                break

                        my_bar.progress((step + 1) / total_batch, text=f"Оброблено: {step + 1}/{total_batch} | API: {api_calls_made}")
                        time.sleep(1)

                    status_placeholder.empty()
                    st.session_state.kits_export_bytes = None

                    if stop_processing:
                        st.error("⚠️ Обробка перервана через помилку (див. вище). Усі попередні зміни збережено в таблиці.")
                    elif limit_reached:
                        st.session_state.kits_last_run_msg = (
                            "warning",
                            f"🛡️ Досягнуто ліміт API-запитів ({int(max_api_calls)}). "
                            f"Локально: {local_resolved_now}, пропущено чистих: {skipped_clean_now}, кеш: {cache_hits_now}, API: {api_calls_made}. "
                            "Перевірте результати в таблиці та запустіть повторно для наступної порції."
                        )
                        st.rerun()
                    else:
                        st.session_state.kits_last_run_msg = (
                            "success",
                            f"✅ Етап завершено! Локально закрито: {local_resolved_now}, частково: {local_partial_now}, "
                            f"пропущено чистих: {skipped_clean_now}, кеш: {cache_hits_now}, API: {api_calls_made}."
                        )
                        st.rerun()
            else:
                st.success("✅ Усі рядки категорії Kits оброблено!")

            # --- REVIEW & MANUAL EDIT TABLE (KITS ONLY) ---
            st.divider()
            st.subheader("2. Перевірка та ручне редагування категорії Kits")

            f_c1, f_c2 = st.columns([1, 2])
            with f_c1:
                view_filter = st.selectbox(
                    "Фільтр відображення:",
                    ["Усі рядки Kits", "Тільки змінені (зелені)", "Тільки оброблені", "Тільки не оброблені", "Де Cold chain = Not found / порожній"]
                )
            with f_c2:
                search_q = st.text_input("Пошук по outsource naming / Standard naming / Code:", placeholder="Напр. IEHK, TESK, KMED...")

            view_indices = list(kits_indices)
            if view_filter == "Тільки змінені (зелені)":
                view_indices = [i for i in view_indices if i in changed_rows_set]
            elif view_filter == "Тільки оброблені":
                view_indices = [i for i in view_indices if st.session_state.kits_processed.get(i, False)]
            elif view_filter == "Тільки не оброблені":
                view_indices = [i for i in view_indices if not st.session_state.kits_processed.get(i, False)]
            elif view_filter == "Де Cold chain = Not found / порожній":
                view_indices = [
                    i for i in view_indices
                    if norm_cell(df_md.at[i, "Cold chain"]).lower() in ("", "not found")
                ]

            if search_q.strip():
                q_low = search_q.strip().lower()
                view_indices = [
                    i for i in view_indices
                    if q_low in norm_cell(df_md.at[i, outsource_col]).lower()
                    or q_low in norm_cell(df_md.at[i, "Standard naming"]).lower()
                    or q_low in norm_cell(df_md.at[i, "Code"]).lower()
                ]

            st.caption(f"Показано рядків: **{len(view_indices)}** із {len(kits_indices)}")

            editor_df = pd.DataFrame({
                "🔄 Оброблено": [st.session_state.kits_processed.get(i, False) for i in view_indices],
                "outsource naming": [df_md.at[i, outsource_col] for i in view_indices],
                "Standard naming": [df_md.at[i, "Standard naming"] for i in view_indices],
                "Subcategory (i/a)": [df_md.at[i, "Subcategory (i/a)"] for i in view_indices],
                "Cold chain": [df_md.at[i, "Cold chain"] for i in view_indices],
                "Code": [df_md.at[i, "Code"] for i in view_indices],
                CHANGE_LOG_COL: [df_md.at[i, CHANGE_LOG_COL] for i in view_indices],
            }, index=view_indices)

            subcat_opts = sorted(set(valid_subcats) | {norm_cell(v) for v in df_md.loc[kits_indices, "Subcategory (i/a)"] if norm_cell(v)})
            cc_opts = ["2° to 8°C", "Ambient", "General Cargo", "Freezer", "-20°C", "Not found", "requires clarification"]

            edited_kits = st.data_editor(
                editor_df,
                column_config={
                    "🔄 Оброблено": st.column_config.CheckboxColumn("🔄 Оброблено"),
                    "outsource naming": st.column_config.TextColumn("outsource naming", disabled=True),
                    "Standard naming": st.column_config.TextColumn("Standard naming", width="large"),
                    "Subcategory (i/a)": st.column_config.SelectboxColumn("Subcategory (i/a)", options=subcat_opts),
                    "Cold chain": st.column_config.SelectboxColumn("Cold chain", options=cc_opts),
                    "Code": st.column_config.TextColumn("Code"),
                    CHANGE_LOG_COL: st.column_config.TextColumn(CHANGE_LOG_COL, width="large"),
                },
                width="stretch",
                height=550,
                key="kits_data_editor"
            )

            edits_detected = False
            for r_idx in edited_kits.index:
                new_proc = bool(edited_kits.at[r_idx, "🔄 Оброблено"])
                if st.session_state.kits_processed.get(r_idx) != new_proc:
                    st.session_state.kits_processed[r_idx] = new_proc

                row_manual_changed = False
                for col in TARGET_KITS_COLS:
                    if norm_cell(edited_kits.at[r_idx, col]) != norm_cell(df_md.at[r_idx, col]):
                        df_md.at[r_idx, col] = edited_kits.at[r_idx, col]
                        row_manual_changed = True
                        edits_detected = True

                if norm_cell(edited_kits.at[r_idx, CHANGE_LOG_COL]) != norm_cell(df_md.at[r_idx, CHANGE_LOG_COL]):
                    df_md.at[r_idx, CHANGE_LOG_COL] = edited_kits.at[r_idx, CHANGE_LOG_COL]
                    edits_detected = True
                elif row_manual_changed:
                    diff_txt = build_diff_summary(orig_df.loc[r_idx], df_md.loc[r_idx])
                    if diff_txt:
                        prev_log = norm_cell(df_md.at[r_idx, CHANGE_LOG_COL])
                        manual_tag = f"[Ручна правка] {diff_txt}"
                        df_md.at[r_idx, CHANGE_LOG_COL] = f"{prev_log} | {manual_tag}" if prev_log and "[Ручна правка]" not in prev_log else manual_tag
                    else:
                        df_md.at[r_idx, CHANGE_LOG_COL] = ""

            if edits_detected:
                st.session_state.kits_export_bytes = None

            # --- EXPORT SECTION (ON DEMAND) ---
            st.divider()
            st.subheader("3. Експорт результату з зеленим маркуванням та Change Log")
            final_changed_cells = compute_changed_cells(orig_df, df_md, kits_indices)
            final_data_cells = {(r, c) for (r, c) in final_changed_cells if c != CHANGE_LOG_COL}
            final_log_cells = {(r, c) for (r, c) in final_changed_cells if c == CHANGE_LOG_COL}

            st.write(
                f"Готово до маркування зеленим (`#C6EFCE`): **{len(final_data_cells)}** комірок даних + "
                f"**{len(final_log_cells)}** коментарів у колонці **`{CHANGE_LOG_COL}`** "
                f"(разом **{len(final_changed_cells)}** зелених комірок у **{len({r for r, _ in final_data_cells})}** рядках `Kits`)."
            )

            if len(final_data_cells) == 0:
                st.info("ℹ️ Змін поки немає (0 комірок). Спочатку запустіть локальний або ШІ-етап у блоці 1 вище.")
            else:
                if st.button("📦 Крок 1: Сформувати Excel із зеленим маркуванням", type="primary"):
                    with st.spinner("Генерація файлу Excel (усі аркуші + зелене маркування + Change Log)..."):
                        st.session_state.kits_export_bytes = export_kits_excel(
                            st.session_state.kits_all_sheets,
                            st.session_state.kits_target_sheet,
                            df_md,
                            final_changed_cells
                        )

                if st.session_state.get("kits_export_bytes"):
                    st.success(f"✅ Файл Excel сформовано ({len(final_changed_cells)} зелених комірок). Натисніть кнопку нижче для збереження на ПК:")
                    st.download_button(
                        label="📥 Крок 2: Завантажити оновлений файл Excel (ukr_master_database_Kits_Updated.xlsx)",
                        data=st.session_state.kits_export_bytes,
                        file_name="ukr_master_database_Kits_Updated.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="primary"
                    )

        except Exception as e:
            st.error(f"Виникла загальна помилка в режимі Kits. Деталі: {e}")
    else:
        st.info("Завантажте обидва файли (`ukr master databaes` та `Module_KitUKR_2.xlsx`) для початку роботи.")


# ==============================================================================
# MODE 2: STANDARD REVIEW CATEGORIZATION (PRESERVED STABLE PIPELINE)
# ==============================================================================
else:
    st.title("🌍 WHO Project: Автоматична каталогізація даних")
    st.markdown("Завантажте файл, відфільтруйте необхідні позиції та запустіть обробку. Колонка F залишається без змін.")

    gen_config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.1,
        safety_settings=SAFETY_SETTINGS
    )

    uploaded_file = st.file_uploader("Завантажте файл", type=["xlsx"], key="review_uploader")

    if uploaded_file is not None:
        try:
            rev_sig = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state.get("rev_file_sig") != rev_sig:
                df_head = pd.read_excel(uploaded_file, sheet_name=0, header=None, nrows=10)
                header_row = 0
                for idx, row in df_head.iterrows():
                    if any(isinstance(val, str) and "generic name" in val.lower() for val in row.values):
                        header_row = idx
                        break

                st.session_state.df = pd.read_excel(uploaded_file, sheet_name=0, header=header_row)
                for col in st.session_state.df.columns:
                    st.session_state.df[col] = st.session_state.df[col].astype(object)

                try:
                    st.session_state.sheet2 = pd.read_excel(uploaded_file, sheet_name=1)
                    st.session_state.avail_cat = st.session_state.sheet2["Category"].dropna().unique().tolist()
                    st.session_state.avail_subcat = st.session_state.sheet2["Item"].dropna().unique().tolist()
                except Exception:
                    st.session_state.sheet2 = pd.DataFrame()
                    st.session_state.avail_cat = []
                    st.session_state.avail_subcat = []

                st.session_state.df.insert(0, "🔄 Оброблено ШІ", False)
                st.session_state.rev_file_sig = rev_sig

            df = st.session_state.df
            col_names = df.columns.tolist()
            col_generic = next((c for c in col_names if "generic name" in str(c).lower()), col_names[1] if len(col_names) > 1 else col_names[-1])
            col_standard = next((c for c in col_names if "standard naming" in str(c).lower()), col_names[2] if len(col_names) > 2 else col_names[-1])
            col_category = next((c for c in col_names if "category" in str(c).lower() and "sub" not in str(c).lower()), col_names[3] if len(col_names) > 3 else col_names[-1])
            col_subcategory = next((c for c in col_names if "subcategory" in str(c).lower()), col_names[4] if len(col_names) > 4 else col_names[-1])
            col_cold_chain = next((c for c in col_names if "cold chain" in str(c).lower()), col_names[5] if len(col_names) > 5 else col_names[-1])
            col_review = next((c for c in col_names if "review" in str(c).lower()), col_names[6] if len(col_names) > 6 else col_names[-1])

            st.subheader("1. Фільтрація даних для обробки")
            f_cols = st.columns(6)
            with f_cols[0]:
                search_generic = st.text_input(f"A: {col_generic}", placeholder="Пошук...")
            with f_cols[1]:
                search_standard = st.text_input(f"B: {col_standard}", placeholder="Пошук...")
            with f_cols[2]:
                filter_cat = st.multiselect(f"C: {col_category}", options=st.session_state.avail_cat)
            with f_cols[3]:
                filter_subcat = st.multiselect(f"D: {col_subcategory}", options=st.session_state.avail_subcat)
            with f_cols[4]:
                filter_cold = st.multiselect(f"E: {col_cold_chain}", options=df[col_cold_chain].dropna().unique().tolist())
            with f_cols[5]:
                status_options = df[col_review].dropna().unique().tolist()
                default_status = ["REVIEW"] if "REVIEW" in status_options else []
                filter_status = st.multiselect(f"F: {col_review}", options=status_options, default=default_status)

            mask = pd.Series(True, index=df.index)
            if search_generic:
                mask &= df[col_generic].astype(str).str.contains(search_generic, case=False, na=False)
            if search_standard:
                mask &= df[col_standard].astype(str).str.contains(search_standard, case=False, na=False)
            if filter_cat:
                mask &= df[col_category].isin(filter_cat)
            if filter_subcat:
                mask &= df[col_subcategory].isin(filter_subcat)
            if filter_cold:
                mask &= df[col_cold_chain].isin(filter_cold)
            if filter_status:
                mask &= df[col_review].isin(filter_status)

            filtered_df = df[mask]
            st.write(f"📊 Обрано рядків для обробки: **{len(filtered_df)}** (із загальних {len(df)})")
            st.dataframe(filtered_df.head(5), width="stretch")

            if len(filtered_df) > 0:
                unprocessed_mask = mask & (st.session_state.df["🔄 Оброблено ШІ"] == False)
                unprocessed_df = st.session_state.df[unprocessed_mask]
                total_to_process = len(filtered_df)

                if len(unprocessed_df) > 0:
                    if st.button(f"🚀 Обробити відфільтровані рядки ({len(unprocessed_df)} залишилось)", type="primary"):
                        my_bar = st.progress(0, text="Обробка даних ШІ...")
                        status_placeholder = st.empty()

                        df_kb = st.session_state.df[
                            ~st.session_state.df.index.isin(filtered_df.index)
                            & st.session_state.df[col_category].notna()
                            & (st.session_state.df[col_review].astype(str).str.upper().str.strip() == "REVIEW")
                        ].copy()

                        stop_processing = False
                        processed_count = total_to_process - len(unprocessed_df)
                        consecutive_errors = 0

                        for _, (index, row) in enumerate(unprocessed_df.iterrows()):
                            if stop_processing:
                                break

                            generic_name = str(row[col_generic])
                            status_placeholder.info(f"🔄 Аналіз: {generic_name[:50]}...")

                            words = set(re.findall(r"\b[a-zA-Z]{5,}\b", generic_name.lower()))
                            kb_series = df_kb[col_generic].dropna().astype(str)
                            if words:
                                mask_kb = kb_series.str.lower().apply(lambda x: any(w in x for w in words))
                                subset = kb_series[mask_kb].tolist()
                            else:
                                subset = kb_series.tolist()

                            matches = difflib.get_close_matches(generic_name, subset, n=3, cutoff=0.3)
                            context_str = ""
                            if matches:
                                context_str = "HISTORICAL RAG CONTEXT (Only verified REVIEW data):\n"
                                for m in matches:
                                    matching_rows = df_kb[df_kb[col_generic].astype(str) == m]
                                    if not matching_rows.empty:
                                        matched_row = matching_rows.iloc[0]
                                        context_str += (
                                            f"- '{m}' -> Category: '{matched_row[col_category]}', "
                                            f"Subcat: '{matched_row[col_subcategory]}', Std Name: '{matched_row[col_standard]}'\n"
                                        )

                            prompt = f"""
You are an expert WHO data classifier and pharmacological AI.
Analyze the original product description: "{generic_name}"

{context_str}

STRICT RULES:
1. Base Categories and Subcategories must ONLY come from the provided lists. If and ONLY if you are 100% sure the item does not fit ANY available option, you may invent a new one, but you MUST append " [new]" to the end of its name.
2. IF MEDICINE:
   - Extract the primary INN (International Nonproprietary Name) and dosage (mg, g, %, IU, etc.) + volume (ml, L).
   - For complex combinations/brands (e.g. AMICITRON, GRIPOMED), extract the main active ingredient (e.g. Paracetamol) and its dose. If dose is missing, pull the standard medical dose.
   - For complex mixtures like fat emulsions, keep the compound name but format properly with volume at the end.
   - Maintain proper spacing, NO ALL CAPS.
   - Examples output format: "Paracetamol 500 mg", "Cefepime 1 g", "Sodium Chloride 0.9%, 1000 ml", "Fat emulsions 20%, 500 ml".
3. IF NON-MEDICINE (Equipment, Supplies, etc.):
   - Clean the name. Remove starting SKU/article numbers (e.g., "091166024 Item" -> "Item").
   - Remove quotes (e.g., '"Medical card"' -> 'Medical card').
   - Move volume or size from the beginning to the end (e.g., "100ML Solution" -> "Solution, 100ML").
   - Leave the rest of the valid description intact.

Provide a JSON response with exactly these keys in this STRICT order:
1. "analysis": Step-by-step reasoning.
2. "is_medicine": true or false.
3. "category": Use the list: {st.session_state.avail_cat} or add " [new]".
4. "subcategory": Use the list: {st.session_state.avail_subcat} or add " [new]".
5. "standard_naming": The cleaned and formatted name based on the rules above.
6. "cold_chain": Select EXACTLY ONE: ["2° to 8°C", "Ambient", "Freezer", "-20°C", "General Cargo"].
7. "needs_review": true ONLY IF you are 100% unable to identify the product.

Return ONLY valid JSON.
"""

                            max_retries = 3
                            success = False
                            for attempt in range(max_retries):
                                try:
                                    response = client.models.generate_content(
                                        model=selected_model,
                                        contents=prompt,
                                        config=gen_config
                                    )
                                    if response and response.text:
                                        result = extract_json_object(response.text)
                                        if result.get("needs_review") is True:
                                            st.session_state.df.at[index, col_generic] = f"{generic_name} [Needs Review]"

                                        ai_cat = result.get("category", "")
                                        ai_subcat = result.get("subcategory", "")
                                        if ai_cat and ai_cat not in st.session_state.avail_cat:
                                            st.session_state.avail_cat.append(ai_cat)
                                        if ai_subcat and ai_subcat not in st.session_state.avail_subcat:
                                            st.session_state.avail_subcat.append(ai_subcat)

                                        st.session_state.df.at[index, col_category] = ai_cat
                                        st.session_state.df.at[index, col_subcategory] = ai_subcat
                                        st.session_state.df.at[index, col_standard] = result.get("standard_naming", "")
                                        st.session_state.df.at[index, col_cold_chain] = result.get("cold_chain", "")
                                        st.session_state.df.at[index, "🔄 Оброблено ШІ"] = True

                                        new_row = st.session_state.df.loc[[index]]
                                        df_kb = pd.concat([df_kb, new_row])
                                        success = True
                                        consecutive_errors = 0
                                        break
                                    else:
                                        status_placeholder.warning(f"⚠️ Порожня відповідь. Спроба {attempt + 1}/{max_retries}")
                                        time.sleep(2)
                                except Exception as e:
                                    error_msg = str(e).lower()
                                    if "429" in error_msg or "quota" in error_msg or "exhausted" in error_msg:
                                        status_placeholder.warning(f"⏳ Ліміт швидкості API. Очікуємо 60 сек... (Спроба {attempt + 1}/{max_retries})")
                                        time.sleep(60)
                                    elif "billing" in error_msg and "per day" not in error_msg and "per minute" not in error_msg:
                                        st.error(f"🛑 Критична помилка фінансування (API Key). Деталі: {e}")
                                        stop_processing = True
                                        break
                                    else:
                                        if attempt < max_retries - 1:
                                            status_placeholder.warning(f"⚠️ Помилка: {e}. Повторна спроба через 5 сек...")
                                            time.sleep(5)
                                        else:
                                            status_placeholder.error(f"🛑 Пропущено рядок {index} після {max_retries} спроб. Помилка: {e}")
                                            st.session_state.df.at[index, col_generic] = f"{generic_name} [API Error]"
                                            st.session_state.df.at[index, "🔄 Оброблено ШІ"] = True

                            if stop_processing:
                                break

                            if not success and not stop_processing:
                                consecutive_errors += 1
                                if consecutive_errors >= 3:
                                    st.error("🛑 Отримано 3 помилки API поспіль. Процес примусово зупинено.")
                                    stop_processing = True
                                    break

                            processed_count += 1
                            my_bar.progress(processed_count / total_to_process, text=f"Обробка: {processed_count}/{total_to_process}")
                            time.sleep(1)

                        status_placeholder.empty()
                        if stop_processing:
                            st.error("⚠️ Обробка перервана через критичну помилку. Вже оброблені дані збережено.")
                        else:
                            st.success("✅ AI-обробка завершена!")
                            st.rerun()
                else:
                    st.success("✅ Всі відфільтровані рядки вже оброблено!")

            st.divider()
            st.subheader("2. Перевірка, редагування та експорт")
            col_config = {
                col_category: st.column_config.SelectboxColumn(col_category, options=st.session_state.avail_cat, required=True),
                col_subcategory: st.column_config.SelectboxColumn(col_subcategory, options=st.session_state.avail_subcat, required=True),
                col_cold_chain: st.column_config.SelectboxColumn(col_cold_chain, options=VALID_COLD_CHAIN, required=False)
            }
            edited_df = st.data_editor(
                st.session_state.df,
                column_config=col_config,
                width="stretch",
                height=600,
                key="main_editor"
            )
            if not edited_df.equals(st.session_state.df):
                st.session_state.df.update(edited_df)

            export_df = st.session_state.df.drop(columns=["🔄 Оброблено ШІ"])
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
                export_df.to_excel(writer, sheet_name="Sheet1", index=False)
                if not st.session_state.sheet2.empty:
                    st.session_state.sheet2.to_excel(writer, sheet_name="Sheet2", index=False)

            st.download_button(
                label="📥 Завантажити оновлений файл Excel",
                data=output.getvalue(),
                file_name="Book3_classified2_RAG_Updated.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary"
            )
        except Exception as e:
            st.error(f"Виникла загальна помилка додатку. Деталі: {e}")
