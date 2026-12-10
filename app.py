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

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        api_key = None

if not api_key:
    st.error("API ключ не знайдено. Перевірте .env локально або Secrets на Streamlit Cloud.")
    st.stop()

client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=120000))

SAFETY_SETTINGS = [
    types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, threshold=types.HarmBlockThreshold.BLOCK_NONE),
    types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_HARASSMENT, threshold=types.HarmBlockThreshold.BLOCK_NONE),
    types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH, threshold=types.HarmBlockThreshold.BLOCK_NONE),
    types.SafetySetting(category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT, threshold=types.HarmBlockThreshold.BLOCK_NONE),
]

AVAILABLE_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash"]
VALID_COLD_CHAIN = ["2° to 8°C", "Ambient", "General Cargo", "Freezer", "-20°C"]
VALID_COLD_CHAIN_LOWER = {v.lower() for v in VALID_COLD_CHAIN}
TARGET_KITS_COLS = ["Standard naming", "Subcategory (i/a)", "Cold chain", "Code"]
CHANGE_LOG_COL = "Change Log"

PARTIAL_KIT_RE = re.compile(r'(\bwithout\b|\bw/o\b|\bmissing\b|\bonly\b|extended shelf[\s\-]*life|\bsans\b|\bbasket\b|\bwith extra\b|\s\+\s)', re.IGNORECASE)
YEAR_RE = re.compile(r'\b(20\d{2})\b')
ANY_YEAR_TYPO_RE = re.compile(r'\b(10\d{2}|20\d{2})\b')
COLD_CHAIN_MODULE_RE = re.compile(r'(cold\s*chain|\bvaccines?\b(?!\s*,?\s*supplies)|\btetanus\s*ig\b|muscle\s*relaxant|\binsulin\b(?!.*syringe))', re.IGNORECASE)
COLD_CHAIN_EXCLUSION_RE = re.compile(r'((w/o|without)\s+cold\s*chain|only\s*,?\s*syringes|without\s+insulin|\bvaccines?\s*,?\s*supplies)', re.IGNORECASE)
PHARMA_MODULE_RE = re.compile(r'\b(medicines?|drugs?|injectables?|oral|pep|malaria|mental\s+health|controlled|antidote)\b', re.IGNORECASE)
MODULE_TOKEN_RE = re.compile(r'\b(1[abc]\d*|2[abc]\d*|[12]\.\d|set\s*\d+[abc]?\d*)\b', re.IGNORECASE)

CRITICAL_MARKERS = {
    "sam", "malaria", "oral", "injectable", "injectables", "controlled", "basic", "supplementary",
    "cold", "insulin", "syringes", "syringe", "equipment", "renewables", "renewable", "drugs",
    "medicines", "medicine", "mild", "severe", "mental", "pep", "glucometer", "vacutainers",
    "collection", "transfusion", "testing", "infusions", "infusion", "disinfectants", "gloves",
    "anaesthesia", "injection", "dressing", "burns", "plaster", "sterilisation", "drainage",
    "sutures", "urine", "collars", "splints", "intubation", "amputation", "craniotomy", "laparotomy",
    "debridement", "thoracotomy", "vascular", "gynaecology", "embryotomy", "ophthalmic",
    "orthoplastic", "traction", "airway", "central", "periphery", "community",
}


def norm_cell(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return ""
    return str(val).strip()


def has_raw_newlines(val) -> bool:
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return False
    s = str(val)
    return ("\n" in s) or ("\r" in s) or ("_x000D_" in s)


def collapse_spaces(val: str) -> str:
    s = norm_cell(val).replace("_x000D_", " ").replace("\r", " ").replace("\n", " ").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip()


def clean_standard_naming(name: str) -> str:
    s = norm_cell(name).replace("_x000D_", " ").replace("\r", " ").replace("\n", " ").replace("\xa0", " ")
    if not s:
        return ""
    s = re.sub(r"\(TESK 2019\s+y\s+module", "(TESK 2019 module", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=[A-Za-z])_(?=[A-Za-z])", " ", s)
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r",\s*", ", ", s)
    return re.sub(r"\s{2,}", " ", s).strip()


def meaningful_equal(old_val, new_val) -> bool:
    if has_raw_newlines(old_val) and not has_raw_newlines(new_val):
        return False
    return collapse_spaces(old_val) == collapse_spaces(new_val)


def normalize_text(s: str) -> str:
    s = str(s).lower().replace("_x000D_", " ").replace("\r", " ").replace("\n", " ").replace("\xa0", " ")
    s = s.translate(str.maketrans("авекмнорстхАВЕКМНОРСТХ", "abekmhopctxABEKMHOPCTX"))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s)).strip()


def normalize_code(c: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(c).upper().strip())


def extract_years(s: str) -> set:
    return set(YEAR_RE.findall(str(s)))


def extract_markers(norm_s: str) -> set:
    return set(norm_s.split()) & CRITICAL_MARKERS


def extract_module_tokens(norm_s: str) -> set:
    return {re.sub(r"\s+", "", m.lower()) for m in MODULE_TOKEN_RE.findall(norm_s)}


def is_true_cold_chain(text: str) -> bool:
    ctx = norm_cell(text)
    return bool(ctx) and not COLD_CHAIN_EXCLUSION_RE.search(ctx) and bool(COLD_CHAIN_MODULE_RE.search(ctx))


def normalize_cold_chain(val: str) -> str:
    s = collapse_spaces(val)
    if not s:
        return ""
    low = s.lower()
    if low in ("2° to 8°c", "2 to 8°c", "2-8°c", "2°c to 8°c", "2° до 8°c", "2 до 8°c", "2-8 c", "2 to 8 c", "2°c - 8°c") or re.search(r"2\s*°?\s*c?\s*(to|до|-|–)\s*8\s*°?\s*c", low):
        return "2° to 8°C"
    if low == "ambient":
        return "Ambient"
    if low == "general cargo":
        return "General Cargo"
    if low == "freezer":
        return "Freezer"
    if low in ("-20°c", "-20 c", "-20° c"):
        return "-20°C"
    if low == "not found":
        return "Not found"
    return s


def sanitize_cold_chain(candidate_cc: str, text_context: str) -> str:
    cc = normalize_cold_chain(candidate_cc)
    ctx = norm_cell(text_context)
    if is_true_cold_chain(ctx):
        return "2° to 8°C" if cc in ("", "Not found", "General Cargo", "Ambient") else cc
    if PHARMA_MODULE_RE.search(ctx) and cc == "General Cargo":
        return "Ambient"
    return cc


def validate_ai_code(ai_code: str, final_std: str, outsource: str, curr_code: str, known_codes: set) -> str:
    c = norm_cell(ai_code)
    if not c:
        return ""
    ctx_years = extract_years(final_std) or extract_years(outsource)
    c_up = c.upper()
    if (c_up.startswith("KMEDIEH") or c_up.startswith("KMEDTES")) and c_up.endswith("A1") and len(c_up) < 15:
        close = difflib.get_close_matches(c_up, [k for k in known_codes if len(k) == 15], n=1, cutoff=0.82)
        return close[0] if close else curr_code
    if "2022" in ctx_years and c_up.startswith("KMEDTESKN"):
        cand = "KMEDTESKM" + c_up[9:]
        return cand if cand in known_codes else curr_code
    if "2024" in ctx_years and c_up.startswith("KMEDTESKM"):
        cand = "KMEDTESKN" + c_up[9:]
        return cand if cand in known_codes else curr_code
    if "2024" in ctx_years and c_up.startswith("KMEDIEHK") and not c_up.startswith("KMEDIEHK24"):
        return curr_code
    return c


def build_subcat_lookup(valid_subcats: list) -> dict:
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
    c = norm_cell(candidate)
    if not c:
        return ""
    if not subcat_lookup:
        return c
    key = re.sub(r"\s+", " ", c.lower())
    if key in subcat_lookup:
        return subcat_lookup[key]
    key_ns = key.replace(" :", ":").replace(": ", ":")
    for k, orig in subcat_lookup.items():
        if k.replace(": ", ":") == key_ns:
            return orig
    return ""


def row_needs_ai_cleanup(row: pd.Series, outsource_col: str, subcat_lookup: dict) -> list:
    out, std_raw = norm_cell(row.get(outsource_col)), row.get("Standard naming")
    std, sub, cc, code = norm_cell(std_raw), norm_cell(row.get("Subcategory (i/a)")), norm_cell(row.get("Cold chain")), norm_cell(row.get("Code"))
    reasons = []
    if cc.lower() not in VALID_COLD_CHAIN_LOWER:
        reasons.append("missing_cc")
    if cc == "General Cargo" and (PHARMA_MODULE_RE.search(out) or is_true_cold_chain(out)):
        reasons.append("pharma_gc")
    if not code:
        reasons.append("missing_code")
    if not std or has_raw_newlines(std_raw):
        reasons.append("std_issue")
    if subcat_lookup and not resolve_valid_subcat(sub, subcat_lookup):
        reasons.append("invalid_subcat")
    y_out, y_std = set(ANY_YEAR_TYPO_RE.findall(out)), set(ANY_YEAR_TYPO_RE.findall(std))
    if any(y.startswith("10") for y in y_std) or (y_out and y_std and not (y_out & y_std)):
        reasons.append("year_issue")
    if "tesk" in out.lower() and "tesk" in sub.lower():
        out_yr, sub_yr = extract_years(out.lower()), extract_years(sub.lower())
        if out_yr and sub_yr and not (out_yr & sub_yr):
            reasons.append("subcat_year")
    if any(t in std.lower() for t in ("wihout", "blsiters", "whithout", "witout")):
        reasons.append("typo")
    out_m, std_m = extract_markers(normalize_text(out)), extract_markers(normalize_text(std))
    if ("pep" in out_m and "equipment" in std_m) or ("central" in out_m and "periphery" in std_m) or ("periphery" in out_m and "central" in std_m) or ("craniotomy" in out_m and "thoracotomy" in std_m):
        reasons.append("module_mismatch")
    return reasons


def extract_json_object(text: str) -> dict:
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
    depth, in_str, escape = 0, False, False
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
    xls_r = pd.ExcelFile(file_obj)
    records = []
    code_pattern = re.compile(r"^(KMED|LEQT|KMSI|KSUR)[A-Z0-9\-]{6,}$")
    for sheet in xls_r.sheet_names:
        df_s = pd.read_excel(xls_r, sheet_name=sheet, header=None)
        for _, row in df_s.iterrows():
            for c_idx, val in enumerate(row):
                if isinstance(val, str) and code_pattern.match(val.strip()):
                    v = val.strip()
                    ukr = collapse_spaces(row.iloc[c_idx + 1]) if c_idx + 1 < len(row) else ""
                    eng_raw = collapse_spaces(row.iloc[c_idx + 2]) if c_idx + 2 < len(row) else ""
                    eng = re.sub(r"\(TESK 2019\s+y\s+module", "(TESK 2019 module", eng_raw, flags=re.IGNORECASE)
                    if v == "KMEDTESM1AI--A1" and (len(eng) < 10 or any("а" <= ch <= "я" for ch in eng.lower())):
                        eng = "(TESK 2019 module 1A) SET, DRUGS, INFUSIONS"
                    if eng:
                        norm_eng = normalize_text(eng)
                        records.append({
                            "sheet": sheet.strip(), "code": v, "norm_code": normalize_code(v),
                            "eng": eng, "norm_eng": norm_eng, "years": extract_years(eng),
                            "markers": extract_markers(norm_eng), "mod_tokens": extract_module_tokens(norm_eng), "ukr": ukr,
                        })
    return records


def infer_deterministic_subcat(ref_eng: str, current_subcat: str, subcat_lookup: dict) -> str:
    low = ref_eng.lower()
    def pick(c: str) -> str:
        r = resolve_valid_subcat(c, subcat_lookup)
        return r if r else current_subcat
    if "iehk" in low: return pick("kit: IEHK")
    if "ncdk" in low or "non communicable diseases kit" in low: return pick("kit: NCDK")
    if "ped-sam" in low or "paediatric-sam" in low: return pick("kit: PED-SAM")
    if "measles" in low: return pick("kit: Measles")
    if "cttk" in low or "ctt kit" in low or "collection testing and transfusion" in low: return pick("kit: CTTK")
    if "major trauma" in low:
        if "backpack" in low: return pick("kit: trauma backpack")
        if norm_cell(current_subcat).lower() in ("kit: trauma", "kit: trauma backpack"):
            return resolve_valid_subcat(current_subcat, subcat_lookup) or current_subcat
        return pick("kit: trauma")
    if "tesk 2019" in low:
        if "module 1a" in low or "mod 1a" in low: return pick("Kit: tesk 2019 1A")
        if "module 1b" in low or "mod 1b" in low: return pick("Kit: tesk 2019 1B")
        if "module 1c" in low or "mod 1c" in low: return pick("Kit: tesk 2019 1C")
        return pick("kit: TESK")
    if "tesk 2024" in low:
        if "mod 2a" in low or "module 2a" in low: return pick("Kits: TESK 2024 2A")
        if "mod 2b" in low or "module 2b" in low: return pick("Kit: TESK 2024 2B")
        return pick("kit: TESK")
    if "tesk 2022" in low: return pick("kit: TESK")
    return resolve_valid_subcat(current_subcat, subcat_lookup) or current_subcat


def match_in_module_kit_ukr(outsource: str, code: str, is_partial: bool, ref_records: list, ref_by_code: dict, ref_by_norm: dict, is_en: bool = False):
    out_years, norm_out = extract_years(outsource), normalize_text(outsource)
    candidates = ref_by_code.get(code) or (ref_by_norm.get(normalize_code(code)) if code else None)
    if candidates:
        if len(candidates) == 1:
            cand = candidates[0]
            if out_years and cand["years"] and not (out_years & cand["years"]):
                return None, None
            return cand, ("exact code" if is_en else "точний код")
        best = max(candidates, key=lambda x: difflib.SequenceMatcher(None, norm_out, x["norm_eng"]).ratio())
        if difflib.SequenceMatcher(None, norm_out, best["norm_eng"]).ratio() >= 0.45:
            return best, ("code+name" if is_en else "код+назва")
    if not is_partial:
        for ec in re.findall(r"\b(KMED|LEQT|KMSI|KSUR)[A-Z0-9\-]{6,}\b", outsource.upper()):
            cands = ref_by_code.get(ec) or ref_by_norm.get(normalize_code(ec))
            if cands and len(cands) == 1 and not (out_years and cands[0]["years"] and not (out_years & cands[0]["years"])):
                return cands[0], ("code in name" if is_en else "код у назві")
    if not is_partial and ref_records:
        out_markers, out_mods = extract_markers(norm_out), extract_module_tokens(norm_out)
        best, best_score = None, 0.0
        for r in ref_records:
            if (out_years and r["years"] and not (out_years & r["years"])) or (out_markers and not out_markers.issubset(r["markers"])) or (out_mods and r["mod_tokens"] and not (out_mods & r["mod_tokens"])):
                continue
            sm = difflib.SequenceMatcher(None, norm_out, r["norm_eng"])
            if sm.quick_ratio() < 0.94:
                continue
            sc = sm.ratio()
            if sc > best_score:
                best_score, best = sc, r
        if best and best_score >= 0.94:
            return best, (f"name ({best_score:.0%})" if is_en else f"назва ({best_score:.0%})")
    return None, None


def build_internal_consensus(kits_df: pd.DataFrame, outsource_col: str) -> dict:
    code_to_cc = {}
    for _, r in kits_df.iterrows():
        c, cc = norm_cell(r.get("Code")), norm_cell(r.get("Cold chain"))
        if c and cc.lower() in VALID_COLD_CHAIN_LOWER:
            safe_cc = sanitize_cold_chain(cc, f"{norm_cell(r.get(outsource_col))} {norm_cell(r.get('Standard naming'))}")
            code_to_cc.setdefault(c, set()).add(safe_cc)
    return {c: next(iter(vals)) for c, vals in code_to_cc.items() if len(vals) == 1}


def extract_grounding_sources(response) -> str:
    urls = []
    try:
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            gm = getattr(candidates[0], "grounding_metadata", None)
            if gm:
                for ch in (getattr(gm, "grounding_chunks", None) or []):
                    web = getattr(ch, "web", None)
                    if web:
                        t, u = getattr(web, "title", "") or "", getattr(web, "uri", "") or ""
                        if t or u:
                            urls.append(f"{t} ({u})" if t and u else (t or u))
                if not urls:
                    qs = getattr(gm, "web_search_queries", None) or []
                    if qs:
                        urls.append("Search: " + ", ".join(str(q) for q in qs[:2]))
    except Exception:
        pass
    return "; ".join(urls[:3])


def build_diff_summary(orig_row: pd.Series, curr_row: pd.Series) -> str:
    parts = []
    for col in TARGET_KITS_COLS:
        old_raw, new_raw = orig_row.get(col), curr_row.get(col)
        if not meaningful_equal(old_raw, new_raw):
            old_v = norm_cell(old_raw).replace("\n", "↵") or "∅"
            new_v = norm_cell(new_raw).replace("\n", "↵") or "∅"
            parts.append(f"{col}: '{old_v[:42] + '...' if len(old_v) > 45 else old_v}' → '{new_v[:42] + '...' if len(new_v) > 45 else new_v}'")
    return "; ".join(parts)


def compute_changed_cells(orig_df: pd.DataFrame, curr_df: pd.DataFrame, kits_indices) -> set:
    changed = set()
    for idx in kits_indices:
        row_changed = False
        for col in TARGET_KITS_COLS:
            if col in orig_df.columns and col in curr_df.columns and not meaningful_equal(orig_df.at[idx, col], curr_df.at[idx, col]):
                changed.add((idx, col))
                row_changed = True
        if row_changed and CHANGE_LOG_COL in curr_df.columns and norm_cell(curr_df.at[idx, CHANGE_LOG_COL]):
            changed.add((idx, CHANGE_LOG_COL))
    return changed


def export_kits_excel(all_sheets: dict, target_sheet_name: str, updated_df: pd.DataFrame, changed_cells: set) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        green_fmt = writer.book.add_format({"bg_color": "#C6EFCE", "font_color": "#006100"})
        for s_name, s_df in all_sheets.items():
            df_w = updated_df if s_name == target_sheet_name else s_df
            df_w.to_excel(writer, sheet_name=s_name, index=False)
            if s_name == target_sheet_name and changed_cells:
                ws = writer.sheets[s_name]
                col_map = {c: i for i, c in enumerate(df_w.columns)}
                if CHANGE_LOG_COL in col_map:
                    ws.set_column(col_map[CHANGE_LOG_COL], col_map[CHANGE_LOG_COL], 60)
                for (r_idx, c_name) in changed_cells:
                    if c_name in col_map and r_idx in df_w.index:
                        val = df_w.at[r_idx, c_name]
                        ws.write(int(r_idx) + 1, col_map[c_name], "" if pd.isna(val) else val, green_fmt)
    return output.getvalue()


with st.sidebar:
    st.header("⚙️ Налаштування")
    app_mode = st.radio("Режим роботи:", ["📦 Категорія Kits (Master Dictionary)", "🌍 Стандартна каталогізація (REVIEW)"], index=0)
    selected_model = st.selectbox("Модель Gemini:", options=AVAILABLE_MODELS, index=0, help="Рекомендовано gemini-3.8-flash (~$1.81 за повний прогін).")
    if app_mode == "📦 Категорія Kits (Master Dictionary)":
        log_lang = st.radio("🌐 Мова коментарів (Change Log):", ["Українська (UKR)", "English (ENG)"], index=0, horizontal=True)
        is_en_log = log_lang.startswith("English")
        use_google_search = st.checkbox("🔎 Увімкнути Google Search Grounding", value=True, help="5000 запитів/міс. безкоштовно на Gemini 3.x.")
        only_problematic_ai = st.checkbox("💰 Обробляти ШІ лише проблемні рядки", value=False, help="Знято для повного прогону всіх 836 рядків Kits.")
        max_api_calls = st.number_input("🛡️ Ліміт API-запитів за один запуск", min_value=1, max_value=1000, value=650, step=50)


# ==============================================================================
# MODE 1: KITS CATEGORIZATION
# ==============================================================================
if app_mode == "📦 Категорія Kits (Master Dictionary)":
    st.title("📦 WHO Project: Обробка категорії Kits")
    st.markdown("Відбираються **виключно рядки `Category = Kits`** з аркуша `Master Dictionary`. Змінені комірки та колонка **`Change Log`** маркуються зеленим.")

    col_u1, col_u2 = st.columns(2)
    master_file = col_u1.file_uploader("1. Головний файл (Master Database .xlsx)", type=["xlsx"], key="kits_master_uploader")
    ref_file = col_u2.file_uploader("2. Еталонний файл (Module_KitUKR .xlsx)", type=["xlsx"], key="kits_ref_uploader")

    if master_file is not None and ref_file is not None:
        try:
            file_sig = f"{master_file.name}_{master_file.size}_{ref_file.name}_{ref_file.size}"
            if st.session_state.get("kits_file_sig") != file_sig:
                with st.spinner("Завантаження Master Database та парсинг Module_KitUKR..."):
                    xls_master = pd.ExcelFile(master_file)
                    all_sheets = {s: pd.read_excel(xls_master, sheet_name=s) for s in xls_master.sheet_names}
                    target_sheet = "Master Dictionary" if "Master Dictionary" in all_sheets else xls_master.sheet_names[0]
                    df_md = all_sheets[target_sheet].reset_index(drop=True)
                    for c in df_md.columns:
                        df_md[c] = df_md[c].astype(object)
                    if CHANGE_LOG_COL not in df_md.columns:
                        df_md[CHANGE_LOG_COL] = ""

                    outsource_col = next((c for c in df_md.columns if "outsource" in str(c).lower() or "partner naming" in str(c).lower()), df_md.columns[0])
                    valid_kit_subcats = []
                    if "Subcat list" in all_sheets:
                        df_sub = all_sheets["Subcat list"]
                        if "Category" in df_sub.columns and "Item" in df_sub.columns:
                            valid_kit_subcats = sorted(df_sub[df_sub["Category"].astype(str).str.strip().str.lower() == "kits"]["Item"].dropna().astype(str).str.strip().unique().tolist())

                    ref_records = parse_module_kit_ukr(ref_file)
                    ref_by_code, ref_by_norm = {}, {}
                    for r in ref_records:
                        ref_by_code.setdefault(r["code"], []).append(r)
                        ref_by_norm.setdefault(r["norm_code"], []).append(r)

                    kits_indices = df_md[df_md["Category"].astype(str).str.strip().str.lower() == "kits"].index.tolist()
                    known_codes = set(df_md["Code"].dropna().astype(str).str.strip()) | {r["code"] for r in ref_records}

                    st.session_state.update({
                        "kits_file_sig": file_sig, "kits_all_sheets": all_sheets, "kits_target_sheet": target_sheet,
                        "kits_outsource_col": outsource_col, "kits_orig_df": df_md.copy(deep=True), "kits_df": df_md.copy(deep=True),
                        "kits_indices": kits_indices, "kits_valid_subcats": valid_kit_subcats,
                        "kits_subcat_lookup": build_subcat_lookup(valid_kit_subcats), "kits_ref_records": ref_records,
                        "kits_ref_by_code": ref_by_code, "kits_ref_by_norm": ref_by_norm, "kits_known_codes": known_codes,
                        "kits_processed": {idx: False for idx in kits_indices}, "kits_ai_cache": {},
                        "kits_export_bytes": None, "kits_last_run_msg": None,
                    })

            df_md, orig_df = st.session_state.kits_df, st.session_state.kits_orig_df
            outsource_col, kits_indices = st.session_state.kits_outsource_col, st.session_state.kits_indices
            valid_subcats, subcat_lookup = st.session_state.kits_valid_subcats, st.session_state.kits_subcat_lookup
            ref_records, ref_by_code, ref_by_norm = st.session_state.kits_ref_records, st.session_state.kits_ref_by_code, st.session_state.kits_ref_by_norm
            known_codes = st.session_state.kits_known_codes

            if outsource_col != "outsource naming":
                st.warning(f"⚠️ Заголовок колонки A: `{repr(outsource_col)}` замість `outsource naming`.")
            if "Gj" in df_md.columns:
                st.warning("⚠️ Колонка 18 має заголовок `Gj` замість `Column4`. Завантажте чистий `ukr master databaes (1).xlsx`.")

            changed_cells = compute_changed_cells(orig_df, df_md, kits_indices)
            changed_data_cells = {(r, c) for (r, c) in changed_cells if c != CHANGE_LOG_COL}
            changed_rows_set = {r for (r, _) in changed_data_cells}
            processed_total = sum(1 for i in kits_indices if st.session_state.kits_processed.get(i, False))
            unprocessed_indices = [i for i in kits_indices if not st.session_state.kits_processed.get(i, False)]

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Всього рядків у базі", f"{len(df_md):,}")
            m2.metric("Рядків Kits", len(kits_indices))
            m3.metric("Еталонних кодів", len(ref_records))
            m4.metric("Оброблено Kits", f"{processed_total} / {len(kits_indices)}")
            m5.metric("Змінено комірок даних", len(changed_data_cells))

            if st.session_state.get("kits_last_run_msg"):
                mt, tx = st.session_state.kits_last_run_msg
                (st.success if mt == "success" else st.warning if mt == "warning" else st.info)(tx)

            st.subheader("1. Запуск обробки категорії Kits")
            run_local_only = st.checkbox("Тільки локальний етап (Рівень 1 + Рівень 2, 0 API-запитів)", value=False)

            if unprocessed_indices:
                btn_label = (
                    f"⚡ Запустити локальний етап (0 API) для {len(unprocessed_indices)} рядків"
                    if run_local_only
                    else f"🚀 Обробити Kits ({len(unprocessed_indices)} залишилось | {selected_model} | Log: {'ENG' if is_en_log else 'UKR'} | ліміт: {int(max_api_calls)})"
                )
                if st.button(btn_label, type="primary"):
                    my_bar = st.progress(0, text="Підготовка бази консенсусу...")
                    status_placeholder = st.empty()
                    kits_view = df_md.loc[kits_indices]
                    unanimous_cc = build_internal_consensus(kits_view, outsource_col)
                    df_kb = kits_view[kits_view["Code"].notna() & kits_view["Cold chain"].astype(str).str.strip().str.lower().isin(VALID_COLD_CHAIN_LOWER)].copy()

                    api_calls_made = local_resolved_now = local_partial_now = skipped_clean_now = cache_hits_now = consecutive_errors = 0
                    stop_processing = limit_reached = False
                    total_batch = len(unprocessed_indices)

                    lbl_local = "Local" if is_en_log else "Локально"
                    lbl_partial = "Partial Local" if is_en_log else "Частково локально"
                    lbl_needs_ai = "needs AI" if is_en_log else "потребує ШІ"
                    lbl_ai = "AI" if is_en_log else "ШІ"
                    lbl_cache = "AI-Cache" if is_en_log else "ШІ-кеш"
                    lbl_sheet = "sheet" if is_en_log else "аркуш"

                    for step, idx in enumerate(unprocessed_indices):
                        if stop_processing:
                            break
                        row = df_md.loc[idx]
                        outsource = norm_cell(row.get(outsource_col))
                        curr_std_raw = row.get("Standard naming")
                        curr_std, curr_sub = norm_cell(curr_std_raw), norm_cell(row.get("Subcategory (i/a)"))
                        curr_cc, curr_code = norm_cell(row.get("Cold chain")), norm_cell(row.get("Code"))
                        is_partial = bool(PARTIAL_KIT_RE.search(outsource))

                        cc_is_missing = curr_cc == "" or curr_cc.lower() == "not found"
                        cc_is_pharma_gc = curr_cc == "General Cargo" and (bool(PHARMA_MODULE_RE.search(outsource)) or is_true_cold_chain(outsource))
                        cc_needs_fix = cc_is_missing or cc_is_pharma_gc

                        matched_ref, match_type = match_in_module_kit_ukr(outsource, curr_code, is_partial, ref_records, ref_by_code, ref_by_norm, is_en=is_en_log)
                        working_std, working_code, working_sub, working_cc = curr_std, curr_code, curr_sub, curr_cc
                        reason_parts = []

                        if matched_ref:
                            working_code = matched_ref["code"]
                            if not is_partial:
                                working_std = matched_ref["eng"]
                            working_sub = infer_deterministic_subcat(matched_ref["eng"], curr_sub, subcat_lookup)
                            reason_parts.append(f"Module_KitUKR ({match_type}, {lbl_sheet} '{matched_ref['sheet']}')")
                            if cc_needs_fix:
                                ref_ctx_text = f"{outsource} {matched_ref['eng']}"
                                if is_true_cold_chain(ref_ctx_text):
                                    working_cc = "2° to 8°C"
                                    reason_parts.append("Cold chain: WHO rule (2° to 8°C)" if is_en_log else "Cold chain: правило WHO (2° to 8°C)")
                                elif PHARMA_MODULE_RE.search(ref_ctx_text) and (cc_is_pharma_gc or working_code not in unanimous_cc):
                                    working_cc = "Ambient"
                                    reason_parts.append("Cold chain: pharma module (Ambient)" if is_en_log else "Cold chain: фарм-модуль (Ambient)")
                                elif working_code in unanimous_cc:
                                    cand_cc = sanitize_cold_chain(unanimous_cc[working_code], ref_ctx_text)
                                    working_cc = cand_cc
                                    if cand_cc != unanimous_cc[working_code]:
                                        reason_parts.append(f"Cold chain: pharma guard ({working_cc})" if is_en_log else f"Cold chain: фарм-фільтр ({working_cc})")
                                    else:
                                        reason_parts.append(f"Cold chain: DB consensus ({working_cc})" if is_en_log else f"Cold chain: консенсус бази ({working_cc})")

                        cc_resolved = (working_cc.lower() in VALID_COLD_CHAIN_LOWER) and not (working_cc == "General Cargo" and (bool(PHARMA_MODULE_RE.search(outsource)) or is_true_cold_chain(outsource)))
                        sub_resolved = bool(resolve_valid_subcat(working_sub, subcat_lookup)) if subcat_lookup else bool(working_sub)

                        if matched_ref and not is_partial and cc_resolved and sub_resolved:
                            if not meaningful_equal(curr_std_raw, working_std):
                                df_md.at[idx, "Standard naming"] = working_std
                            df_md.at[idx, "Code"] = working_code
                            df_md.at[idx, "Subcategory (i/a)"] = working_sub
                            if cc_needs_fix and working_cc:
                                df_md.at[idx, "Cold chain"] = working_cc
                            diff_txt = build_diff_summary(orig_df.loc[idx], df_md.loc[idx])
                            df_md.at[idx, CHANGE_LOG_COL] = f"[{lbl_local} | {'; '.join(reason_parts)}] {diff_txt}" if diff_txt else ""
                            st.session_state.kits_processed[idx] = True
                            local_resolved_now += 1
                            if step % 25 == 0 or step == total_batch - 1:
                                my_bar.progress((step + 1) / total_batch, text=f"Локально: {step + 1}/{total_batch} | API: {api_calls_made}")
                            continue

                        if run_local_only:
                            if matched_ref:
                                df_md.at[idx, "Code"] = working_code
                                if not is_partial and not meaningful_equal(curr_std_raw, working_std):
                                    df_md.at[idx, "Standard naming"] = working_std
                                if working_sub != curr_sub:
                                    df_md.at[idx, "Subcategory (i/a)"] = working_sub
                                if cc_needs_fix and working_cc and working_cc.lower() in VALID_COLD_CHAIN_LOWER:
                                    df_md.at[idx, "Cold chain"] = working_cc
                                diff_txt = build_diff_summary(orig_df.loc[idx], df_md.loc[idx])
                                if diff_txt:
                                    df_md.at[idx, CHANGE_LOG_COL] = f"[{lbl_partial} | {'; '.join(reason_parts)} | {lbl_needs_ai}] {diff_txt}"
                                local_partial_now += 1
                            if step % 25 == 0 or step == total_batch - 1:
                                my_bar.progress((step + 1) / total_batch, text=f"Локальний прохід: {step + 1}/{total_batch}")
                            continue

                        if only_problematic_ai and not matched_ref and not row_needs_ai_cleanup(row, outsource_col, subcat_lookup):
                            st.session_state.kits_processed[idx] = True
                            skipped_clean_now += 1
                            if step % 25 == 0 or step == total_batch - 1:
                                my_bar.progress((step + 1) / total_batch, text=f"Пропущено чистих: {skipped_clean_now} | API: {api_calls_made}")
                            continue

                        cache_key = (normalize_text(outsource), working_code, cc_needs_fix, bool(matched_ref), is_en_log)
                        if cache_key in st.session_state.kits_ai_cache:
                            cached = st.session_state.kits_ai_cache[cache_key]
                            if matched_ref:
                                df_md.at[idx, "Code"] = matched_ref["code"]
                                if not is_partial and not meaningful_equal(curr_std_raw, matched_ref["eng"]):
                                    df_md.at[idx, "Standard naming"] = matched_ref["eng"]
                                elif is_partial and cached.get("standard_naming") and not meaningful_equal(curr_std_raw, cached["standard_naming"]):
                                    df_md.at[idx, "Standard naming"] = cached["standard_naming"]
                            else:
                                if cached.get("standard_naming") and not meaningful_equal(curr_std_raw, cached["standard_naming"]):
                                    df_md.at[idx, "Standard naming"] = cached["standard_naming"]
                                if cached.get("code"):
                                    safe_c = validate_ai_code(cached["code"], norm_cell(df_md.at[idx, "Standard naming"]), outsource, curr_code, known_codes)
                                    if safe_c:
                                        df_md.at[idx, "Code"] = safe_c
                            if cached.get("subcategory"):
                                r_sub = resolve_valid_subcat(cached["subcategory"], subcat_lookup)
                                if r_sub:
                                    df_md.at[idx, "Subcategory (i/a)"] = r_sub
                            if cc_needs_fix and cached.get("cold_chain") in VALID_COLD_CHAIN:
                                df_md.at[idx, "Cold chain"] = cached["cold_chain"]
                            diff_txt = build_diff_summary(orig_df.loc[idx], df_md.loc[idx])
                            df_md.at[idx, CHANGE_LOG_COL] = f"[{lbl_cache} | {cached.get('source', '')}] {cached.get('reason', '')} ({diff_txt})" if diff_txt else ""
                            st.session_state.kits_processed[idx] = True
                            cache_hits_now += 1
                            if step % 10 == 0 or step == total_batch - 1:
                                my_bar.progress((step + 1) / total_batch, text=f"Кеш: {step + 1}/{total_batch} | API: {api_calls_made}")
                            continue

                        if api_calls_made >= int(max_api_calls):
                            limit_reached = True
                            break

                        status_placeholder.info(f"🔎 [{api_calls_made + 1}/{int(max_api_calls)}] ({selected_model}) Аналіз: {outsource[:70]}...")
                        norm_out, out_years = normalize_text(outsource), extract_years(outsource)
                        sub_is_invalid = bool(subcat_lookup) and not bool(resolve_valid_subcat(curr_sub, subcat_lookup))

                        compat_ref = [r for r in ref_records if not (out_years and r["years"] and not (out_years & r["years"]))]
                        scored_ref = sorted(compat_ref, key=lambda x: difflib.SequenceMatcher(None, norm_out, x["norm_eng"]).ratio(), reverse=True)[:3]

                        if matched_ref:
                            ref_ctx = f"LOCKED MODULE_KITUKR REFERENCE (DO NOT CHANGE Code or base Standard naming):\n- Locked Code: '{matched_ref['code']}'\n- Locked Base Standard naming: '{matched_ref['eng']}' (Sheet: {matched_ref['sheet']})\n"
                        elif scored_ref:
                            ref_ctx = "SAME-YEAR MODULE_KITUKR CANDIDATES (Use ONLY if exact same kit & module — NEVER map an accessory/extension set to a full complete kit):\n" + "".join(
                                f"- Code: '{r['code']}' | Standard naming: '{r['eng']}' (Sheet: {r['sheet']})\n" for r in scored_ref
                            )
                        else:
                            ref_ctx = "MODULE_KITUKR: No matching year/family in Module_KitUKR. Use Google Search for official WHO/MSF/Red Cross catalogue data.\n"

                        kb_ctx = ""
                        if not df_kb.empty:
                            kb_lines = []
                            if working_code:
                                for _, kr in df_kb[df_kb["Code"].astype(str).str.strip() == working_code].head(2).iterrows():
                                    k_out = norm_cell(kr[outsource_col])
                                    if out_years and extract_years(k_out) and not (out_years & extract_years(k_out)):
                                        continue
                                    kb_lines.append(f"- Outsource: '{k_out}' -> Std: '{clean_standard_naming(kr['Standard naming'])}', Subcat: '{norm_cell(kr['Subcategory (i/a)'])}', Cold chain: '{norm_cell(kr['Cold chain'])}', Code: '{norm_cell(kr['Code'])}'")
                            words = set(re.findall(r"\b[a-zA-Z0-9]{4,}\b", outsource.lower()))
                            kb_s = df_kb[outsource_col].dropna().astype(str)
                            subset = kb_s[kb_s.str.lower().apply(lambda x: any(w in x for w in words))].tolist() if words else kb_s.tolist()
                            if out_years:
                                subset = [s for s in subset if not (extract_years(s) and not (out_years & extract_years(s)))]
                            for cm in difflib.get_close_matches(outsource, subset, n=3, cutoff=0.35):
                                mr = df_kb[df_kb[outsource_col].astype(str) == cm].iloc[0]
                                line = f"- Outsource: '{cm}' -> Std: '{clean_standard_naming(mr['Standard naming'])}', Subcat: '{norm_cell(mr['Subcategory (i/a)'])}', Cold chain: '{norm_cell(mr['Cold chain'])}', Code: '{norm_cell(mr['Code'])}'"
                                if line not in kb_lines:
                                    kb_lines.append(line)
                            if kb_lines:
                                kb_ctx = "VERIFIED SAME-YEAR MASTER DICTIONARY CONTEXT:\n" + "\n".join(kb_lines[:4]) + "\n"

                        if cc_is_pharma_gc:
                            cc_rule = f'CRITICAL: Current Cold chain "{curr_cc}" is WRONG for a medicine/pharma module! Change to "2° to 8°C" (cold chain/vaccine/insulin w/o syringes/tetanus IG/muscle relaxants) or "Ambient" (other medicines/drugs/PEP/oral/injectable/malaria/mental health/controlled).'
                        elif cc_is_missing:
                            cc_rule = 'Current Cold chain is missing/"Not found". Choose IN ENGLISH ONLY: "2° to 8°C" (cold chain/vaccines/insulin w/o syringes/tetanus IG/muscle relaxants — NEVER write Ukrainian "2° до 8°C"), "Ambient" (ALL medicines/drugs/PEP/oral/injectable/malaria/mental health/controlled — NEVER General Cargo), "General Cargo" (equipment/instruments/renewables/logistics/syringes-only/documents/PPE), or "Not found" if unverifiable.'
                        else:
                            cc_rule = f'Current Cold chain is ALREADY verified as "{curr_cc}". Return "{curr_cc}" unchanged.'

                        code_rule = (
                            f'- Code is LOCKED from Module_KitUKR as "{matched_ref["code"]}". Return "{matched_ref["code"]}" unchanged.'
                            if matched_ref else
                            f'- Current Code is "{working_code}". NEVER invent or guess an MSF/WHO/ICRC/UNICEF code from memory! Only fill/change Code if verified from Module_KitUKR, same-year Master Dictionary context, explicit code in outsource naming, or actual Google Search for THIS EXACT YEAR. NEVER put TESK 2024 code (KMEDTESKN*) on TESK 2022 (KMEDTESKM*), and NEVER overwrite a valid original code (like KMEDTESM2AC--A1 or KMEDMISC009--A1) with a different module/kit code. If unverified, return "{working_code}".'
                        )

                        subcat_rule = (
                            f'CRITICAL: Current Subcategory "{curr_sub}" is INVALID (not in approved list)! You MUST replace it with the closest EXACT string from the list below. Hints: "kit: hospital" -> pick best fit among "kit: hospital divers", "kit: hospital lab", "kit: medicines", "kit: dressings", "kit: renewables", "kit: stationary & guidelines", "kit: suture set", "kit: medical", "kit: ward", "kit: OT room", "kit: OPD"; "kit: basic emergency care" -> "kit: emergency"; "kit: recreation"/"kit: nutrition" -> closest valid option.'
                            if sub_is_invalid else
                            'Select EXACTLY ONE value from the approved Subcat list (fix wrong TESK year/module like TESK 2017 2C -> "Kit: tesk 2017 2C").'
                        )

                        reason_rule = (
                            'Write a concise explanation in English (1-2 short sentences, max 180 chars) explaining WHY each field was changed, referencing the exact catalogue/logic.'
                            if is_en_log else
                            'Write a concise explanation in Ukrainian (1-2 short sentences, max 180 chars) explaining WHY each field was changed, referencing the exact catalogue/logic.'
                        )
                        reason_ph = "Brief explanation in English of why these changes were made" if is_en_log else "Коротке пояснення українською, чому внесено саме ці зміни"

                        prompt = f"""You are a WHO Humanitarian Logistics & Medical Kits Catalogue specialist (WHO, MSF UniCat, ICRC/IFRC Red Cross, UNFPA, UNICEF).
Standardize the following item from Category "Kits":

- Original outsource naming (PRIMARY SOURCE OF TRUTH): "{outsource}"
- Current Standard naming (may contain legacy errors/typos): "{curr_std}"
- Current Subcategory (i/a): "{curr_sub}"
- Current Cold chain: "{curr_cc}"
- Current Code: "{working_code}"
- Is partial/modified kit: {is_partial}

{ref_ctx}{kb_ctx}
STRICT RULES:
1. Standard naming:
   - PRIMARY SOURCE OF TRUTH is "Original outsource naming"! If "Current Standard naming" contradicts it (e.g. CRANIOTOMY vs THORACOTOMY, CENTRAL vs periphery, Extension Set vs full backpack), ALWAYS trust "Original outsource naming" and fix it.
   - NEVER upgrade/downgrade a kit year (TESK 2017 stays 2017; TESK 2022 stays 2022; IEHK 2021 stays 2021).
   - If LOCKED MODULE_KITUKR REFERENCE is provided and is_partial=False, return the exact Locked Base Standard naming.
   - If is_partial=True, keep the exact exclusion/addition note cleanly at the end (fix typos like "wihout" -> "without", "blsiters" -> "blisters").
   - For older/external kits, USE GOOGLE SEARCH (if enabled) to verify official WHO/MSF/Red Cross naming. Single line, single spaces only (NO newlines, NO double spaces, NO underscores between words).
2. Code:
   {code_rule}
3. Cold chain:
   - {cc_rule}
   - Allowed values ONLY: ["2° to 8°C", "Ambient", "General Cargo", "Freezer", "-20°C", "Not found"].
4. Subcategory (i/a):
   - {subcat_rule}
   - Approved list: {valid_subcats}
5. change_reason:
   - {reason_rule}

Return ONLY valid JSON with exact keys:
{{
  "analysis": "Brief step-by-step verification",
  "standard_naming": "Standardized English kit name",
  "subcategory": "Exact value from approved list",
  "cold_chain": "Exact allowed Cold chain value in English",
  "code": "Verified official code or empty string",
  "source": "Brief source name (e.g. Module_KitUKR, WHO Catalogue, MSF UniCat, ICRC)",
  "change_reason": "{reason_ph}"
}}"""

                        cfg_kw = {"temperature": 0.1, "safety_settings": SAFETY_SETTINGS}
                        if use_google_search:
                            cfg_kw["tools"] = [types.Tool(google_search=types.GoogleSearch())]
                        else:
                            cfg_kw["response_mime_type"] = "application/json"
                        gen_cfg = types.GenerateContentConfig(**cfg_kw)

                        max_retries, success = 3, False
                        for attempt in range(max_retries):
                            try:
                                response = client.models.generate_content(model=selected_model, contents=prompt, config=gen_cfg)
                                if response and response.text:
                                    res = extract_json_object(response.text)
                                    ai_std = clean_standard_naming(res.get("standard_naming"))
                                    ai_sub = resolve_valid_subcat(norm_cell(res.get("subcategory")), subcat_lookup)
                                    ai_cc_raw = norm_cell(res.get("cold_chain"))
                                    ai_code_raw = norm_cell(res.get("code"))
                                    ai_src = norm_cell(res.get("source")) or selected_model
                                    ai_reason = norm_cell(res.get("change_reason")) or norm_cell(res.get("analysis"))[:180]
                                    grounding_urls = extract_grounding_sources(response)

                                    if matched_ref:
                                        df_md.at[idx, "Code"] = matched_ref["code"]
                                        if not is_partial:
                                            if not meaningful_equal(curr_std_raw, matched_ref["eng"]):
                                                df_md.at[idx, "Standard naming"] = matched_ref["eng"]
                                        elif ai_std and not meaningful_equal(curr_std_raw, ai_std):
                                            df_md.at[idx, "Standard naming"] = ai_std
                                    else:
                                        if ai_std and not meaningful_equal(curr_std_raw, ai_std):
                                            df_md.at[idx, "Standard naming"] = ai_std
                                        elif has_raw_newlines(curr_std_raw):
                                            df_md.at[idx, "Standard naming"] = clean_standard_naming(curr_std_raw)
                                        if ai_code_raw:
                                            safe_code = validate_ai_code(ai_code_raw, norm_cell(df_md.at[idx, "Standard naming"]), outsource, curr_code, known_codes)
                                            if safe_code:
                                                df_md.at[idx, "Code"] = safe_code

                                    if ai_sub:
                                        df_md.at[idx, "Subcategory (i/a)"] = ai_sub
                                    if cc_needs_fix:
                                        sanitized_cc = sanitize_cold_chain(ai_cc_raw, f"{outsource} {norm_cell(df_md.at[idx, 'Standard naming'])}")
                                        if sanitized_cc in VALID_COLD_CHAIN:
                                            df_md.at[idx, "Cold chain"] = sanitized_cc

                                    diff_txt = build_diff_summary(orig_df.loc[idx], df_md.loc[idx])
                                    src_full = f"{ai_src} | {grounding_urls}" if grounding_urls else ai_src
                                    df_md.at[idx, CHANGE_LOG_COL] = f"[{lbl_ai} | {src_full}] {ai_reason} ({diff_txt})" if diff_txt else ""
                                    st.session_state.kits_processed[idx] = True
                                    st.session_state.kits_ai_cache[cache_key] = {
                                        "standard_naming": df_md.at[idx, "Standard naming"], "subcategory": df_md.at[idx, "Subcategory (i/a)"],
                                        "cold_chain": df_md.at[idx, "Cold chain"], "code": df_md.at[idx, "Code"], "source": src_full, "reason": ai_reason,
                                    }
                                    if norm_cell(df_md.at[idx, "Code"]) and norm_cell(df_md.at[idx, "Cold chain"]).lower() in VALID_COLD_CHAIN_LOWER:
                                        df_kb = pd.concat([df_kb, df_md.loc[[idx]]])

                                    api_calls_made += 1
                                    consecutive_errors = 0
                                    success = True
                                    break
                                status_placeholder.warning(f"⚠️ Порожня відповідь. Спроба {attempt + 1}/{max_retries}")
                                time.sleep(2)
                            except Exception as e:
                                err_str = str(e).lower()
                                if "429" in err_str or "quota" in err_str or "exhausted" in err_str:
                                    status_placeholder.warning(f"⏳ Ліміт швидкості API (429). Пауза 60 сек... ({attempt + 1}/{max_retries})")
                                    time.sleep(60)
                                elif "billing" in err_str and "per day" not in err_str and "per minute" not in err_str:
                                    st.error(f"🛑 Критична помилка білінгу (API Key): {e}")
                                    stop_processing = True
                                    break
                                elif attempt < max_retries - 1:
                                    status_placeholder.warning(f"⚠️ Помилка: {e}. Повтор через 5 сек...")
                                    time.sleep(5)
                                else:
                                    status_placeholder.error(f"🛑 Пропущено рядок {idx} після {max_retries} спроб: {e}")
                                    df_md.at[idx, CHANGE_LOG_COL] = f"[API Error]: {str(e)[:120]}"

                        if stop_processing:
                            break
                        if not success:
                            consecutive_errors += 1
                            if consecutive_errors >= 3:
                                st.error("🛑 3 помилки API поспіль. Цикл зупинено зі збереженням прогресу.")
                                stop_processing = True
                                break
                        my_bar.progress((step + 1) / total_batch, text=f"Оброблено: {step + 1}/{total_batch} | API: {api_calls_made}")
                        time.sleep(1)

                    status_placeholder.empty()
                    st.session_state.kits_export_bytes = None
                    if stop_processing:
                        st.error("⚠️ Обробка перервана через помилку (див. вище). Попередні зміни збережено.")
                    elif limit_reached:
                        st.session_state.kits_last_run_msg = ("warning", f"🛡️ Досягнуто ліміт API ({int(max_api_calls)}). Локально: {local_resolved_now}, пропущено чистих: {skipped_clean_now}, кеш: {cache_hits_now}, API: {api_calls_made}.")
                        st.rerun()
                    else:
                        st.session_state.kits_last_run_msg = ("success", f"✅ Етап завершено! Локально: {local_resolved_now}, частково: {local_partial_now}, пропущено чистих: {skipped_clean_now}, кеш: {cache_hits_now}, API: {api_calls_made}.")
                        st.rerun()
            else:
                st.success("✅ Усі рядки категорії Kits оброблено!")

            st.divider()
            st.subheader("2. Перевірка та ручне редагування категорії Kits")
            f_c1, f_c2 = st.columns([1, 2])
            view_filter = f_c1.selectbox("Фільтр відображення:", ["Усі рядки Kits", "Тільки змінені (зелені)", "Тільки оброблені", "Тільки не оброблені", "Де Cold chain = Not found / порожній"])
            search_q = f_c2.text_input("Пошук по outsource naming / Standard naming / Code:", placeholder="Напр. IEHK, TESK, KMED...")

            view_indices = list(kits_indices)
            if view_filter == "Тільки змінені (зелені)":
                view_indices = [i for i in view_indices if i in changed_rows_set]
            elif view_filter == "Тільки оброблені":
                view_indices = [i for i in view_indices if st.session_state.kits_processed.get(i, False)]
            elif view_filter == "Тільки не оброблені":
                view_indices = [i for i in view_indices if not st.session_state.kits_processed.get(i, False)]
            elif view_filter == "Де Cold chain = Not found / порожній":
                view_indices = [i for i in view_indices if norm_cell(df_md.at[i, "Cold chain"]).lower() in ("", "not found")]

            if search_q.strip():
                q_low = search_q.strip().lower()
                view_indices = [i for i in view_indices if q_low in norm_cell(df_md.at[i, outsource_col]).lower() or q_low in norm_cell(df_md.at[i, "Standard naming"]).lower() or q_low in norm_cell(df_md.at[i, "Code"]).lower()]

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
                width="stretch", height=550, key="kits_data_editor"
            )

            edits_detected = False
            manual_lbl = "[Manual Edit]" if is_en_log else "[Ручна правка]"
            for r_idx in edited_kits.index:
                if st.session_state.kits_processed.get(r_idx) != bool(edited_kits.at[r_idx, "🔄 Оброблено"]):
                    st.session_state.kits_processed[r_idx] = bool(edited_kits.at[r_idx, "🔄 Оброблено"])
                row_manual_changed = False
                for col in TARGET_KITS_COLS:
                    if norm_cell(edited_kits.at[r_idx, col]) != norm_cell(df_md.at[r_idx, col]):
                        df_md.at[r_idx, col] = edited_kits.at[r_idx, col]
                        row_manual_changed = edits_detected = True
                if norm_cell(edited_kits.at[r_idx, CHANGE_LOG_COL]) != norm_cell(df_md.at[r_idx, CHANGE_LOG_COL]):
                    df_md.at[r_idx, CHANGE_LOG_COL] = edited_kits.at[r_idx, CHANGE_LOG_COL]
                    edits_detected = True
                elif row_manual_changed:
                    diff_txt = build_diff_summary(orig_df.loc[r_idx], df_md.loc[r_idx])
                    if diff_txt:
                        prev_log = norm_cell(df_md.at[r_idx, CHANGE_LOG_COL])
                        m_tag = f"{manual_lbl} {diff_txt}"
                        df_md.at[r_idx, CHANGE_LOG_COL] = f"{prev_log} | {m_tag}" if prev_log and manual_lbl not in prev_log else m_tag
                    else:
                        df_md.at[r_idx, CHANGE_LOG_COL] = ""
            if edits_detected:
                st.session_state.kits_export_bytes = None

            st.divider()
            st.subheader("3. Експорт результату з зеленим маркуванням та Change Log")
            final_changed_cells = compute_changed_cells(orig_df, df_md, kits_indices)
            final_data_cells = {(r, c) for (r, c) in final_changed_cells if c != CHANGE_LOG_COL}
            final_log_cells = {(r, c) for (r, c) in final_changed_cells if c == CHANGE_LOG_COL}
            st.write(f"Готово до маркування зеленим (`#C6EFCE`): **{len(final_data_cells)}** комірок даних + **{len(final_log_cells)}** коментарів у **`{CHANGE_LOG_COL}`** (разом **{len(final_changed_cells)}** зелених комірок у **{len({r for r, _ in final_data_cells})}** рядках `Kits`).")

            if not final_data_cells:
                st.info("ℹ️ Змін поки немає (0 комірок). Спочатку запустіть обробку в блоці 1.")
            else:
                if st.button("📦 Крок 1: Сформувати Excel із зеленим маркуванням", type="primary"):
                    with st.spinner("Генерація файлу Excel..."):
                        st.session_state.kits_export_bytes = export_kits_excel(st.session_state.kits_all_sheets, st.session_state.kits_target_sheet, df_md, final_changed_cells)
                if st.session_state.get("kits_export_bytes"):
                    st.success(f"✅ Файл Excel сформовано ({len(final_changed_cells)} зелених комірок). Натисніть кнопку нижче:")
                    st.download_button(
                        label="📥 Крок 2: Завантажити оновлений файл Excel (ukr_master_database_Kits_Updated.xlsx)",
                        data=st.session_state.kits_export_bytes,
                        file_name="ukr_master_database_Kits_Updated.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="primary"
                    )
        except Exception as e:
            st.error(f"Помилка в режимі Kits: {e}")
    else:
        st.info("Завантажте обидва файли (`ukr master databaes (1).xlsx` та `Module_KitUKR_2.xlsx`).")


# ==============================================================================
# MODE 2: STANDARD REVIEW CATEGORIZATION
# ==============================================================================
else:
    st.title("🌍 WHO Project: Автоматична каталогізація даних")
    st.markdown("Завантажте файл, відфільтруйте необхідні позиції та запустіть обробку. Колонка F залишається без змін.")
    gen_config = types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1, safety_settings=SAFETY_SETTINGS)
    uploaded_file = st.file_uploader("Завантажте файл", type=["xlsx"], key="review_uploader")

    if uploaded_file is not None:
        try:
            rev_sig = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state.get("rev_file_sig") != rev_sig:
                df_head = pd.read_excel(uploaded_file, sheet_name=0, header=None, nrows=10)
                header_row = next((i for i, r in df_head.iterrows() if any(isinstance(v, str) and "generic name" in v.lower() for v in r.values)), 0)
                st.session_state.df = pd.read_excel(uploaded_file, sheet_name=0, header=header_row)
                for col in st.session_state.df.columns:
                    st.session_state.df[col] = st.session_state.df[col].astype(object)
                try:
                    st.session_state.sheet2 = pd.read_excel(uploaded_file, sheet_name=1)
                    st.session_state.avail_cat = st.session_state.sheet2["Category"].dropna().unique().tolist()
                    st.session_state.avail_subcat = st.session_state.sheet2["Item"].dropna().unique().tolist()
                except Exception:
                    st.session_state.sheet2, st.session_state.avail_cat, st.session_state.avail_subcat = pd.DataFrame(), [], []
                st.session_state.df.insert(0, "🔄 Оброблено ШІ", False)
                st.session_state.rev_file_sig = rev_sig

            df = st.session_state.df
            cn = df.columns.tolist()
            col_generic = next((c for c in cn if "generic name" in str(c).lower()), cn[1] if len(cn) > 1 else cn[-1])
            col_standard = next((c for c in cn if "standard naming" in str(c).lower()), cn[2] if len(cn) > 2 else cn[-1])
            col_category = next((c for c in cn if "category" in str(c).lower() and "sub" not in str(c).lower()), cn[3] if len(cn) > 3 else cn[-1])
            col_subcategory = next((c for c in cn if "subcategory" in str(c).lower()), cn[4] if len(cn) > 4 else cn[-1])
            col_cold_chain = next((c for c in cn if "cold chain" in str(c).lower()), cn[5] if len(cn) > 5 else cn[-1])
            col_review = next((c for c in cn if "review" in str(c).lower()), cn[6] if len(cn) > 6 else cn[-1])

            st.subheader("1. Фільтрація даних для обробки")
            fc = st.columns(6)
            search_generic = fc[0].text_input(f"A: {col_generic}", placeholder="Пошук...")
            search_standard = fc[1].text_input(f"B: {col_standard}", placeholder="Пошук...")
            filter_cat = fc[2].multiselect(f"C: {col_category}", options=st.session_state.avail_cat)
            filter_subcat = fc[3].multiselect(f"D: {col_subcategory}", options=st.session_state.avail_subcat)
            filter_cold = fc[4].multiselect(f"E: {col_cold_chain}", options=df[col_cold_chain].dropna().unique().tolist())
            status_opts = df[col_review].dropna().unique().tolist()
            filter_status = fc[5].multiselect(f"F: {col_review}", options=status_opts, default=["REVIEW"] if "REVIEW" in status_opts else [])

            mask = pd.Series(True, index=df.index)
            if search_generic: mask &= df[col_generic].astype(str).str.contains(search_generic, case=False, na=False)
            if search_standard: mask &= df[col_standard].astype(str).str.contains(search_standard, case=False, na=False)
            if filter_cat: mask &= df[col_category].isin(filter_cat)
            if filter_subcat: mask &= df[col_subcategory].isin(filter_subcat)
            if filter_cold: mask &= df[col_cold_chain].isin(filter_cold)
            if filter_status: mask &= df[col_review].isin(filter_status)

            filtered_df = df[mask]
            st.write(f"📊 Обрано рядків: **{len(filtered_df)}** (із {len(df)})")
            st.dataframe(filtered_df.head(5), width="stretch")

            if len(filtered_df) > 0:
                unprocessed_df = st.session_state.df[mask & (st.session_state.df["🔄 Оброблено ШІ"] == False)]
                total_to_process = len(filtered_df)
                if len(unprocessed_df) > 0:
                    if st.button(f"🚀 Обробити відфільтровані рядки ({len(unprocessed_df)} залишилось)", type="primary"):
                        my_bar = st.progress(0, text="Обробка даних ШІ...")
                        status_placeholder = st.empty()
                        df_kb = st.session_state.df[~st.session_state.df.index.isin(filtered_df.index) & st.session_state.df[col_category].notna() & (st.session_state.df[col_review].astype(str).str.upper().str.strip() == "REVIEW")].copy()
                        stop_processing, processed_count, consecutive_errors = False, total_to_process - len(unprocessed_df), 0

                        for _, (index, row) in enumerate(unprocessed_df.iterrows()):
                            if stop_processing:
                                break
                            generic_name = str(row[col_generic])
                            status_placeholder.info(f"🔄 Аналіз: {generic_name[:50]}...")
                            words = set(re.findall(r"\b[a-zA-Z]{5,}\b", generic_name.lower()))
                            kb_s = df_kb[col_generic].dropna().astype(str)
                            subset = kb_s[kb_s.str.lower().apply(lambda x: any(w in x for w in words))].tolist() if words else kb_s.tolist()
                            matches = difflib.get_close_matches(generic_name, subset, n=3, cutoff=0.3)
                            context_str = ""
                            if matches:
                                context_str = "HISTORICAL RAG CONTEXT (Only verified REVIEW data):\n"
                                for m in matches:
                                    mr = df_kb[df_kb[col_generic].astype(str) == m]
                                    if not mr.empty:
                                        r0 = mr.iloc[0]
                                        context_str += f"- '{m}' -> Category: '{r0[col_category]}', Subcat: '{r0[col_subcategory]}', Std Name: '{r0[col_standard]}'\n"

                            prompt = f"""You are an expert WHO data classifier and pharmacological AI.
Analyze the original product description: "{generic_name}"
{context_str}
STRICT RULES:
1. Categories and Subcategories must ONLY come from the provided lists (append " [new]" ONLY if 100% sure nothing fits).
2. IF MEDICINE: primary INN + dosage (mg, g, %, IU) + volume (ml, L). For brands/combinations, main active ingredient & standard dose. NO ALL CAPS. Examples: "Paracetamol 500 mg", "Sodium Chloride 0.9%, 1000 ml".
3. IF NON-MEDICINE: remove starting SKU/article numbers and quotes; move volume/size to end.
Return ONLY valid JSON with exact keys: "analysis", "is_medicine" (bool), "category" (from {st.session_state.avail_cat}), "subcategory" (from {st.session_state.avail_subcat}), "standard_naming", "cold_chain" (one of {VALID_COLD_CHAIN}), "needs_review" (bool)."""

                            success = False
                            for attempt in range(3):
                                try:
                                    response = client.models.generate_content(model=selected_model, contents=prompt, config=gen_config)
                                    if response and response.text:
                                        res = extract_json_object(response.text)
                                        if res.get("needs_review") is True:
                                            st.session_state.df.at[index, col_generic] = f"{generic_name} [Needs Review]"
                                        ai_cat, ai_subcat = res.get("category", ""), res.get("subcategory", "")
                                        if ai_cat and ai_cat not in st.session_state.avail_cat:
                                            st.session_state.avail_cat.append(ai_cat)
                                        if ai_subcat and ai_subcat not in st.session_state.avail_subcat:
                                            st.session_state.avail_subcat.append(ai_subcat)
                                        st.session_state.df.at[index, col_category] = ai_cat
                                        st.session_state.df.at[index, col_subcategory] = ai_subcat
                                        st.session_state.df.at[index, col_standard] = res.get("standard_naming", "")
                                        st.session_state.df.at[index, col_cold_chain] = res.get("cold_chain", "")
                                        st.session_state.df.at[index, "🔄 Оброблено ШІ"] = True
                                        df_kb = pd.concat([df_kb, st.session_state.df.loc[[index]]])
                                        success, consecutive_errors = True, 0
                                        break
                                    time.sleep(2)
                                except Exception as e:
                                    em = str(e).lower()
                                    if "429" in em or "quota" in em or "exhausted" in em:
                                        status_placeholder.warning(f"⏳ Ліміт швидкості API (429). Пауза 60 сек... ({attempt + 1}/3)")
                                        time.sleep(60)
                                    elif "billing" in em and "per day" not in em and "per minute" not in em:
                                        st.error(f"🛑 Критична помилка білінгу: {e}")
                                        stop_processing = True
                                        break
                                    elif attempt < 2:
                                        status_placeholder.warning(f"⚠️ Помилка: {e}. Повтор через 5 сек...")
                                        time.sleep(5)
                                    else:
                                        st.session_state.df.at[index, col_generic] = f"{generic_name} [API Error]"
                                        st.session_state.df.at[index, "🔄 Оброблено ШІ"] = True
                            if stop_processing:
                                break
                            if not success:
                                consecutive_errors += 1
                                if consecutive_errors >= 3:
                                    st.error("🛑 3 помилки API поспіль. Процес зупинено.")
                                    stop_processing = True
                                    break
                            processed_count += 1
                            my_bar.progress(processed_count / total_to_process, text=f"Обробка: {processed_count}/{total_to_process}")
                            time.sleep(1)

                        status_placeholder.empty()
                        if stop_processing:
                            st.error("⚠️ Обробка перервана. Вже оброблені дані збережено.")
                        else:
                            st.success("✅ AI-обробка завершена!")
                            st.rerun()
                else:
                    st.success("✅ Всі відфільтровані рядки вже оброблено!")

            st.divider()
            st.subheader("2. Перевірка, редагування та експорт")
            edited_df = st.data_editor(
                st.session_state.df,
                column_config={
                    col_category: st.column_config.SelectboxColumn(col_category, options=st.session_state.avail_cat, required=True),
                    col_subcategory: st.column_config.SelectboxColumn(col_subcategory, options=st.session_state.avail_subcat, required=True),
                    col_cold_chain: st.column_config.SelectboxColumn(col_cold_chain, options=VALID_COLD_CHAIN, required=False),
                },
                width="stretch", height=600, key="main_editor"
            )
            if not edited_df.equals(st.session_state.df):
                st.session_state.df.update(edited_df)

            output = io.BytesIO()
            with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
                st.session_state.df.drop(columns=["🔄 Оброблено ШІ"]).to_excel(writer, sheet_name="Sheet1", index=False)
                if not st.session_state.sheet2.empty:
                    st.session_state.sheet2.to_excel(writer, sheet_name="Sheet2", index=False)
            st.download_button("📥 Завантажити оновлений файл Excel", data=output.getvalue(), file_name="Book3_classified2_RAG_Updated.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
        except Exception as e:
            st.error(f"Помилка додатку: {e}")
