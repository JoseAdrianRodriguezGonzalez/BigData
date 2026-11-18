#Traducción neuronal por oraciones con controles automáticos (Prompt 4.1)
import re
from pathlib import Path

import pandas as pd
import torch
import transformers
from transformers import MarianMTModel, MarianTokenizer

from pipeline.preprocessing.documents.config import OUTPUT_DOCS_PATH, RANDOM_SEED

# Vocabularios de palabras funcionales para filtro inicial
FUNC_EN = {
    "the",
    "is",
    "and",
    "to",
    "of",
    "for",
    "in",
    "on",
    "with",
    "at",
    "this",
    "that",
    "very",
    "good",
    "great",
    "hotel",
    "place",
}
FUNC_ES = {
    "el",
    "la",
    "los",
    "las",
    "de",
    "en",
    "y",
    "que",
    "por",
    "para",
    "con",
    "del",
    "un",
    "una",
    "muy",
    "buen",
    "bueno",
    "buena",
}
WORD_PAT = re.compile(r"\b[a-zA-ZáéíóúÁÉÍÓÚüÜñÑ']+\b")
DIGIT_PAT = re.compile(r"\b\d+\b")
UPPER_PAT = re.compile(r"\b[A-Z]{6,}\b")

OUTPUT_CSV = Path(__file__).resolve().parent / "translations_en_es.csv"


def is_predominantly_english(title: str, review: str) -> bool:
    combined = f"{title} {review}".lower()
    words = WORD_PAT.findall(combined)
    c_en = sum(1 for w in words if w in FUNC_EN)
    c_es = sum(1 for w in words if w in FUNC_ES)
    return c_en >= c_es


def segment_text(text: str, max_words: int = 60, chunk_words: int = 40) -> list[str]:
    # Divide texto en oraciones y segmentos manejables preservando puntuacion
    if not text or not text.strip():
        return []
    segments = []
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    for line in lines:
        sents = re.split(r"(?<=[.!?…])\s+", line)
        for s in sents:
            s = s.strip()
            if not s:
                continue
            words = s.split()
            if len(words) > max_words:
                subs = re.split(r"(?<=[;:,])\s+", s)
                for sub in subs:
                    sub = sub.strip()
                    if not sub:
                        continue
                    sub_words = sub.split()
                    if len(sub_words) > max_words:
                        for i in range(0, len(sub_words), chunk_words):
                            chunk = " ".join(sub_words[i : i + chunk_words])
                            if chunk:
                                segments.append(chunk)
                    else:
                        segments.append(sub)
            else:
                segments.append(s)
    return segments


def translate_segments_batch(
    segs: list[str], model, tokenizer, device, num_beams: int = 4
) -> list[str]:
    # Traduce segmentos ordenados por longitud para determinismo y restaura orden
    if not segs:
        return []

    sorted_indices = sorted(range(len(segs)), key=lambda i: len(segs[i]))
    sorted_segs = [segs[i] for i in sorted_indices]

    batch_size = 32
    decoded_sorted = []
    for i in range(0, len(sorted_segs), batch_size):
        batch = sorted_segs[i : i + batch_size]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                num_beams=num_beams,
                max_length=512,
                early_stopping=True,
            )
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        decoded_sorted.extend(decoded)

    translated_segs = [None] * len(segs)
    for orig_pos, dec_text in zip(sorted_indices, decoded_sorted):
        t = dec_text.strip()
        orig = segs[orig_pos]
        if orig and orig[0].isupper() and len(t) > 0 and t[0].islower():
            t = t[0].upper() + t[1:]
        translated_segs[orig_pos] = t

    return translated_segs


def fix_allcaps_english_words(orig: str, trans: str, model, tokenizer, device) -> str:
    # Corrige palabras de 6+ letras en mayusculas que sigan en ingles
    uppers = set(UPPER_PAT.findall(orig))
    for u in uppers:
        if u in trans:
            inputs = tokenizer([u.lower()], return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.generate(**inputs, num_beams=4, max_length=32)
            dec = tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()
            if dec and dec.upper() != u:
                trans = re.sub(rf"\b{u}\b", dec.upper(), trans)
    return trans


def check_controls(orig: str, trans: str) -> tuple[bool, list[str]]:
    # Controles de calidad: ratio 0.7-1.5, digitos, sin repeticiones > 3, mayusculas
    reasons = []
    w_orig = len(orig.split())
    w_trans = len(trans.split())
    ratio = w_trans / w_orig if w_orig > 0 else 1.0

    if ratio < 0.7 or ratio > 1.5:
        reasons.append(f"ratio={ratio:.2f}")

    orig_digits = set(DIGIT_PAT.findall(orig))
    trans_digits = set(DIGIT_PAT.findall(trans))
    if not orig_digits.issubset(trans_digits):
        reasons.append(f"faltan_digitos:{orig_digits - trans_digits}")

    words = trans.split()
    for i in range(len(words) - 3):
        if (
            words[i].lower()
            == words[i + 1].lower()
            == words[i + 2].lower()
            == words[i + 3].lower()
        ):
            reasons.append(f"palabra_repetida:{words[i]}")
            break

    uppers = UPPER_PAT.findall(trans)
    for u in uppers:
        if u in orig:
            reasons.append(f"mayuscula_ingles:{u}")

    return len(reasons) == 0, reasons


def translate_text_with_retry(
    text: str, model, tokenizer, device
) -> tuple[str, bool, list[str]]:
    # Traduce con reintento en segmentos mas cortos si falla algun control
    if not text or not text.strip():
        return "", True, []

    # Intento 1: segmentos estandar (max 60 palabras)
    segs = segment_text(text, max_words=60, chunk_words=40)
    trans_segs = translate_segments_batch(segs, model, tokenizer, device, num_beams=4)
    trans = " ".join(trans_segs)
    trans = fix_allcaps_english_words(text, trans, model, tokenizer, device)

    passed, reasons = check_controls(text, trans)
    if passed:
        return trans, True, []

    # Intento 2: reintento con segmentos mas finos (max 25 palabras)
    segs_fine = segment_text(text, max_words=25, chunk_words=20)
    trans_segs_fine = translate_segments_batch(
        segs_fine, model, tokenizer, device, num_beams=4
    )
    trans_fine = " ".join(trans_segs_fine)
    trans_fine = fix_allcaps_english_words(text, trans_fine, model, tokenizer, device)

    passed_fine, reasons_fine = check_controls(text, trans_fine)
    if passed_fine:
        return trans_fine, True, []

    # Si sigue fallando, retornar la mejor de ambas opciones
    ratio1 = len(trans.split()) / len(text.split()) if text.split() else 1.0
    ratio2 = len(trans_fine.split()) / len(text.split()) if text.split() else 1.0
    dist1 = abs(ratio1 - 1.0)
    dist2 = abs(ratio2 - 1.0)
    chosen = trans_fine if dist2 < dist1 else trans
    reasons_chosen = reasons_fine if dist2 < dist1 else reasons
    return chosen, False, reasons_chosen


def run_translation():
    print("TRANSLATE: iniciando pipeline de traduccion por oraciones")
    torch.manual_seed(RANDOM_SEED)

    if not OUTPUT_DOCS_PATH.exists():
        raise FileNotFoundError(f"No existe {OUTPUT_DOCS_PATH}")

    df_docs = pd.read_parquet(OUTPUT_DOCS_PATH)
    # Seleccionar candidatos en ingles
    mask_en = (df_docs["lang_guess"] == "en") | (
        df_docs["translated"] if "translated" in df_docs.columns else False
    )
    en_candidates = df_docs[mask_en].copy()
    print(f"TRANSLATE: candidatos iniciales: {len(en_candidates)}")

    to_translate = []
    for _, row in en_candidates.iterrows():
        t = str(row["title_orig"] if "title_orig" in row else row["title"])
        r = str(row["review_orig"] if "review_orig" in row else row["review"])
        if t == "nan":
            t = ""
        if r == "nan":
            r = ""
        if is_predominantly_english(t, r):
            to_translate.append(row)

    df_to_translate = pd.DataFrame(to_translate)
    print(f"TRANSLATE: filas confirmadas para traduccion: {len(df_to_translate)}")

    model_name = "Helsinki-NLP/opus-mt-tc-big-en-es"
    model_version = f"{model_name}+transformers_{transformers.__version__}"
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    print(f"TRANSLATE: modelo {model_name} cargado en {device}")

    titles_orig = [
        str(
            r["title_orig"]
            if "title_orig" in r and pd.notna(r["title_orig"])
            else r["title"]
        )
        for _, r in df_to_translate.iterrows()
    ]
    reviews_orig = [
        str(
            r["review_orig"]
            if "review_orig" in r and pd.notna(r["review_orig"])
            else r["review"]
        )
        for _, r in df_to_translate.iterrows()
    ]
    titles_orig = ["" if t == "nan" else t for t in titles_orig]
    reviews_orig = ["" if r == "nan" else r for r in reviews_orig]

    titles_es = []
    reviews_es = []
    flagged_docs = []

    print("TRANSLATE: procesando titulos y resenas por segmentos")
    for idx in range(len(df_to_translate)):
        d_id = df_to_translate["doc_id"].iloc[idx]
        t_orig = titles_orig[idx]
        r_orig = reviews_orig[idx]

        # Traducir titulo
        if t_orig.strip():
            t_trans, _, _ = translate_text_with_retry(t_orig, model, tokenizer, device)
        else:
            t_trans = ""
        titles_es.append(t_trans)

        # Traducir resena con controles
        r_trans, passed, reasons = translate_text_with_retry(
            r_orig, model, tokenizer, device
        )
        reviews_es.append(r_trans)
        if not passed:
            flagged_docs.append((d_id, df_to_translate["raw_row"].iloc[idx], reasons))

    n_passed = len(df_to_translate) - len(flagged_docs)
    print(
        f"TRANSLATE: controles aprobados: {n_passed} / {len(df_to_translate)} (marcadas: {len(flagged_docs)})"
    )
    if flagged_docs:
        print("TRANSLATE: detalle de filas marcadas:")
        for fid, frow, freasons in flagged_docs:
            print(f"  doc_id={fid} raw_row={frow} motivos={freasons}")

    out_df = pd.DataFrame(
        {
            "doc_id": df_to_translate["doc_id"].values,
            "raw_row": df_to_translate["raw_row"].values,
            "title_orig": titles_orig,
            "review_orig": reviews_orig,
            "title_es": titles_es,
            "review_es": reviews_es,
            "model_used": [model_name] * len(df_to_translate),
            "model_version": [model_version] * len(df_to_translate),
        }
    )

    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"TRANSLATE: {len(out_df)} traducciones guardadas en {OUTPUT_CSV.name}")


if __name__ == "__main__":
    run_translation()
