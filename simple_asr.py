import os
import json
import argparse
import re
from typing import Dict, List, Optional, Tuple, Callable

try:
    import jiwer
    JIWER_AVAILABLE = True
except ImportError:
    JIWER_AVAILABLE = False

SEMANTIC_AVAILABLE = False
SEMANTIC_MODEL = None
SEMANTIC_UTIL = None

def _load_semantic_model():
    global SEMANTIC_AVAILABLE, SEMANTIC_MODEL, SEMANTIC_UTIL
    if SEMANTIC_AVAILABLE:
        return True
    try:
        from sentence_transformers import SentenceTransformer, util
        SEMANTIC_MODEL = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        SEMANTIC_UTIL = util
        SEMANTIC_AVAILABLE = True
        return True
    except Exception as e:
        print(f"Warning: Could not load semantic model: {e}")
        SEMANTIC_AVAILABLE = False
        SEMANTIC_MODEL = None
        SEMANTIC_UTIL = None
        return False

SARVAM_API_KEY = "Sarvam API key" 
GEMINI_API_KEY = "Gemini API key" 
GEMINI_MODEL = "gemini-2.5-flash" 


def load_ground_truth(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clean_text(text: str) -> str:
    text = re.sub(r"\(\d+:\d+(?:\.\d+)?-\d+:\d+(?:\.\d+)?\)", " ", text)
    text = re.sub(r"^\s*\S+\s*:\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_proper_nouns_with_gemini(text: str, api_key: str, model: str) -> List[str]:
    if not text:
        return []
    
    if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
        print("Warning: Gemini API key not configured. Returning empty proper nouns list.")
        return []
    
    try:
        from google import genai 
        client = genai.Client(api_key=api_key)

        prompt = (
            "Extract only proper nouns from the given transcript. "
            "Return a JSON array of unique strings. "
            "Include only named entities: PERSON, ORG, GPE/LOC, PRODUCT, WORK_OF_ART. "
            "Convert all the proper nouns to English from the given transcript. "
            "The context of the transcript is a stock market conversation in India. "
            "Pay special attention to: "
            "- Company names: HDFC, ICICI, TCS, Infosys, Reliance, etc. "
            "- Exchanges: BSE, NSE, Bombay Stock Exchange, National Stock Exchange "
            "- Indices: Nifty, Sensex, Bank Nifty "
            "- Financial entities: SEBI, RBI "
            "- Stock codes: 2-6 letter uppercase codes " 
            "Do not include pronouns, common nouns, dates, times, numbers, or partial tokens. "
            "Preserve original casing from the text. If none, return [].\n\nTranscript:\n" + text
        )

        config = {
            "temperature": 0.0,
            "response_mime_type": "application/json"
        }
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )

        raw = getattr(response, "text", None)
        if raw is None and hasattr(response, "candidates"):
            try:
                raw = response.candidates[0].content.parts[0].text 
            except Exception:
                raw = None
        if not raw:
            print("Warning: Gemini returned empty response. Returning empty proper nouns list.")
            return []
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                cleaned = [str(x).strip() for x in data if isinstance(x, (str, int, float))]
                return sorted({c.lower() for c in cleaned if c})
        except Exception as e:
            print(f"Warning: Failed to parse Gemini response: {e}. Returning empty proper nouns list.")
            return []
        return []
    except Exception as e:
        print(f"Warning: Gemini API call failed: {e}. Returning empty proper nouns list.")
        return []


def extract_proper_nouns(text: str) -> List[str]:
    return _extract_proper_nouns_with_gemini(text, GEMINI_API_KEY, GEMINI_MODEL)


def wer(reference: str, hypothesis: str) -> float:
    ref = clean_text(reference).lower()
    hyp = clean_text(hypothesis).lower()
    if JIWER_AVAILABLE:
        return float(jiwer.wer(ref, hyp))
    r = ref.split()
    h = hyp.split()
    if not r:
        return 0.0 if not h else 1.0
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    return d[len(r)][len(h)] / float(len(r))


def proper_noun_miss_rate(reference: str, hypothesis: str, extractor: Callable[[str], List[str]] = None) -> Tuple[float, Dict[str, List[str]]]:
    if extractor is None:
        extractor = extract_proper_nouns
    ref_pn = set(extractor(reference))
    hyp_pn = set(extractor(hypothesis))
    if not ref_pn:
        return 0.0, {"reference": [], "hypothesis": sorted(list(hyp_pn)), "missing": []}
    missing = sorted(list(ref_pn - hyp_pn))
    miss_rate = len(missing) / float(len(ref_pn))
    return miss_rate, {"reference": sorted(list(ref_pn)), "hypothesis": sorted(list(hyp_pn)), "missing": missing}


def semantic_similarity(reference: str, hypothesis: str) -> float:
    ref = clean_text(reference).strip()
    hyp = clean_text(hypothesis).strip()
    
    if not ref or not hyp:
        return 0.0
    
    if _load_semantic_model() and SEMANTIC_MODEL is not None:
        try:
            embeddings = SEMANTIC_MODEL.encode([ref, hyp])
            similarity = SEMANTIC_UTIL.cos_sim(embeddings[0], embeddings[1]).item()
            return max(0.0, min(1.0, similarity))
        except Exception as e:
            print(f"Warning: Semantic similarity calculation failed: {e}")
    
    ref_words = set(ref.lower().split())
    hyp_words = set(hyp.lower().split())
    
    if not ref_words or not hyp_words:
        return 0.0
    
    intersection = len(ref_words & hyp_words)
    union = len(ref_words | hyp_words)
    
    return intersection / union if union > 0 else 0.0


def compute_reward(reference: str, hypothesis: str, pn_weight: float = 0.5, wer_weight: float = 0.3, semantic_weight: float = 0.2, pn_extractor: Callable[[str], List[str]] = extract_proper_nouns, disable_semantic: bool = False) -> Dict:
    w = wer(reference, hypothesis)
    pn_miss, pn_detail = proper_noun_miss_rate(reference, hypothesis, extractor=pn_extractor)
    
    wer_score = max(0.0, 1.0 - w)
    pn_score = max(0.0, 1.0 - pn_miss)
    
    if disable_semantic or semantic_weight == 0.0:
        sem_sim = 0.0
        semantic_score = 0.0
        reward = pn_weight * pn_score + wer_weight * wer_score
    else:
        sem_sim = semantic_similarity(reference, hypothesis)
        semantic_score = sem_sim
        reward = pn_weight * pn_score + wer_weight * wer_score + semantic_weight * semantic_score
    
    reward = max(0.0, min(1.0, reward))
    
    return {
        "wer": w,
        "proper_noun_miss_rate": pn_miss,
        "proper_noun_details": pn_detail,
        "semantic_similarity": sem_sim,
        "wer_score": wer_score,
        "proper_noun_score": pn_score,
        "semantic_score": semantic_score,
        "reward": reward
    }


def transcribe_with_sarvam(audio_paths: List[str], api_key: str, language_code: str = "en-IN", model: str = "saarika:v2.5", with_diarization: bool = True, num_speakers: Optional[int] = None, output_dir: str = "./output") -> Dict[str, Dict]:
    try:
        from sarvamai import SarvamAI
    except ImportError:
        print("Error: sarvamai SDK not installed. Run: pip install sarvamai")
        return {}

    client = SarvamAI(api_subscription_key=api_key)
    job = client.speech_to_text_job.create_job(
        language_code=language_code,
        model=model,
        with_diarization=with_diarization,
        num_speakers=num_speakers
    )
    job.upload_files(file_paths=audio_paths)
    job.start()
    job.wait_until_complete()

    if job.is_failed():
        print("STT job failed.")
        return {}

    os.makedirs(output_dir, exist_ok=True)
    job.download_outputs(output_dir=output_dir)

    results: Dict[str, Dict] = {}
    for root, _, files in os.walk(output_dir):
        for fname in files:
            if fname.lower().endswith(".json"):
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    diarized = data.get("diarized_transcript", {}).get("entries", [])
                    if diarized:
                        lines = []
                        for e in diarized:
                            spk = e.get("speaker_id") or "speaker"
                            txt = e.get("transcript", "").strip()
                            if txt:
                                lines.append(f"{spk}: {txt}")
                        transcript = "\n".join(lines)
                    else:
                        transcript = data.get("transcript") or data.get("text") or ""
                    results[fname] = {"raw": data, "transcript": transcript}
                except Exception:
                    continue
    return results


def main():
    parser = argparse.ArgumentParser(description="Simple ASR: SarvamAI + cleaning + WER + Proper Noun + Semantic Similarity")
    parser.add_argument("--ground_truth", required=True, help="Path to ground_truth.json")
    parser.add_argument("--sarvam_api_key", default=SARVAM_API_KEY, help="Sarvam AI API key (default: uses hardcoded value)")
    parser.add_argument("--language_code", default="hi-IN", help="Language code (default: hi-IN for Hindi)")
    parser.add_argument("--model", default="saarika:v2.5")
    parser.add_argument("--num_speakers", type=int, default=2, help="Number of speakers (default: 2)")
    parser.add_argument("--output", default="results.json")
    parser.add_argument("--outputs_dir", default="./output")
    parser.add_argument("--accept_list", help="Optional JSON list of audio file names to include")
    parser.add_argument("--pn_weight", type=float, default=0.5, help="Weight for proper noun score (default: 0.5)")
    parser.add_argument("--wer_weight", type=float, default=0.3, help="Weight for WER score (default: 0.3)")
    parser.add_argument("--semantic_weight", type=float, default=0.2, help="Weight for semantic similarity (default: 0.2)")
    parser.add_argument("--disable_semantic", action="store_true", help="Disable semantic similarity to avoid segmentation faults")
    parser.add_argument("--gemini_api_key", default=GEMINI_API_KEY, help="Gemini API key (default: uses hardcoded value, always uses Gemini for PN extraction)")
    parser.add_argument("--gemini_model", default=GEMINI_MODEL, help="Gemini model to use for PN extraction (default: uses hardcoded value)")
    args = parser.parse_args()
    
    if args.disable_semantic:
        total_weight = args.pn_weight + args.wer_weight
        if total_weight > 0:
            args.pn_weight = args.pn_weight / total_weight
            args.wer_weight = args.wer_weight / total_weight
        args.semantic_weight = 0.0

    items = load_ground_truth(args.ground_truth)
    if args.accept_list and os.path.exists(args.accept_list):
        with open(args.accept_list, "r", encoding="utf-8") as f:
            accepted = set(json.load(f))
        items = [x for x in items if os.path.basename(x.get("audio_path", "")) in accepted]

    audio_paths = [it["audio_path"] for it in items]
    stt_outputs = transcribe_with_sarvam(
        audio_paths=audio_paths,
        api_key=args.sarvam_api_key,
        language_code=args.language_code,
        model=args.model,
        with_diarization=True,
        num_speakers=args.num_speakers,
        output_dir=args.outputs_dir,
    )

    def pn_extractor_fn(text: str) -> List[str]:
        return _extract_proper_nouns_with_gemini(text, api_key=args.gemini_api_key, model=args.gemini_model)

    results = []
    for it in items:
        audio_path = it["audio_path"]
        reference = clean_text(it["reference_text"]) if it.get("reference_text") else ""
        base = os.path.splitext(os.path.basename(audio_path))[0]
        hyp_text = ""
        for k, v in stt_outputs.items():
            if base in k:
                hyp_text = v.get("transcript", "")
                break
        if not hyp_text and stt_outputs:
            hyp_text = next(iter(stt_outputs.values())).get("transcript", "")
        hyp_text = clean_text(hyp_text)

        metrics = compute_reward(reference, hyp_text, pn_weight=args.pn_weight, wer_weight=args.wer_weight, semantic_weight=args.semantic_weight, pn_extractor=pn_extractor_fn, disable_semantic=args.disable_semantic)
        results.append({
            "audio_path": audio_path,
            "reference": reference,
            "hypothesis": hyp_text,
            "wer": metrics["wer"],
            "proper_noun_miss_rate": metrics["proper_noun_miss_rate"],
            "proper_noun_details": metrics["proper_noun_details"],
            "semantic_similarity": metrics["semantic_similarity"],
            "reward": metrics["reward"],
            "weights": {"pn_weight": args.pn_weight, "wer_weight": args.wer_weight, "semantic_weight": args.semantic_weight}
        })

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()