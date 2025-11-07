import os
import json

SARVAM_API_KEY = "Sarvam API key"

AUDIO_FILE = "sample2.mp3"

LANGUAGE_CODE = "hi-IN"
MODEL = "saarika:v2.5"
NUM_SPEAKERS = 2
OUTPUT_DIR = "./transcription_output"


def transcribe_hindi_audio(audio_path: str, api_key: str) -> str:
    try:
        from sarvamai import SarvamAI
    except ImportError:
        print("Error: sarvamai SDK not installed. Run: pip install sarvamai")
        return ""
    
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found: {audio_path}")
        return ""
    
    if not api_key or api_key == "YOUR_SARVAM_API_KEY_HERE":
        print("Error: Sarvam API key not configured. Please set SARVAM_API_KEY in the script.")
        return ""
    
    print(f"Starting transcription of {audio_path}...")
    print(f"Language: {LANGUAGE_CODE}, Model: {MODEL}, Speakers: {NUM_SPEAKERS}")
    
    client = SarvamAI(api_subscription_key=api_key)
    job = client.speech_to_text_job.create_job(
        language_code=LANGUAGE_CODE,
        model=MODEL,
        with_diarization=True,
        num_speakers=NUM_SPEAKERS
    )
    
    job.upload_files(file_paths=[audio_path])
    job.start()
    print("Transcription job started. Waiting for completion...")
    job.wait_until_complete()
    
    if job.is_failed():
        print("Error: Transcription job failed.")
        return ""
    
    print("Transcription completed. Downloading results...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    job.download_outputs(output_dir=OUTPUT_DIR)
    
    transcript = ""
    for root, _, files in os.walk(OUTPUT_DIR):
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
                    
                    if transcript:
                        break
                except Exception as e:
                    print(f"Warning: Could not read {fpath}: {e}")
                    continue
    
    return transcript


def main():
    print("=" * 60)
    print("Hindi Transcription Script")
    print("=" * 60)
    print()
    
    if not os.path.exists(AUDIO_FILE):
        print(f"Error: Audio file '{AUDIO_FILE}' not found in current directory.")
        print(f"Current directory: {os.getcwd()}")
        return
    
    transcript = transcribe_hindi_audio(AUDIO_FILE, SARVAM_API_KEY)
    
    if transcript:
        print()
        print("=" * 60)
        print("TRANSCRIPTION RESULT:")
        print("=" * 60)
        print(transcript)
        print("=" * 60)
        
        output_file = f"sample{AUDIO_FILE.split('.')[0]}_transcript.txt"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(transcript)
        print(f"\nTranscript saved to: {output_file}")
    else:
        print("Error: No transcript was generated.")


if __name__ == "__main__":
    main()