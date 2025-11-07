pip install sarvamai google-generativeai jiwer sentence-transformers

set the api keys for sarvam ai and google gemini

Run in terminal: python3 hindi_transcribe.py to get the transcription

Manually set up the ground truths (one right and one wrong)

Run in terminal: python3 simple_asr.py --ground_truth ground_truth.json --disable_semantic --pn_weight 0.7 --wer_weight 0.3
proper nouns:70% and word error rate:30% (can be altered)
disabled semantic similarity 

results.json for correct ground truth
results_wrong.json for some errors in ground truth