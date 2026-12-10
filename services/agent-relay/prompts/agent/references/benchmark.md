# Translation quality evidence

Recorded 2026-11-07. Korean dialogue text → English/Japanese/Simplified Chinese, each figure one combined score with no per-language breakdown; Astra-high MQM penalty, lower is better. Quality evidence, not speed or default recommendations. The product's Gemma 4 26B + 31B option runs Gemma 4 26B A4B and uses 31B only when 26B A4B cannot serve a request, so the 26B A4B figure is that option's measurement; 31B was not measured separately.

The input was correct text, so these figures rank translation alone. Live captions also carry recognition errors that translation cannot undo, so real-use quality is lower and depends on the recognizer too. No current measurement compares recognition providers or recognition-plus-translation pipelines.

| Translation option | Penalty |
| --- | ---: |
| GPT-6 Luna | 0.189 |
| DeepSeek V4.1 Flash, thinking disabled | 0.452 |
| Gemma 4 26B A4B | 0.639 |
| Index-Translate 35B-A3B | 1.090 |
| Gemma 4 E4B QAT Q4, local llama.cpp | 1.927 |
