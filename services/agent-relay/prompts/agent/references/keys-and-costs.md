# Keys and costs

Source: the README cost estimates as of 2026-12-30. Prices and offers change, so present these figures as dated estimates, never as account balances or billing. Counts are approximate per US\$1. The ASR columns count utterances including recognition. Translation-only counts API translation requests, about 1.2 per utterance including retries/speculation, at about 400 input and 12 output tokens each (GPT-6 Luna: 1,270 input). Assumed cached share of input: DeepSeek 65% on OpenRouter and 50% on the official API, Gemma 50%, GPT-6 Luna 70%, others none. Subscription limits are separate.

| Translation route | Translation-only requests | Local / Cloud Free Tier ASR | Soniox | Qwen Audio |
| --- | ---: | ---: | ---: | ---: |
| Index-Translate 35B A3B | No API cost | No API cost | 5,000 | 7,260 |
| Gemma 4 26B A4B + 31B | 53,100 | 44,230 | 4,490 | 6,240 |
| DeepSeek V4.1 Flash, OpenRouter | 42,000 | 35,010 | 4,380 | 6,010 |
| DeepSeek V4.1 Flash, official API, off-peak | 26,500 | 22,050 | 4,080 | 5,460 |
| GPT-6 Luna, OpenAI API | 18,900 | 15,730 | 3,790 | 4,970 |
| Local Gemma 4 E4B & 26B | No API cost | No API cost | 5,000 | 7,260 |
| Qwen 3.8 Flash, Beijing | 20,100 | 16,740 | 3,850 | 5,060 |

**Free credit or generous allowance, recorded 2026-11-07:** Deepgram \$200 trial, no expiry/card; ElevenLabs Scribe 10,000 credits/month, no card; Gemini Transcribe default Free tier. These offers say nothing about a user's remaining credit or account billing. Alibaba: Singapore 1M tokens/model for 90 days; eligible students in China ¥300/year.
