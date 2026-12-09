<p align="center">
  <img src="src/puripuly_heart/data/icons/icon.png" alt="PuriPuly — Real-Time Two-Way Voice Translator for VRChat" width="128" />
</p>

<h1 align="center">PuriPuly<br>
  <sub>Real-Time Two-Way Voice Translator for VRChat</sub>
</h1>

<p align="center">
  <img src="https://img.shields.io/badge/version-2.14.0-blue" alt="Version" />
  <img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-blue" alt="License: AGPL-3.0-or-later" />
  <img src="https://img.shields.io/badge/python-3.14-yellow" alt="Python" />
  <img src="https://img.shields.io/badge/platform-Windows-lightgrey" alt="Platform" />
</p>

<h2 align="center">
  🇺🇸 English ·
  <a href="docs/readme/README.ko.md">🇰🇷 한국어</a> ·
  <a href="docs/readme/README.ja.md">🇯🇵 日本語</a> ·
  <a href="docs/readme/README.zh-CN.md">🇨🇳 简体中文</a> ·
  <a href="docs/readme/README.ru.md">🇷🇺 Русский</a>
</h2>

---

## Demo

https://github.com/user-attachments/assets/c667f44d-b91d-42a9-b24a-e6a993b392d3

https://github.com/user-attachments/assets/74e46802-95b4-41e6-bed0-4405fd01c8d6

If you want to see more of actual communication with other foreign friends through PuriPuly:
- [Demo 1](https://www.youtube.com/watch?v=3p0CamYui0o)
- [Demo 2](https://youtu.be/DoX36Y7J_lc?si=YjbeVTS8v3jGQB1w)
- [Demo 3](https://www.youtube.com/watch?v=D0npvp68xNY)

---

## Finally, talk like real friends.

You've been there.  
Wanting to comfort a friend,  
but only managing: "Are you okay?"

You already know a 'translator'  
can't carry what's truly in your heart.

So I built one that can.

## What is PuriPuly?

PuriPuly is a two-way voice translator for Windows that translates your voice and the other person's voice in real time.
We aim for natural translation through LLMs.
Beyond stiff literal translation, so real person-to-person conversation can happen.
It works in many environments, including VRChat and Discord.

- **LLM-Powered Localization** — Slang, colloquialisms, and casual/formal speech, all rendered naturally.
- **Context Memory** — Keeps the conversation flowing naturally with awareness of prior context.
- **Two-way Voice Translation** — Translates the other person's voice too, with VR subtitle overlay support.
- **Photo Translation** — Instantly translates photos taken in VR, free every day.
- **No setup required** — No need to configure the complicated settings yourself; the built-in agent provides the best experience.
- **Local speech recognition and translation** — Run Cohere and Qwen speech recognition and Gemma translation on your own computer.

## Q&A

- **How good is the translation quality?**
→ You can comfortably have even the deepest conversations people can share. It also outperforms traditional commercial translation services by a wide margin. See the 'Translation Comparison' section below for details.

- **How long does it take from speaking to getting a translation?**
→ Under optimal conditions, latency is around 1 second, measured from when the speaker finishes talking.

- **Does it cost money to use?**
→ You can start right away for free. Free options alone already perform well enough. Paid models are also very inexpensive — thousands of uses for $1.

- **Voice recognition is slow.**
→ When using local ASR, processing times can be slow if compute resources are limited. In this case, we recommend switching to a cloud STT service.

- **How is personal data handled?**
→ Voice and conversation contents are never sent to PuriPuly servers. In addition, all source code is publicly available in this repository, so you can verify its network behavior directly.

### [📥 Download](https://github.com/kapitalismho/PuriPuly-heart/releases/latest)

---

## Translation Comparison
![Mean error penalty per sentence. Korean to EN / JA / ZH-Hans, 216 multi-turn samples, Gemba MQM evaluation; lower is better. Coral bars are models available in PuriPuly: GPT-6 Luna (0.189), DeepSeek V4.1 Flash (0.452), Gemma 4 26B A4B (0.639), Index-Translate 35B A3B (1.090), Gemma 4 E4B QAT Q4 (1.927). Gray bars are external baselines: Qwen 3.8 Live Translate (1.168), Papago (2.784), Gemini 3.5 Live Translate (2.969), Soniox Translate (3.501), DeepL (3.938), Google Translate (4.477). Only results with a character error rate (CER) of 5% or less were selected for Qwen 3.8, Gemini 3.5, and Soniox. Judge model: GPT-6 Astra (high reasoning effort).](docs/images/performance/1.png)

![Mean error penalty per sentence for free options. Korean to English, Japanese, and Simplified Chinese. 216 multi-turn samples, Gemba MQM evaluation, lower is better. Each bar shows the score and how many times PuriPuly's error penalty it is. PuriPuly Index-Translate 35B A3B: 1.103 (1.0×). VRCLS: 2.694 (2.4×). Gemini 3.5 Live Translate in KiKitan: 2.969 (2.7×). PLaMo 3 Translate 0.8B Q4 in VRCS: 3.932 (3.6×). DeepL in VRCT: 3.974 (3.6×). Google Translate in KiKitan and VRCT: 4.503 (4.1×). Hy-MT2 1.8B Q4 in OVR Overlay Translator: 5.048 (4.6×). Only Gemini 3.5 Live Translate results with a character error rate (CER) of 5% or less were selected. Judge model: GPT-6 Astra (high reasoning effort).](docs/images/performance/2.png)

- Coral bars show PuriPuly configurations at the time of the benchmark.
- We ran the experiment using Microsoft's Gemba MQM framework.
- It was set up as a multi-turn environment to better resemble real conversation.
- For the full results, see [here](https://github.com/kapitalismho/korean-llm-context-translation-benchmark).

## Cost

### Uses per Dollar

#### Recommended Models

| LLM \ ASR | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Index-Translate 35B A3B** | Unlimited | Unlimited | 5,000 | 7,260 |
| **Gemma 4 26B A4B + 31B** | 13,940 | 13,940 | 3,680 | 4,770 |
| **DeepSeek V4.1 Flash** | 16,800 | 16,800 | 3,860 | 5,070 |
| **GPT-6 Luna** | 8,680 | 8,680 | 3,170 | 3,950 |

#### Other Models

| LLM \ ASR | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Gemma 4 E4B & 26B (Local)** | Unlimited | Unlimited | 5,000 | 7,260 |
| **Qwen 3.8 Flash** | 7,460 | 7,460 | 2,990 | 3,680 |

### Cost per Utterance

#### Recommended Models

| LLM \ ASR | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Index-Translate 35B A3B** | $0 | $0 | ~$0.0002 | ~$0.00014 |
| **Gemma 4 26B A4B + 31B** | ~$0.00007 | ~$0.00007 | ~$0.0003 | ~$0.00021 |
| **DeepSeek V4.1 Flash** | ~$0.00006 | ~$0.00006 | ~$0.0003 | ~$0.00020 |
| **GPT-6 Luna** | ~$0.00012 | ~$0.00012 | ~$0.0003 | ~$0.00025 |

#### Other Models

| LLM \ ASR | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Gemma 4 E4B & 26B (Local)** | $0 | $0 | ~$0.0002 | ~$0.00014 |
| **Qwen 3.8 Flash** | ~$0.0001 | ~$0.0001 | ~$0.0003 | ~$0.00027 |

*   *Based on (Input 900 tokens + Output 12 tokens) × 1.2 avg LLM calls per utterance.*
*   *Uses per Dollar is derived from the un-rounded values in the Cost per Utterance table.*
*   *All costs and usage counts are approximate.*
*   *DeepSeek V4.1 Flash assumes a 70% cache hit rate.*
*   *GPT-6 Luna uses OpenAI API pricing with no cache discount assumed; when connected through ChatGPT, it uses your Codex limits instead of API charges.*
*   *Qwen API costs are based on the Beijing region.*
*   *Pricing as of October 17, 2026.*

### Free Credits

| Service | Free Credit | Duration | Note |
|--------|------------|------|------|
| **Deepgram** | $200 | None | No card required |
| **ElevenLabs** | 10,000 credits | Monthly reset | No card required |
| **Gemini 3.5 Transcribe** | Free tier | None | Practically unlimited on the free tier |
| **Alibaba Cloud** | 1M tokens per model | 90 days | Singapore region |
| **Alibaba Cloud** | ¥300 | 1 year | Students in China |

---

## Local Models

PuriPuly comes with the following local models built in. You can also connect OpenAI-compatible APIs.
GPU inference runs on Vulkan. It works regardless of the vendor — Radeon or Arc alike.

**ASR**

| Model | Runtime | Quantization |
|---|---|---|
| Cohere Transcribe 2 Nano | CPU | Q8_0 |
| GigaAM-v4 e2e-RNN-T | CPU | Q8_0 |
| Fun-ASR-Nano-2512 | CPU | Q8_0 |
| Parakeet TDT-CTC 0.6B (ja) | CPU | INT8 |
| Qwen3-ASR 1.7B | GPU | Q6_K |
| Cohere Transcribe 2 2B | GPU | Q6_K |
| OpenAI-compatible API | — | — |

CPU Auto is the default and supports 15 source languages: Nano handles Arabic, German, Greek, English, Spanish, French, Italian, Korean, Dutch, Polish, Portuguese and Vietnamese; Parakeet handles Japanese, Fun-ASR-Nano handles Mandarin Chinese, and GigaAM handles Russian. It uses the configured source language, not automatic language detection. Other languages are rejected without switching to GPU or cloud.

Saved Granite or Fun-ASR-MLT selections migrate to CPU Auto on the affected channel; existing downloaded weights are preserved. Qwen remains the default GPU model, with Cohere 2B as a separate choice. Both channels can share one GPU model, but cannot run different GPU models at once; stop the channels using the current model before switching.

**LLM**

| Model | Runtime | Quantization |
|---|---|---|
| Gemma 4 E4B IT QAT | CPU / GPU | UD Q4_K_XL |
| Gemma 4 26B A4B IT QAT | GPU only (Vulkan) | UD Q4_K_XL |
| OpenAI-compatible API | — | — |

---

# Ask the built-in agent Puri anything you're curious about!

## Usage

1. Download the latest version from the [Download page](https://github.com/kapitalismho/PuriPuly-heart/releases/latest).
2. Install PuriPuly.
3. Click the **TALK** button.
4. Click **TRANS**. New installations use Index without an API key; complete authentication or setup if prompted.
5. Click the **CAPTIONS** button to turn on VR subtitles.
6. (Optional) Click the **LISTEN** button to enable translation of the other person's voice.

   > Peer voice translation needs a low-noise space to work properly. When using it in VRChat, use Earmuff to control the environment.

7. Enable OSC in VRChat: Action menu → Settings → OSC → Enable.

For bidirectional control setup and the stable parameter ABI, see [VRChat OSC controls](docs/vrchat-osc.md).

---

### Note for Users in China

If Soniox/Gemini/Deepgram are blocked in your region, please use the following combination:

- STT: **Qwen Audio**
- LLM: **DeepSeek V4.1 Flash**

   > You can authenticate through QQ instead of Discord.

---

### Using Your Own API Keys

Follow the guide that matches the service you want to use.

For the translation LLM, we recommend using the **Gemma 4** model through **OpenRouter**.

By the way, while you're setting things up, why not configure ASR too?
PuriPuly delivers the best experience when paired with a cloud ASR.
You can also use it for free through the Cloud Free Tier option.

For cloud ASR, we recommend starting with **Gemini 3.5 Transcribe**.

<details>
<summary><h3>OpenRouter</h3></summary>

1. Set the options inside the red circle as shown in the screenshot.
   ![step0](docs/images/openrouter/0.png)

2. In the app, click the button inside the red circle.
   ![step1](docs/images/openrouter/1.png)

3. Login at OpenRouter.
   ![step2](docs/images/openrouter/2.png)

4. Click the button inside the red circle to exit the payment screen.
   ![step3](docs/images/openrouter/3.png)

5. Click the **Authorize** button.
   ![step4](docs/images/openrouter/4.png)

6. Prepay as much as you plan to use.
   ![step5](docs/images/openrouter/5.png)

<details>
<summary><h3>If clicking Authorize didn't authenticate you</h3></summary>

You can bypass browser authorization by creating an API key as below and pasting it into the OpenRouter API Key field. Click outside the field to save and verify it; you do not need to press the authentication button again.

Network, proxy, TLS certificate, and service errors do not mean your key is invalid. The app distinguishes these failures and automatically records safe diagnostic metadata without the key or authorization code. SOCKS5 proxies are supported; native Windows startup preserves explicitly configured CA certificate settings. Certificate verification stays enabled, and an unavailable proxy is not silently bypassed.

6. Click your account in the top right, go to the API Keys tab on the left, then click the Create button in the center.
   ![step6](docs/images/openrouter/6.png)

7. Click the Create button.
   ![step7](docs/images/openrouter/7.png)

8. Click the button to copy the API key, then paste it into the API tab of the translator.
   ![step8](docs/images/openrouter/8.png)

</details>

</details>

<details>
<summary><h3>DeepSeek</h3></summary>

1. Set the options inside the red circle as shown in the screenshot.
   ![step0](docs/images/deepseek/0.png)

2. Go to the [DeepSeek official homepage](https://www.deepseek.com/en/) and click the **Access API** button.
   ![step1](docs/images/deepseek/1.png)

3. Login on the homepage.
   ![step2](docs/images/deepseek/2.png)

4. Go to the API Keys tab and click **Create new API Keys**.
   ![step3](docs/images/deepseek/3.png)

5. Click the button to copy the API key, then paste it into the API tab of the translator.
   ![step4](docs/images/deepseek/4.png)

6. Go to the Top Up tab and prepay as much as you plan to use.
   ![step5](docs/images/deepseek/5.png)

</details>

<details>
<summary><h3>Cloud Free Tier ASR (Gemini, Deepgram, ElevenLabs)</h3></summary>

1. Set the two ASR options as shown in the screenshot.
   ![step1](docs/images/ASR_freetier/1.png)

2. (Optional) Select the ASR providers you want to use.
   ![step2](docs/images/ASR_freetier/2.png)

3. Follow the guides below to issue API keys and enter them in the API key fields.

<details>
<summary><h3>Gemini</h3></summary>

1. Go to [Google AI Studio](https://aistudio.google.com/apikey) and click the **Get API key** button.
   ![step1](docs/images/gemini/1.png)

2. Create a new project.
   ![step2](docs/images/gemini/2.png)

3. Choose any name for the project.
   ![step3](docs/images/gemini/3.png)

4. Select the project you created and click **Create key**.
   ![step4](docs/images/gemini/4.png)

5. Click the circled area.
   ![step5](docs/images/gemini/5.png)

6. Click the circled area to copy the key.
   ![step6](docs/images/gemini/6.png)

<details>
<summary><h3>For Gemini paid subscribers</h3></summary>

7. Go to [Google Developer Program](https://developers.google.com/program/my-benefits) and join the program.
   ![step8](docs/images/gemini/8.png)

8. Select your paid-tier project.
   ![step9](docs/images/gemini/9.png)

</details>

</details>

<details>
<summary><h3>Deepgram</h3></summary>

1. Login to the [Deepgram Console](https://console.deepgram.com/).
   ![step1](docs/images/deepgram/1.png)

2. If you see a welcome message/survey, click **Skip**.
   ![step2](docs/images/deepgram/2.png)

3. Select **STT (Speech-to-Text)** on the service selection screen.
   ![step3](docs/images/deepgram/3.png)

4. In the API Keys menu, click **Create a New API Key**.
   ![step4](docs/images/deepgram/4.png)

5. Enter a key name (e.g., `puripuly`) and create.
   ![step5](docs/images/deepgram/5.png)

6. Copy the generated key and paste it into PuriPuly settings.
   ![step6](docs/images/deepgram/6.png)

</details>

<details>
<summary><h3>ElevenLabs</h3></summary>

1. Go to [ElevenLabs](https://elevenlabs.io) and click **Sign up**.
   ![step1](docs/images/elevenlabs/1.png)

2. Click **Continue**.
   ![step2](docs/images/elevenlabs/2.png)

3. Enter your name, check the box, and click **Next**.
   ![step3](docs/images/elevenlabs/3.png)

4. Keep clicking **Skip**.
   ![step4](docs/images/elevenlabs/4.png)

5. If a payment screen appears, click **Skip**.
   ![step5](docs/images/elevenlabs/5.png)

6. Click **Switch** in the bottom left and switch to **ElevenAPI**.
   ![step6](docs/images/elevenlabs/6.png)

7. Click **API keys** in the left tab, then click **Create Key** in the center.
   ![step7](docs/images/elevenlabs/7.png)

8. Grant **Speech to Text** permission and click **Create Key**.
   ![step8](docs/images/elevenlabs/8.png)

9. Copy the API key and paste it into PuriPuly.
   ![step9](docs/images/elevenlabs/9.png)

</details>

</details>

<details>
<summary><h3>Qwen</h3></summary>

1. Access Alibaba Cloud Model Studio via the appropriate path for your region:
   - [Mainland China](https://bailian.console.aliyun.com/cn-beijing)
   - [Outside Mainland China](https://bailian.console.alibabacloud.com)

2. Login at the URL above. Make sure to select the correct Region for your API key (e.g., Beijing).
   ![step2](docs/images/qwen/1.png)

3. Click the **gear icon** in the top right.
   ![step3](docs/images/qwen/2.png)

4. Create a workspace and go to the **API-KEY** page.
   ![step4](docs/images/qwen/3.png)

5. Click **Create API Key**.
   ![step5](docs/images/qwen/4.png)

6. Assign an account and workspace, then click OK.
   ![step6](docs/images/qwen/5.png)

7. Click the circled area to copy the key.
   ![step7](docs/images/qwen/6.png)

</details>

<details>
<summary><h3>Soniox</h3></summary>

1. Login to [Soniox Console](https://console.soniox.com/).
   ![step1](docs/images/soniox/1.png)

2. Enter an organization name of your choice.
   ![step2](docs/images/soniox/2.png)

3. Click **Add Funds** to link a payment method.
   ![step3](docs/images/soniox/3.png)

4. Soniox requires prepaid credits. Once added, go to the **API Keys** menu.
   ![step4](docs/images/soniox/4.png)

5. Create a new API Key.
   ![step5](docs/images/soniox/5.png)

6. Copy the generated key and paste it into PuriPuly settings.
   ![step6](docs/images/soniox/6.png)

</details>


---

## Architecture

See [`docs/architecture.md`](docs/architecture.md).

---

## Development

Requires Windows x64, standard GIL-enabled CPython **3.14.10**, and [uv](https://docs.astral.sh/uv/) **0.13.6**, matching the CI pins. Install the selected Python explicitly before synchronizing the environment. Run these commands from the repository root.

### Setup

```powershell
uv sync --locked --extra dev --python 3.14.10
```

### GUI

```powershell
uv run python -m puripuly_heart.main run-gui
```

### CLI

The CLI can run the application without a GUI or control an already-running application. See the [CLI guide](docs/cli.md) for commands.

```powershell
uv run python -m puripuly_heart.main cli --help
```

### Verification

```powershell
uv run --locked black --check .
uv run --locked ruff check .
uv run --locked python scripts/ci/check_test_selection.py
```

---

## Contributors

<a href="https://github.com/kapitalismho/PuriPuly-heart/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=kapitalismho/PuriPuly-heart" alt="Contributors" />
</a>

## Special Thanks

SUI\_32C, Nagikokoro, motoka96, \_Ykol魚, kascr\_, Just Monika V, FLUVIA, Han โชเล่ย์, EA\_PE, Ephedrine, ~ eri ~, fzcfweasdferttgg-png, Welcius, nunu299, 梅雨Shiro, xxxxxShiro, KOZ39

---

## License

[AGPL-3.0-or-later](LICENSE)

Third-party licenses and notices: `src/puripuly_heart/data/THIRD_PARTY_NOTICES.txt`
