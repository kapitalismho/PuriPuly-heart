<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.png" />
    <img src="docs/images/hero-light.png" alt="PuriPuly" width="420" />
  </picture><br>
  <sub>Real-Time Two-Way Voice Translator for VRChat</sub>
</h1>

<p align="center">
  <img src="https://img.shields.io/badge/version-3.1.0-blue" alt="Version" />
  <img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-blue" alt="License: AGPL-3.0-or-later" />
  <img src="https://img.shields.io/badge/Rust-1.99.1-000000" alt="Rust 1.99.1" />
  <img src="https://img.shields.io/badge/Flutter-3.50.4-02569B" alt="Flutter 3.50.4" />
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

<h2 align="center">Finally, talk like real friends.</h2>

<p align="center">
You've been there.<br>
Wanting to comfort a friend,<br>
but only managing: <code>Are you okay?</code>
</p>

<br>

<p align="center">
You already know a 'translator'<br>
can't carry what's truly in your heart.
</p>

<br>

<p align="center">
So I built one that can.
</p>

<br>

## Why PuriPuly?

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/performance/overall-dark.png" />
  <img src="docs/images/performance/overall-light.png" alt="Mean error penalty per sentence, lower is better. Models available in PuriPuly: GPT-6 Luna 0.19, DeepSeek V4.1 Flash 0.65, Gemma 4 26B A4B 0.76, Index-Translate 35B A3B 1.49, Gemma 4 E4B QAT Q4 2.24, Gemini 4 Live Translate 3.72. Others: Papago 4.56, DeepL 5.85, PLaMo 3 Translate 0.8B Q4 6.54, Hy-MT3 1.8B Q8 6.80, Google Translate 7.45. Korean to English, Japanese and Simplified Chinese, 216 multi-turn samples, Gemba MQM evaluation. Judge model: Claude Opus 5.6 (high reasoning effort)." />
</picture>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/performance/free-dark.png" />
  <img src="docs/images/performance/free-light.png" alt="Mean error penalty per sentence for free options, lower is better. Multiples are relative to Index-Translate in PuriPuly. PuriPuly: Index-Translate 35B A3B 1.49 (1.0×), Gemma 4 E4B QAT Q4 2.24 (1.5×), Gemini 4 Live Translate 3.72 (2.5×). Others: VRCLS 4.63 (3.1×), DeepL 5.85 (3.9×), PLaMo 3 Translate 0.8B Q4 6.54 (4.4×), Hy-MT3 1.8B Q8 6.80 (4.5×), Google Translate 7.45 (5.0×). Korean to English, Japanese and Simplified Chinese, 216 multi-turn samples, Gemba MQM evaluation. Judge model: Claude Opus 5.6 (high reasoning effort)." />
</picture>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/performance/natural-dark.png" />
  <img src="docs/images/performance/natural-light.png" alt="Share of translations rated 5 out of 5 for naturalness, higher is better. Models available in PuriPuly: GPT-6 Luna 59%, Gemma 4 26B A4B 58%, Index-Translate 35B A3B 36%, DeepSeek V4.1 Flash 28%, Gemma 4 E4B QAT Q4 24%, Gemini 4 Live Translate 8%. Others: DeepL 11%, PLaMo 3 Translate 0.8B Q4 8%, Google Translate 4%, Papago 3%, Hy-MT3 1.8B Q8 2%. Korean to English, Japanese and Simplified Chinese, 216 multi-turn samples. Judge model: Claude Opus 5.6 (high reasoning effort)." />
</picture>
</p>

<sub>[Method and full results](https://github.com/kapitalismho/korean-llm-context-translation-benchmark)</sub>

### [📥 Download](https://github.com/kapitalismho/PuriPuly-heart/releases/latest)

## What is PuriPuly?

PuriPuly is a two-way voice translator for Windows that translates your voice and the other person's voice in real time.
We aim for natural translation through LLMs.
Beyond stiff literal translation, so real person-to-person conversation can happen.
It works in many environments, including VRChat and Discord.

- **LLM-Powered Localization**: Slang, colloquialisms, and casual/formal speech, all rendered naturally.
- **Context Memory**: Keeps the conversation flowing naturally with awareness of prior context.
- **Two-way Voice Translation**: Translates the other person's voice too, with VR subtitle overlay support.
- **Photo Translation**: Instantly translates photos taken in VR, free every day.
- **No setup required**: No need to configure the complicated settings yourself; the built-in agent provides the best experience.
- **Local speech recognition and translation**: Run Cohere and Qwen speech recognition and Gemma translation on your own computer.

## Q&A

- **How good is the translation quality?**
→ You can comfortably have even the deepest conversations people can share. It also outperforms traditional commercial translation services by a wide margin. See the translation comparison charts above for details.

- **How long does it take from speaking to getting a translation?**
→ Under optimal conditions, latency is around 1 second, measured from when the speaker finishes talking.

- **Does it cost money to use?**
→ You can start right away for free. Free options alone already perform well enough. Paid models are also very inexpensive — thousands of uses for $1.

- **Voice recognition is slow.**
→ When using local ASR, processing times can be slow if compute resources are limited. In this case, we recommend switching to a cloud STT service.

- **How is personal data handled?**
→ **Voice translation never sends your audio or conversation to PuriPuly servers.** All source code is public in this repository, so you can verify the network behavior yourself.  
  If you use cloud models, the audio or text they need goes directly to the provider. [Puri chat and support reports you choose to send](PRIVACY.md#6-puri-assistant-and-voluntary-support-reports) go through PuriPuly servers.

---

## Cost

### Uses per Dollar

#### Recommended Models

| LLM \ ASR | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Index-Translate 35B A3B** | Unlimited | Unlimited | 5,000 | 7,260 |
| **Gemma 4 26B A4B + 31B** | 44,230 | 44,230 | 4,490 | 6,240 |
| **DeepSeek V4.1 Flash (OpenRouter)** | 35,010 | 35,010 | 4,380 | 6,010 |
| **DeepSeek V4.1 Flash (Official API)** | 22,050 | 22,050 | 4,080 | 5,460 |
| **GPT-6 Luna** | 15,730 | 15,730 | 3,790 | 4,970 |

#### Other Models

| LLM \ ASR | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Gemma 4 E4B & 26B (Local)** | Unlimited | Unlimited | 5,000 | 7,260 |
| **Qwen 3.8 Flash** | 16,740 | 16,740 | 3,850 | 5,060 |

### Cost per Utterance

#### Recommended Models

| LLM \ ASR | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Index-Translate 35B A3B** | $0 | $0 | ~$0.0002 | ~$0.00014 |
| **Gemma 4 26B A4B + 31B** | ~$0.00002 | ~$0.00002 | ~$0.0002 | ~$0.00016 |
| **DeepSeek V4.1 Flash (OpenRouter)** | ~$0.00003 | ~$0.00003 | ~$0.0002 | ~$0.00017 |
| **DeepSeek V4.1 Flash (Official API)** | ~$0.00005 | ~$0.00005 | ~$0.0002 | ~$0.00018 |
| **GPT-6 Luna** | ~$0.00006 | ~$0.00006 | ~$0.0003 | ~$0.00020 |

#### Other Models

| LLM \ ASR | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Gemma 4 E4B & 26B (Local)** | $0 | $0 | ~$0.0002 | ~$0.00014 |
| **Qwen 3.8 Flash** | ~$0.00006 | ~$0.00006 | ~$0.0003 | ~$0.00020 |

*   *Based on (Input 400 tokens + Output 12 tokens) × 1.2 avg LLM calls per utterance.*
*   *Uses per Dollar is derived from the un-rounded values in the Cost per Utterance table.*
*   *All costs and usage counts are approximate.*
*   *Assumed cache hit rates (share of input tokens served from cache): DeepSeek V4.1 Flash 65% on OpenRouter and 50% on the official API, Gemma 4 50%, GPT-6 Luna 70%.*
*   *GPT-6 Luna uses OpenAI API pricing; when connected through ChatGPT, it uses your Codex limits instead of API charges.*
*   *Qwen API costs are based on the Beijing region with no cache discount assumed.*
*   *Pricing as of December 30, 2026.*

### Free Credits

| Service | Free Credit | Duration | Note |
|--------|------------|------|------|
| **Deepgram** | $200 | None | No card required |
| **ElevenLabs** | 10,000 credits | Monthly reset | No card required |
| **Gemini Transcribe Live 1** | Free tier | None | Practically unlimited on the free tier |
| **Alibaba Cloud** | 1M tokens per model | 90 days | Singapore region |
| **Alibaba Cloud** | ¥300 | 1 year | Students in China |

---

## Local Models

PuriPuly comes with the following local models built in. You can also connect OpenAI-compatible APIs.
GPU inference supports Vulkan, including on Radeon and Arc. Compatible NVIDIA cards can also use CUDA.

**ASR**

| Model | Runtime | Quantization |
|---|---|---|
| Cohere Transcribe 2 Nano | CPU | Q8_0 |
| GigaAM-v4 e2e-RNN-T | CPU | Q8_0 |
| Fun-ASR-Nano-2512 | CPU | Q8_0 |
| Kanaria v1.0 (ja) | CPU | INT8 |
| Qwen3-ASR 1.7B | GPU | Q6_K |
| Cohere Transcribe 2 2B | GPU | Q6_K |
| OpenAI-compatible API | — | — |

**LLM**

| Model | Runtime | Quantization |
|---|---|---|
| Gemma 4 E4B IT QAT | CPU / GPU | UD Q4_K_XL |
| Gemma 4 26B A4B IT QAT | GPU only | UD Q4_K_XL |
| OpenAI-compatible API | — | — |

---

# Ask the built-in agent Puri anything you're curious about!

## Usage

1. Download the latest version from the [Download page](https://github.com/kapitalismho/PuriPuly-heart/releases/latest).
2. Install PuriPuly.
3. Click the **TALK** button.
4. Click **TRANS**. New installations use Index-Translate 35B without an API key. If it's slow or unavailable, the app can use 9B without changing your selection. Complete setup if prompted.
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

For cloud ASR, we recommend starting with **Gemini Transcribe Live 1**.

<details>
<summary><h3>OpenRouter</h3></summary>

1. Open **Settings > Translation** and set the options inside the red circle as shown in the screenshot.
   ![PuriPuly settings with Gemma 4 26B + 31B translation set to OpenRouter](docs/images/openrouter/0.png)

2. Scroll down to **API Keys**, open **OpenRouter**, and click the button inside the red circle.
   ![OpenRouter API key screen in PuriPuly with the Authenticate with OpenRouter button circled](docs/images/openrouter/1.png)

3. Login at OpenRouter.
   ![OpenRouter account sign-up form](docs/images/openrouter/2.png)

4. Click the button inside the red circle to exit the payment screen.
   ![OpenRouter credit amount screen with the Maybe later link circled](docs/images/openrouter/3.png)

5. Click the **Authorize** button.
   ![OpenRouter authorization request with the Authorize button circled](docs/images/openrouter/4.png)

6. Prepay as much as you plan to use.
   ![OpenRouter Credits page with the Add Credits button circled](docs/images/openrouter/5.png)

<details>
<summary><h3>If clicking Authorize didn't authenticate you</h3></summary>

You can bypass browser authorization by creating an API key as below and pasting it in **Settings > Translation > API Keys > OpenRouter**. The app saves and verifies it right away; you do not need to press the authentication button again.

Network, proxy, TLS certificate, and service errors do not mean your key is invalid. The app distinguishes these failures and automatically records safe diagnostic metadata without the key or authorization code. SOCKS5 proxies are supported; native Windows startup preserves explicitly configured CA certificate settings. Certificate verification stays enabled, and an unavailable proxy is not silently bypassed.

6. Click your account in the top right, go to the API Keys tab on the left, then click the Create button in the center.
   ![OpenRouter API Keys page with the account menu, API Keys tab and Create button circled](docs/images/openrouter/6.png)

7. Click the Create button.
   ![OpenRouter API key form with the Create button circled](docs/images/openrouter/7.png)

8. Click the button to copy the API key, then click **Paste** in **Settings > Translation > API Keys > OpenRouter**.
   ![New OpenRouter API key with the copy button circled](docs/images/openrouter/8.png)

</details>

</details>

<details>
<summary><h3>DeepSeek</h3></summary>

1. Open **Settings > Translation** and set the options inside the red circle as shown in the screenshot.
   ![PuriPuly settings with DeepSeek V4.1 Flash translation set to the DeepSeek API](docs/images/deepseek/0.png)

2. Go to the [DeepSeek official homepage](https://www.deepseek.com/en/) and click the **Access API** button.
   ![DeepSeek home page with Access API circled](docs/images/deepseek/1.png)

3. Login on the homepage.
   ![DeepSeek Platform login page](docs/images/deepseek/2.png)

4. Go to the API Keys tab and click **Create new API Keys**.
   ![DeepSeek API keys page with the Create new API key button circled](docs/images/deepseek/3.png)

5. Click the button to copy the API key, then click **Paste** in **Settings > Translation > API Keys > DeepSeek**.
   ![New DeepSeek API key with the Copy button circled](docs/images/deepseek/4.png)

6. Go to the Top Up tab and prepay as much as you plan to use.
   ![DeepSeek Top up page with payment amounts and methods](docs/images/deepseek/5.png)

</details>

<details>
<summary><h3>Cloud Free Tier ASR (Gemini, Deepgram, ElevenLabs)</h3></summary>

1. Open **Settings > Translation** and set the two ASR options as shown in the screenshot.
   ![PuriPuly settings with both speech recognition options set to Auto Select, Cloud Free Tier](docs/images/ASR_freetier/1.png)

2. (Optional) Open **API Keys**, click **Auto Select (Cloud Free Tier)** at the top, and select the ASR providers you want to use.
   ![PuriPuly Cloud Free Tier providers: ElevenLabs Scribe, Gemini Transcribe Live 1 and Deepgram](docs/images/ASR_freetier/2.png)

3. Follow the guides below to issue API keys and paste them in **API Keys**.

<details>
<summary><h3>Gemini</h3></summary>

1. Go to [Google AI Studio](https://aistudio.google.com/apikey) and click the **Get API key** button.
   ![Google AI Studio API Keys page with the Create API key button circled](docs/images/gemini/1.png)

2. Create a new project.
   ![Google AI Studio key form with Create project circled in the project list](docs/images/gemini/2.png)

3. Choose any name for the project.
   ![Google AI Studio new project form with the name field and Create project button circled](docs/images/gemini/3.png)

4. Select the project you created and click **Create key**.
   ![Google AI Studio key form with a project selected and the Create key button circled](docs/images/gemini/4.png)

5. Click the circled area.
   ![Google AI Studio API key list with the new Gemini API key circled](docs/images/gemini/5.png)

6. Click the circled area to copy the key.
   ![Gemini API key details with the copy button circled](docs/images/gemini/6.png)

<details>
<summary><h3>For Gemini paid subscribers</h3></summary>

7. Go to [Google Developer Program](https://developers.google.com/program/my-benefits) and join the program.
   ![Google Developer Program benefits page with the Join the program button circled](docs/images/gemini/8.png)

8. Select your paid-tier project.
   ![Google Developer Program benefits with the billing account for monthly Gen AI and Cloud credits circled](docs/images/gemini/9.png)

</details>

</details>

<details>
<summary><h3>Deepgram</h3></summary>

1. Login to the [Deepgram Console](https://console.deepgram.com/).
   ![Deepgram home page with the Sign Up Free button circled](docs/images/deepgram/1.png)

2. If you see a welcome message/survey, click **Skip**.
   ![Deepgram welcome survey with Skip circled](docs/images/deepgram/2.png)

3. Select **STT (Speech-to-Text)** on the service selection screen.
   ![Deepgram first service selection with Speech to Text circled](docs/images/deepgram/3.png)

4. In the API Keys menu, click **Create a New API Key**.
   ![Deepgram console with the Free API Key button circled](docs/images/deepgram/4.png)

5. Enter a key name (e.g., `puripuly`) and create.
   ![Deepgram API key form with the key name field and Create Key button circled](docs/images/deepgram/5.png)

6. Copy the generated key and paste it into PuriPuly settings.
   ![New Deepgram API key with the copy button circled](docs/images/deepgram/6.png)

</details>

<details>
<summary><h3>ElevenLabs</h3></summary>

1. Go to [ElevenLabs](https://elevenlabs.io) and click **Sign up**.
   ![ElevenLabs home page with the Sign up button circled](docs/images/elevenlabs/1.png)

2. Click **Continue**.
   ![ElevenLabs platform choice with the Continue button circled](docs/images/elevenlabs/2.png)

3. Enter your name, check the box, and click **Next**.
   ![ElevenLabs profile form with the age confirmation box and Next button circled](docs/images/elevenlabs/3.png)

4. Keep clicking **Skip**.
   ![ElevenLabs sign-up question with Skip circled](docs/images/elevenlabs/4.png)

5. If a payment screen appears, click **Skip**.
   ![ElevenLabs plan selection with Skip circled](docs/images/elevenlabs/5.png)

6. Click **Switch** in the bottom left and switch to **ElevenAPI**.
   ![ElevenLabs menu with Switch and ElevenAPI circled](docs/images/elevenlabs/6.png)

7. Click **API keys** in the left tab, then click **Create Key** in the center.
   ![ElevenLabs API Keys page with the Create Key button circled](docs/images/elevenlabs/7.png)

8. Grant **Speech to Text** permission and click **Create Key**.
   ![ElevenLabs API key permissions with Speech to Text access and the Create Key button circled](docs/images/elevenlabs/8.png)

9. Copy the API key and paste it into PuriPuly.
   ![New ElevenLabs API key with the Copy to Clipboard button](docs/images/elevenlabs/9.png)

</details>

</details>

<details>
<summary><h3>Qwen</h3></summary>

1. Access Alibaba Cloud Model Studio via the appropriate path for your region:
   - [Mainland China](https://bailian.console.aliyun.com/cn-beijing)
   - [Outside Mainland China](https://bailian.console.alibabacloud.com)

2. Login at the URL above. Make sure to select the correct Region for your API key (e.g., Beijing).
   ![Alibaba Cloud Model Studio with the China (Beijing) region highlighted and Log In circled](docs/images/qwen/1.png)

3. Click the **gear icon** in the top right.
   ![Alibaba Cloud Model Studio with the gear icon circled](docs/images/qwen/2.png)

4. Create a workspace and go to the **API-KEY** page.
   ![Alibaba Cloud Model Studio Workspaces page with Add Workspace and API Key circled](docs/images/qwen/3.png)

5. Click **Create API Key**.
   ![Alibaba Cloud Model Studio API Key page with the Create API Key button circled](docs/images/qwen/4.png)

6. Assign an account and workspace, then click OK.
   ![Qwen API key form with the account, workspace and OK button circled](docs/images/qwen/5.png)

7. Click the circled area to copy the key.
   ![Qwen API key list with the copy button circled](docs/images/qwen/6.png)

</details>

<details>
<summary><h3>Soniox</h3></summary>

1. Login to [Soniox Console](https://console.soniox.com/).
   ![Soniox home page with the Build with API button circled](docs/images/soniox/1.png)

2. Enter an organization name of your choice.
   ![Soniox form for setting an organization name](docs/images/soniox/2.png)

3. Click **Add Funds** to link a payment method.
   ![Soniox console dashboard with the Add now payment link circled](docs/images/soniox/3.png)

4. Soniox requires prepaid credits. Once added, go to the **API Keys** menu.
   ![Soniox payment method page with Add payment method and the API Keys menu circled](docs/images/soniox/4.png)

5. Create a new API Key.
   ![Soniox Create API key form](docs/images/soniox/5.png)

6. Copy the generated key and paste it into PuriPuly settings.
   ![Soniox API key list with the copy button circled](docs/images/soniox/6.png)

</details>


---

## Architecture

See [`docs/architecture.md`](docs/architecture.md).

---

## Recognition

- Included in [NL2Repo-Pro](https://arxiv.org/abs/2611.38050), a follow-up to NL2Repo-Bench (ICML 2026).

---

## Development

The Windows app on `dev` pairs a Flutter interface with a Rust core. Python is for development tools and benchmarks. See [running from source](docs/verification.md#running-from-source), [CLI control](docs/cli.md) and [contributing](.github/CONTRIBUTING.md).

---

## Contributors

<a href="https://github.com/kapitalismho/PuriPuly-heart/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=kapitalismho/PuriPuly-heart&v=2" alt="Contributors" />
</a>

## Special Thanks

SUI\_32C, Nagikokoro, motoka96, \_Ykol魚, kascr\_, Just Monika V, FLUVIA, Han โชเล่ย์, EA\_PE, Ephedrine, ~ eri ~, fzcfweasdferttgg-png, Welcius, nunu299, 梅雨Shiro, xxxxxShiro, KOZ39, Cornerfish, morgan9e

---

## License

[AGPL-3.0-or-later](LICENSE)

Third-party licenses and notices: `src/puripuly_heart/data/THIRD_PARTY_NOTICES.txt`
