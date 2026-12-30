<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../images/hero-dark.png" />
    <img src="../images/hero-light.png" alt="PuriPuly" width="420" />
  </picture><br>
  <sub>VRChat 실시간 양방향 음성 번역기</sub>
</h1>

<p align="center">
  <img src="https://img.shields.io/badge/version-3.1.0-blue" alt="Version" />
  <img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-blue" alt="License: AGPL-3.0-or-later" />
  <img src="https://img.shields.io/badge/Rust-1.99.1-000000" alt="Rust 1.99.1" />
  <img src="https://img.shields.io/badge/Flutter-3.50.4-02569B" alt="Flutter 3.50.4" />
  <img src="https://img.shields.io/badge/platform-Windows-lightgrey" alt="Platform" />
</p>

<h2 align="center">
  <a href="../../README.md">🇺🇸 English</a> ·
  🇰🇷 한국어 ·
  <a href="README.ja.md">🇯🇵 日本語</a> ·
  <a href="README.zh-CN.md">🇨🇳 简体中文</a> ·
  <a href="README.ru.md">🇷🇺 Русский</a>
</h2>

---

## 데모

https://github.com/user-attachments/assets/c667f44d-b91d-42a9-b24a-e6a993b392d3

https://github.com/user-attachments/assets/74e46802-95b4-41e6-bed0-4405fd01c8d6

PuriPuly를 통해 다른 외국인 친구들과 실제로 소통하는 모습을 더 보고 싶다면:

- [데모 1](https://www.youtube.com/watch?v=3p0CamYui0o)
- [데모 2](https://youtu.be/DoX36Y7J_lc?si=YjbeVTS8v3jGQB1w)
- [데모 3](https://www.youtube.com/watch?v=D0npvp68xNY)

---

<h2 align="center">Finally, talk like real friends.</h2>

<p align="center">
위로하고 싶었는데<br>
<code>괜찮아?</code>밖에 못 건넨 적 있잖아요.
</p>

<br>

<p align="center">
전하고 싶은 마음이<br>
'번역기'로는 안 되는 거 알잖아요.
</p>

<br>

<p align="center">
그래서 만들었어요.
</p>

<br>

## Why PuriPuly?

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/performance/overall-dark.png" />
  <img src="../images/performance/overall-light.png" alt="문장당 평균 오류 페널티, 낮을수록 좋음. PuriPuly에서 사용할 수 있는 모델: GPT-6 Luna 0.19, DeepSeek V4.1 Flash 0.65, Gemma 4 26B A4B 0.76, Index-Translate 35B A3B 1.49, Gemma 4 E4B QAT Q4 2.24, Gemini 4 Live Translate 3.72. 그 외: Papago 4.56, DeepL 5.85, PLaMo 3 Translate 0.8B Q4 6.54, Hy-MT3 1.8B Q8 6.80, Google Translate 7.45. 한국어에서 영어, 일본어, 중국어 간체로 번역한 216개 멀티턴 샘플, Gemba MQM 평가. 평가 모델: Claude Opus 5.6 (high reasoning effort)." />
</picture>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/performance/free-dark.png" />
  <img src="../images/performance/free-light.png" alt="무료 옵션의 문장당 평균 오류 페널티, 낮을수록 좋음. 배수는 PuriPuly의 Index-Translate 기준. PuriPuly: Index-Translate 35B A3B 1.49 (1.0×), Gemma 4 E4B QAT Q4 2.24 (1.5×), Gemini 4 Live Translate 3.72 (2.5×). 그 외: VRCLS 4.63 (3.1×), DeepL 5.85 (3.9×), PLaMo 3 Translate 0.8B Q4 6.54 (4.4×), Hy-MT3 1.8B Q8 6.80 (4.5×), Google Translate 7.45 (5.0×). 한국어에서 영어, 일본어, 중국어 간체로 번역한 216개 멀티턴 샘플, Gemba MQM 평가. 평가 모델: Claude Opus 5.6 (high reasoning effort)." />
</picture>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/performance/natural-dark.png" />
  <img src="../images/performance/natural-light.png" alt="자연스러움 5점 만점에 5점을 받은 번역의 비율, 높을수록 좋음. PuriPuly에서 사용할 수 있는 모델: GPT-6 Luna 59%, Gemma 4 26B A4B 58%, Index-Translate 35B A3B 36%, DeepSeek V4.1 Flash 28%, Gemma 4 E4B QAT Q4 24%, Gemini 4 Live Translate 8%. 그 외: DeepL 11%, PLaMo 3 Translate 0.8B Q4 8%, Google Translate 4%, Papago 3%, Hy-MT3 1.8B Q8 2%. 한국어에서 영어, 일본어, 중국어 간체로 번역한 216개 멀티턴 샘플. 평가 모델: Claude Opus 5.6 (high reasoning effort)." />
</picture>
</p>

<sub>[평가 방법과 전체 결과](https://github.com/kapitalismho/korean-llm-context-translation-benchmark)</sub>

### [📥 다운로드](https://github.com/kapitalismho/PuriPuly-heart/releases/latest)

## PuriPuly란?

PuriPuly는 내 목소리와 상대방의 목소리를 실시간으로 번역하는 Windows용 양방향 음성 번역기예요.
LLM을 통한 자연스러운 번역을 추구하고 있어요.
딱딱한 번역을 넘어 진짜 사람 대 사람간의 소통이 가능할 수 있도록요.
VRChat, Discord를 포함하여 여러 환경에서 사용 가능해요.

- **LLM 기반 현지화**: 슬랭, 구어체, 반말/존댓말까지 자연스럽게
- **맥락 기억**: 문맥을 고려한 자연스러운 대화 흐름 유지
- **양방향 음성 번역**: 상대 음성도 같이 번역, VR 자막 오버레이 지원
- **사진 번역**: VR 속에서 찍은 사진을 바로 번역, 매일 무료 제공
- **설정 없이 바로 사용**: 직접 복잡하게 설정할 필요 없이 내장 에이전트가 최적의 경험을 제공해요.
- **로컬 음성 인식과 번역**: Cohere·Qwen 음성 인식과 Gemma 번역을 내 컴퓨터에서 실행해요.

## 자주 묻는 질문

- **번역 품질은 어느정도인가요?**
→ 사람과 사람이 나눌 수 있는 가장 깊은 대화까지 무리 없이 나눌 수 있어요. 또한 전통적인 상용 번역 서비스들을 큰 차이로 앞서요. 자세한 내용은 위의 번역 비교 차트를 봐주세요.
- **말하고 번역이 되기까지 시간이 얼마나 걸리나요?**
→ 최적의 상황이라면 지연시간은 1초 부근이에요. 상대방의 발화가 끝났을 때가 기준이에요.
- **사용하는데 돈이 드나요?**
→ 무료로 바로 사용할 수 있어요. 무료 옵션만으로도 충분히 좋은 성능이 나와요. 또한 유료 모델들도 매우 저렴하게 사용할 수 있어요. 1달러에 수천번 사용할 수 있어요.
- **음성 인식이 느려요**
→ 로컬 ASR을 사용할 때 컴퓨팅이 부족한 상황이라면 처리 시간이 늦어 질 수 있어요. 이때는 클라우드 STT 서비스로 바꾸는 걸 추천해요.
- **개인 데이터는 어떻게 처리되나요?**
→ 음성 번역을 할 때 **PuriPuly 서버에는 음성과 대화 내용이 전송되지 않아요.** 또한 모든 소스 코드가 이 저장소에 공개되어 있어 네트워크 동작을 직접 검증할 수 있어요.  
  클라우드 모델을 쓰면 필요한 음성이나 텍스트는 해당 서비스로 바로 전송돼요. [Puri 채팅과 직접 보내는 지원 보고서](../../PRIVACY.md#6-puri-assistant-and-voluntary-support-reports)는 PuriPuly 서버를 거쳐요.

---

## 비용

### 1달러 당 사용 가능 횟수

#### 권장 모델


| LLM \ ASR                 | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
| ------------------------- | --------- | ------------------- | ------ | ---------- |
| **Index-Translate 35B A3B**   | 무제한       | 무제한                 | 5,000회 | 7,260회     |
| **Gemma 4 26B A4B + 31B** | 44,230회 | 44,230회 | 4,490회 | 6,240회 |
| **DeepSeek V4.1 Flash (OpenRouter)** | 35,010회 | 35,010회 | 4,380회 | 6,010회 |
| **DeepSeek V4.1 Flash (공식 API)** | 22,050회 | 22,050회 | 4,080회 | 5,460회 |
| **GPT-6 Luna** | 15,730회 | 15,730회 | 3,790회 | 4,970회 |


#### 기타 모델


| LLM \ ASR                    | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
| ---------------------------- | --------- | ------------------- | ------ | ---------- |
| **Gemma 4 E4B & 26B (Local)** | 무제한       | 무제한                 | 5,000회 | 7,260회     |
| **Qwen 3.8 Flash**           | 16,740회   | 16,740회             | 3,850회 | 5,060회     |


### 발화당 비용

#### 권장 모델


| LLM \ ASR                 | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
| ------------------------- | --------- | ------------------- | ------ | ---------- |
| **Index-Translate 35B A3B**   | 0원        | 0원                  | ~0.3원  | ~0.2원      |
| **Gemma 4 26B A4B + 31B** | ~0.03원 | ~0.03원 | ~0.3원 | ~0.2원 |
| **DeepSeek V4.1 Flash (OpenRouter)** | ~0.04원 | ~0.04원 | ~0.3원 | ~0.2원 |
| **DeepSeek V4.1 Flash (공식 API)** | ~0.06원 | ~0.06원 | ~0.3원 | ~0.3원 |
| **GPT-6 Luna** | ~0.09원 | ~0.09원 | ~0.4원 | ~0.3원 |


#### 기타 모델


| LLM \ ASR                    | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
| ---------------------------- | --------- | ------------------- | ------ | ---------- |
| **Gemma 4 E4B & 26B (Local)** | 0원        | 0원                  | ~0.3원  | ~0.2원      |
| **Qwen 3.8 Flash**            | ~0.08원    | ~0.08원              | ~0.4원  | ~0.3원      |


- *(입력 400 토큰 + 출력 12토큰) x 발화 1회당 평균 LLM 호출 횟수 1.2회 가정*
- *1달러 당 사용 가능 횟수는 발화당 비용 테이블의 반올림 전 계산값 기준*
- *모든 비용과 사용 가능 횟수는 근사치 계산*
- *캐시 히트율(입력 토큰 중 캐시된 비율)은 DeepSeek V4.1 Flash OpenRouter 65%, 공식 API 50%, Gemma 4 50%, GPT-6 Luna 70% 가정*
- *GPT-6 Luna는 OpenAI API 요금 기준 / ChatGPT로 연결하면 API 요금 대신 Codex 한도를 사용해요*
- *Qwen API 비용은 베이징 리전 기준, 캐시 할인 미적용 가정*
- *요금표 기준: 2026년 12월 30일*
- *1 달러 = 1400원*

### 무료 크레딧


| 서비스               | 무료 크레딧      | 기한  | 비고         |
| ----------------- | ----------- | --- | ---------- |
| **Deepgram**      | $200        | 없음  | 카드 등록 불필요 |
| **ElevenLabs**    | 10,000 크레딧 | 매월 갱신 | 카드 등록 불필요 |
| **Gemini Transcribe Live 1** | 프리티어 | 없음 | 프리티어에서 사실상 무제한 |
| **Alibaba Cloud** | 모델당 100만 토큰 | 90일 | 싱가포르 리전 기준 |
| **Alibaba Cloud** | ¥300        | 1년  | 중국 내 학생 대상 |


---

## 로컬 모델

PuriPuly에서는 다음과 같은 로컬 모델들이 탑재되어 있어요. 더불어서 OpenAI 호환 API와도 연결할 수 있어요.
Vulkan을 지원해서 Radeon이나 Arc에서도 GPU를 쓸 수 있어요. 호환되는 NVIDIA 그래픽 카드에서는 CUDA도 사용할 수 있어요.

**ASR**


| 모델                         | 실행 환경 | 양자화  |
| -------------------------- | ----- | ---- |
| Cohere Transcribe 2 Nano | CPU | Q8_0 |
| GigaAM-v4 e2e-RNN-T | CPU | Q8_0 |
| Fun-ASR-Nano-2512 | CPU | Q8_0 |
| Kanaria v1.0 (ja)          | CPU   | INT8 |
| Qwen3-ASR 1.7B             | GPU   | Q6_K |
| Cohere Transcribe 2 2B | GPU | Q6_K |
| OpenAI 호환 API              | —     | —    |

**LLM**


| 모델                 | 실행 환경     | 양자화        |
| ------------------ | --------- | ---------- |
| Gemma 4 E4B IT QAT | CPU / GPU | UD Q4_K_XL |
| Gemma 4 26B A4B IT QAT | GPU 전용 | UD Q4_K_XL |
| OpenAI 호환 API      | —         | —          |

---

# 내장 에이전트 Puri에게 궁금한걸 물어보세요!

## 사용법

1. [다운로드 페이지](https://github.com/kapitalismho/PuriPuly-heart/releases/latest)에서 최신 버전 다운로드
2. PuriPuly 설치
3. **TALK** 버튼 클릭
4. **TRANS** 버튼 클릭. 처음 설치하면 API 키 없이 Index-Translate 35B를 사용해요. 응답이 늦거나 서비스가 중단되면 설정을 바꾸지 않고 9B로 번역할 수 있어요. 설정 안내가 나오면 따라 주세요.
5. **CAPTIONS** 버튼을 눌러 자막 켜기
6. (선택) **LISTEN** 버튼을 눌러 상대 음성 번역 켜기

   > 상대 음성 번역 기능이 제대로 작동하기 위해서는 시끄럽지 않은 공간이 필요해요. VRChat에서 사용할 경우 Earmuff 기능을 사용해서 환경을 통제해주세요.

7. VRChat에서 OSC 활성화: Action menu → Settings → OSC → Enable

양방향 제어 설정과 안정적인 파라미터 ABI는 [VRChat OSC 컨트롤](../vrchat-osc.md)을 참고하세요.

---

### 중국 사용자를 위한 안내

Soniox/Gemini/Deepgram이 차단된 지역이라면 아래와 같은 조합으로 사용해주세요.

- STT: **Qwen Audio**
- LLM: **DeepSeek V4.1 Flash**

   > 디스코드 대신 QQ를 통해 인증할 수 있어요.

---

### 자신의 API 키 사용하기

사용하려는 서비스에 따라 알맞은 가이드를 보고 따라해주세요.

번역용 LLM은 OpenRouter를 통해서 Gemma 4 모델을 사용하는 것을 추천해요.

혹시 이왕 설정하는 김에 ASR 쪽도 같이 설정하면 어떨까요?
PuriPuly는 클라우드 ASR와 결합했을 때 최상의 경험을 제공해요.
또한 클라우드 프리 티어 옵션을 통해 무료로 사용할 수 있어요.

클라우드 ASR은 우선 Gemini Transcribe Live 1으로 시작하는걸 추천해요.

<details>
<summary><h3>OpenRouter</h3></summary>

1. **설정 > 번역**을 열고 빨간색 원 안의 옵션을 화면과 같이 설정해주세요.
   ![번역 모델 Gemma 4 26B + 31B의 연결을 OpenRouter로 설정한 PuriPuly 설정 화면](../images/openrouter/0.png)

2. 아래로 내려 **API 키**에서 **OpenRouter**를 열고 빨간색 원 안의 버튼을 눌러주세요
   ![PuriPuly의 OpenRouter API 키 화면, Authenticate with OpenRouter 버튼 표시](../images/openrouter/1.png)

3. OpenRouter에서 로그인하세요
   ![OpenRouter 계정 만들기 화면](../images/openrouter/2.png)

4. 빨간색 원 안의 버튼을 눌러 결제창을 빠져나가세요
   ![OpenRouter 크레딧 금액 선택 화면, 결제를 건너뛰는 Maybe later 링크 표시](../images/openrouter/3.png)

5. **Authorize** 버튼을 누르세요
   ![OpenRouter 인증 요청 화면, Authorize 버튼 표시](../images/openrouter/4.png)

6. 사용할 만큼 선불금을 충전하세요
   ![OpenRouter 크레딧 페이지, Add Credits 버튼 표시](../images/openrouter/5.png)

<details>
<summary><h3>Authorize 버튼을 눌렀는데도 인증이 되지 않았다면</h3></summary>

아래 절차로 API 키를 발급해 **설정 > 번역 > API 키 > OpenRouter**에 붙여넣으면 브라우저 인증을 건너뛸 수 있습니다. 붙여넣으면 바로 저장과 검증이 진행되며, 인증 버튼을 다시 누를 필요는 없습니다.

네트워크·프록시·TLS 인증서·서비스 오류가 키가 잘못됐다는 뜻은 아닙니다. 앱은 실패 종류를 구분하고 키나 인증 코드 없이 안전한 진단 정보를 자동으로 기록합니다. SOCKS5 프록시를 지원하며, Windows 네이티브 앱은 명시적으로 설정된 CA 인증서 구성을 유지합니다. 인증서 검증을 끄거나 연결되지 않는 프록시를 몰래 우회하지 않습니다.

6. 오른쪽 상단의 계정을 클릭 한 후 왼쪽의 API Keys 탭에 들어간 후 중앙의 Create 버튼을 누르세요
   ![OpenRouter API Keys 페이지, 계정 메뉴와 API Keys 탭, Create 버튼 표시](../images/openrouter/6.png)

7. Create 버튼을 누르세요
   ![OpenRouter API 키 생성 창, Create 버튼 표시](../images/openrouter/7.png)

8. 버튼을 눌러 API 키를 복사한 후 **설정 > 번역 > API 키 > OpenRouter**에 붙여넣으세요
   ![새로 만든 OpenRouter API 키, 복사 버튼 표시](../images/openrouter/8.png)

</details>

</details>

<details>
<summary><h3>DeepSeek</h3></summary>

1. **설정 > 번역**을 열고 빨간색 원 안의 옵션을 화면과 같이 설정해주세요.
   ![번역 모델 DeepSeek V4.1 Flash의 연결을 DeepSeek API로 설정한 PuriPuly 설정 화면](../images/deepseek/0.png)

2. [deepseek 공식 홈페이지](https://www.deepseek.com/en/)에 접속해서 **Access API** 버튼을 클릭하세요.
   ![DeepSeek 공식 홈페이지, Access API 버튼 표시](../images/deepseek/1.png)

3. 홈페이지에서 로그인하세요
   ![DeepSeek Platform 로그인 화면](../images/deepseek/2.png)

4. API Keys 탭으로 이동한 후 **Create new API Keys**를 누르세요.
   ![DeepSeek API keys 페이지, Create new API key 버튼 표시](../images/deepseek/3.png)

5. 버튼을 눌러 API 키를 복사한 후 **설정 > 번역 > API 키 > DeepSeek**에 붙여넣으세요
   ![새로 만든 DeepSeek API 키, Copy 버튼 표시](../images/deepseek/4.png)

6. Top Up 탭으로 이동한 후 사용할 만큼 선불금을 충전하세요
   ![DeepSeek Top up 페이지의 충전 금액과 결제 수단](../images/deepseek/5.png)

</details>

<details>
<summary><h3>Cloud Free Tier ASR (Gemini, Deepgram, ElevenLabs)</h3></summary>

1. **설정 > 번역**을 열고 두 ASR 옵션을 사진과 같이 설정해주세요.
   ![내 음성 인식과 상대 음성 인식을 모두 Auto Select (Cloud Free Tier)로 설정한 PuriPuly 설정 화면](../images/ASR_freetier/1.png)

2. (선택) **API 키**를 열고 위쪽의 **자동 선택 (클라우드 프리 티어)** 를 눌러 사용하고자 하는 ASR 제공자들을 선택해주세요.
   ![PuriPuly의 Cloud Free Tier 음성 인식 선택 화면: ElevenLabs Scribe, Gemini Transcribe Live 1, Deepgram](../images/ASR_freetier/2.png)

3. 가이드를 보고 API 키를 발급한 후 **API 키**에 붙여넣어주세요.

<details>
<summary><h3>Gemini</h3></summary>

1. [Google AI Studio](https://aistudio.google.com/apikey)에 접속해서 **Get API key** 버튼을 클릭하세요.
   ![Google AI Studio API Keys 페이지, Create API key 버튼 표시](../images/gemini/1.png)

2. 새로운 프로젝트를 만드세요.
   ![Google AI Studio 키 생성 창의 프로젝트 목록, Create project 항목 표시](../images/gemini/2.png)

3. 임의의 이름을 지어주세요.
   ![Google AI Studio 새 프로젝트 창, 이름 입력란과 Create project 버튼 표시](../images/gemini/3.png)

4. 만든 프로젝트를 선택하고 **Create key**를 눌러주세요
   ![프로젝트를 선택한 Google AI Studio 키 생성 창, Create key 버튼 표시](../images/gemini/4.png)

5. 동그라미 친 곳을 눌러주세요.
   ![Google AI Studio API 키 목록, 새로 만든 Gemini API 키 표시](../images/gemini/5.png)

6. 동그라미 친 곳을 눌러 key를 복사하세요.
   ![Gemini API 키 상세 창, 복사 버튼 표시](../images/gemini/6.png)

<details>
<summary><h3>제미나이 유료 구독자라면</h3></summary>

7. [Google Developer Program](https://developers.google.com/program/my-benefits) 에 들어가 프로그램에 참여하세요
   ![Google Developer Program 혜택 페이지, Join the program 버튼 표시](../images/gemini/8.png)

8. 유료 티어 프로젝트를 선택하세요
   ![Google Developer Program 혜택 목록, 월간 Gen AI & Cloud 크레딧의 결제 계정 선택란 표시](../images/gemini/9.png)

</details>

</details>

<details>
<summary><h3>Deepgram</h3></summary>

1. [Deepgram Console](https://console.deepgram.com/)에 접속하여 로그인하세요.
   ![Deepgram 홈페이지, Sign Up Free 버튼 표시](../images/deepgram/1.png)

2. 가입 환영 메시지 및 설문이 나오면 **Skip**을 눌러 건너뛰세요.
   ![Deepgram 가입 설문 화면, Skip 버튼 표시](../images/deepgram/2.png)

3. 서비스 선택 화면에서 **STT (Speech-to-Text)**를 선택하세요.
   ![Deepgram 서비스 선택 화면, Speech to Text 항목 표시](../images/deepgram/3.png)

4. API Keys 메뉴에서 **Create a New API Key**를 클릭하세요.
   ![Deepgram 콘솔, Free API Key 버튼 표시](../images/deepgram/4.png)

5. 키 이름을 입력하고(예: `puripuly`) 생성하세요.
   ![Deepgram API 키 생성 창, 키 이름 입력란과 Create Key 버튼 표시](../images/deepgram/5.png)

6. 생성된 키를 복사하여 PuriPuly 설정에 붙여넣으세요.
   ![새로 만든 Deepgram API 키, 복사 버튼 표시](../images/deepgram/6.png)

</details>

<details>
<summary><h3>ElevenLabs</h3></summary>

1. [ElevenLabs](https://elevenlabs.io)에 접속하여 'Sign up' 버튼 눌러주세요.
   ![ElevenLabs 홈페이지, Sign up 버튼 표시](../images/elevenlabs/1.png)

2. 'Continue' 버튼을 눌러주세요.
   ![ElevenLabs 플랫폼 선택 화면, Continue 버튼 표시](../images/elevenlabs/2.png)

3. 이름을 작성한 후 체크 박스를 눌러주세요. 그 다음 'Next' 버튼을 눌러주세요.
   ![ElevenLabs 가입 정보 입력 화면, 나이 확인 체크박스와 Next 버튼 표시](../images/elevenlabs/3.png)

4. 계속 'Skip' 버튼을 눌러주세요.
   ![ElevenLabs 가입 질문 화면, Skip 버튼 표시](../images/elevenlabs/4.png)

5. 결제 창이 나오면 'Skip' 버튼을 눌러주세요.
   ![ElevenLabs 요금제 선택 화면, Skip 버튼 표시](../images/elevenlabs/5.png)

6. 왼쪽 하단의 'Switch' 버튼을 누른 후 'ElevenAPI'로 전환해주세요.
   ![ElevenLabs 왼쪽 아래 메뉴, Switch 버튼과 ElevenAPI 항목 표시](../images/elevenlabs/6.png)

7. 왼쪽 탭에서 'API keys'를 누른 후 중앙의 'Create Key'를 눌러주세요.
   ![ElevenLabs API Keys 페이지, Create Key 버튼 표시](../images/elevenlabs/7.png)

8. Speech to Text 권한을 부여한 후에 'Create Key' 버튼을 눌러주세요.
   ![ElevenLabs API 키 권한 설정, Speech to Text 권한과 Create Key 버튼 표시](../images/elevenlabs/8.png)

9. API 키를 복사하여 PuriPuly에 붙여넣어주세요.
   ![새로 만든 ElevenLabs API 키와 Copy to Clipboard 버튼](../images/elevenlabs/9.png)

</details>

</details>

<details>
<summary><h3>Qwen</h3></summary>

1. 지역에 따라 알맞는 경로로 Alibaba Cloud Model Studio에 접속하세요.
   - [중국 본토](https://bailian.console.aliyun.com/cn-beijing)
   - [중국 본토 외 다른 지역](https://bailian.console.alibabacloud.com)

2. 위에서 접속한 주소에서 로그인하세요. 본인이 API 키를 발급받으려는 리전(Region)을 정확히 선택해주세요. (예: Beijing)
   ![Alibaba Cloud Model Studio 첫 화면, China (Beijing) 리전과 Log In 버튼 표시](../images/qwen/1.png)

3. 우측 상단의 **톱니바퀴 아이콘**을 클릭하세요.
   ![Alibaba Cloud Model Studio, 오른쪽 위 톱니바퀴 아이콘 표시](../images/qwen/2.png)

4. 워크스페이스를 생성하고 **API-KEY** 페이지로 넘어가세요.
   ![Alibaba Cloud Model Studio 워크스페이스 페이지, Add Workspace 버튼과 API Key 메뉴 표시](../images/qwen/3.png)

5. **Create API Key**를 클릭하세요.
   ![Alibaba Cloud Model Studio API Key 페이지, Create API Key 버튼 표시](../images/qwen/4.png)

6. 어카운트와 워크스페이스를 할당하고 OK 버튼을 눌러주세요.
   ![Qwen API 키 생성 창, 계정과 워크스페이스, OK 버튼 표시](../images/qwen/5.png)

7. 동그라미 친 곳을 눌러 key를 복사하세요.
   ![Qwen API 키 목록, 복사 버튼 표시](../images/qwen/6.png)

</details>

<details>
<summary><h3>Soniox</h3></summary>

1. [Soniox Console](https://console.soniox.com/)에 로그인하세요.
   ![Soniox 홈페이지, Build with API 버튼 표시](../images/soniox/1.png)

2. 조직 이름을 임의로 적어주세요.
   ![Soniox 조직 이름 입력 창](../images/soniox/2.png)

3. **Add Funds** 버튼을 눌러 결제 수단을 연결하세요.
   ![Soniox 콘솔 대시보드, 결제 수단을 추가하는 Add now 링크 표시](../images/soniox/3.png)

4. 소니옥스는 선불금 충전이 필요해요. 충전 후에 **API Keys** 메뉴로 이동하세요.
   ![Soniox 결제 수단 페이지, Add payment method 버튼과 API Keys 메뉴 표시](../images/soniox/4.png)

5. 새로운 API Key를 생성하세요.
   ![Soniox API 키 생성 창](../images/soniox/5.png)

6. 생성된 키를 복사하여 PuriPuly 설정에 붙여넣으세요.
   ![Soniox API 키 목록, 복사 버튼 표시](../images/soniox/6.png)

</details>



---

## 아키텍처

[`docs/architecture.md`](../architecture.md)를 참고하세요.

---

## 선정

- NL2Repo-Bench(ICML 2026)의 후속 벤치마크 [NL2Repo-Pro](https://arxiv.org/abs/2611.38050)에 수록.

---

## 개발

`dev` 브랜치의 Windows 앱은 Flutter 화면과 Rust 코어로 구성돼요. Python은 개발 도구와 벤치마크에 사용해요. [소스에서 실행하기](../verification.md#running-from-source), [CLI로 조작하기](../cli.md), [기여 안내](../../.github/CONTRIBUTING.md)를 참고하세요.

---

## 기여자

<a href="https://github.com/kapitalismho/PuriPuly-heart/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=kapitalismho/PuriPuly-heart&v=2" alt="Contributors" />
</a>

## Special Thanks

SUI\_32C, Nagikokoro, motoka96, \_Ykol魚, kascr\_, Just Monika V, FLUVIA, Han โชเล่ย์, EA\_PE, Ephedrine, ~ eri ~, fzcfweasdferttgg-png, Welcius, nunu299, 梅雨Shiro, xxxxxShiro, KOZ39, Cornerfish, morgan9e

---

## 라이선스

[AGPL-3.0-or-later](../../LICENSE)

타사 라이선스 및 고지: `src/puripuly_heart/data/THIRD_PARTY_NOTICES.txt`
