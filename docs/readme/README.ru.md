<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../images/hero-dark.png" />
    <img src="../images/hero-light.png" alt="PuriPuly" width="420" />
  </picture><br>
  <sub>двусторонний голосовой переводчик для VRChat в реальном времени</sub>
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
  <a href="README.ko.md">🇰🇷 한국어</a> ·
  <a href="README.ja.md">🇯🇵 日本語</a> ·
  <a href="README.zh-CN.md">🇨🇳 简体中文</a> ·
  🇷🇺 Русский
</h2>

---

## Демо

https://github.com/user-attachments/assets/c667f44d-b91d-42a9-b24a-e6a993b392d3

https://github.com/user-attachments/assets/74e46802-95b4-41e6-bed0-4405fd01c8d6

Если хотите увидеть больше примеров реального общения с друзьями из других стран через PuriPuly:
- [Демо 1](https://www.youtube.com/watch?v=3p0CamYui0o)
- [Демо 2](https://youtu.be/DoX36Y7J_lc?si=YjbeVTS8v3jGQB1w)
- [Демо 3](https://www.youtube.com/watch?v=D0npvp68xNY)

---

<h2 align="center">Finally, talk like real friends.</h2>

<p align="center">
Бывало же.<br>
Хочешь поддержать друга,<br>
а получается только: <code>Ты в порядке?</code>
</p>

<br>

<p align="center">
Ты и сам знаешь, что «переводчик»<br>
не способен передать то, что на сердце.
</p>

<br>

<p align="center">
Поэтому я создал такой, который может.
</p>

<br>

## Why PuriPuly?

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/performance/overall-dark.png" />
  <img src="../images/performance/overall-light.png" alt="Средний штраф за ошибки на предложение, чем ниже, тем лучше. Модели, доступные в PuriPuly: GPT-6 Luna 0.19, DeepSeek V4.1 Flash 0.65, Gemma 4 26B A4B 0.76, Index-Translate 35B A3B 1.49, Gemma 4 E4B QAT Q4 2.24, Gemini 4 Live Translate 3.72. Другие: Papago 4.56, DeepL 5.85, PLaMo 3 Translate 0.8B Q4 6.54, Hy-MT3 1.8B Q8 6.80, Google Translate 7.45. Перевод с корейского на английский, японский и упрощённый китайский, 216 многоходовых примеров, оценка Gemba MQM. Модель-оценщик: Claude Opus 5.6 (high reasoning effort)." />
</picture>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/performance/free-dark.png" />
  <img src="../images/performance/free-light.png" alt="Средний штраф за ошибки на предложение для бесплатных вариантов, чем ниже, тем лучше. Кратность указана относительно Index-Translate в PuriPuly. PuriPuly: Index-Translate 35B A3B 1.49 (1.0×), Gemma 4 E4B QAT Q4 2.24 (1.5×), Gemini 4 Live Translate 3.72 (2.5×). Другие: VRCLS 4.63 (3.1×), DeepL 5.85 (3.9×), PLaMo 3 Translate 0.8B Q4 6.54 (4.4×), Hy-MT3 1.8B Q8 6.80 (4.5×), Google Translate 7.45 (5.0×). Перевод с корейского на английский, японский и упрощённый китайский, 216 многоходовых примеров, оценка Gemba MQM. Модель-оценщик: Claude Opus 5.6 (high reasoning effort)." />
</picture>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/performance/natural-dark.png" />
  <img src="../images/performance/natural-light.png" alt="Доля переводов с оценкой естественности 5 из 5, чем выше, тем лучше. Модели, доступные в PuriPuly: GPT-6 Luna 59%, Gemma 4 26B A4B 58%, Index-Translate 35B A3B 36%, DeepSeek V4.1 Flash 28%, Gemma 4 E4B QAT Q4 24%, Gemini 4 Live Translate 8%. Другие: DeepL 11%, PLaMo 3 Translate 0.8B Q4 8%, Google Translate 4%, Papago 3%, Hy-MT3 1.8B Q8 2%. Перевод с корейского на английский, японский и упрощённый китайский, 216 многоходовых примеров. Модель-оценщик: Claude Opus 5.6 (high reasoning effort)." />
</picture>
</p>

<sub>[Методика и полные результаты](https://github.com/kapitalismho/korean-llm-context-translation-benchmark)</sub>

### [📥 Скачать](https://github.com/kapitalismho/PuriPuly-heart/releases/latest)

## Что такое PuriPuly?

PuriPuly — двусторонний голосовой переводчик для Windows: переводит в реальном времени вашу речь и речь собеседника.
Мы стремимся к естественному переводу с помощью LLM.
За рамками сухого перевода — к настоящему общению между людьми.
Работает во многих средах, включая VRChat и Discord.

- **Перевод на основе LLM**: сленг, разговорная речь, твои и ваши — всё звучит естественно.
- **Память контекста**: перевод помнит, о чём вы говорили раньше, и не теряет нить беседы.
- **Голосовой перевод в обе стороны**: переводит и вашу речь, и речь собеседника. Есть субтитры в VR.
- **Перевод фото**: мгновенно переводит фотографии, снятые в VR, бесплатно каждый день.
- **Без настройки**: Не нужно самому делать сложные настройки: встроенный агент предоставит лучший опыт.
- **Локальное распознавание и перевод**: запускайте распознавание Cohere и Qwen и перевод Gemma на своём компьютере.

## Вопросы и ответы

- **Насколько хорошее качество перевода?**
→ Можно без труда вести самые глубокие разговоры, на какие только способны люди. К тому же он с большим отрывом опережает традиционные коммерческие сервисы перевода. Подробности — на графиках сравнения перевода выше.

- **Сколько времени от фразы до перевода?**
→ В оптимальных условиях задержка составляет около 1 секунды с момента, когда собеседник закончил говорить.

- **Это стоит денег?**
→ Можно сразу пользоваться бесплатно. Одних бесплатных вариантов уже хватает для хорошего качества. Платные модели тоже очень дёшевы: тысячи использований за $1.

- **Распознавание речи работает медленно**
→ При использовании локального ASR нехватка вычислительных ресурсов может замедлить обработку. В таком случае рекомендуем переключиться на облачный сервис STT.

- **Как обрабатываются личные данные?**
→ **При переводе речи ваш голос и содержание разговоров не отправляются на серверы PuriPuly.** Весь исходный код открыт в этом репозитории, поэтому вы можете сами проверить сетевую активность приложения.  
  Если вы используете облачные модели, необходимые аудио или текст передаются напрямую провайдеру. [Переписка с Puri и отчёты, которые вы сами отправляете в поддержку](../../PRIVACY.md#6-puri-assistant-and-voluntary-support-reports), проходят через серверы PuriPuly.

---

## Стоимость

### Переводов за доллар

#### Рекомендуемые модели

| LLM \ ASR | Локальный ASR | Клауд фри тир | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Index-Translate 35B A3B** | Без ограничений | Без ограничений | 5 000 | 7 260 |
| **Gemma 4 26B A4B + 31B** | 44 230 | 44 230 | 4 490 | 6 240 |
| **DeepSeek V4.1 Flash (OpenRouter)** | 35 010 | 35 010 | 4 380 | 6 010 |
| **DeepSeek V4.1 Flash (официальный API)** | 22 050 | 22 050 | 4 080 | 5 460 |
| **GPT-6 Luna** | 15 730 | 15 730 | 3 790 | 4 970 |

#### Другие модели

| LLM \ ASR | Локальный ASR | Клауд фри тир | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Gemma 4 E4B & 26B (локальный)** | Без ограничений | Без ограничений | 5 000 | 7 260 |
| **Qwen 3.8 Flash** | 16 740 | 16 740 | 3 850 | 5 060 |

### Цена одной фразы

#### Рекомендуемые модели

| LLM \ ASR | Локальный ASR | Клауд фри тир | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Index-Translate 35B A3B** | $0 | $0 | ~$0,0002 | ~$0,00014 |
| **Gemma 4 26B A4B + 31B** | ~$0,00002 | ~$0,00002 | ~$0,0002 | ~$0,00016 |
| **DeepSeek V4.1 Flash (OpenRouter)** | ~$0,00003 | ~$0,00003 | ~$0,0002 | ~$0,00017 |
| **DeepSeek V4.1 Flash (официальный API)** | ~$0,00005 | ~$0,00005 | ~$0,0002 | ~$0,00018 |
| **GPT-6 Luna** | ~$0,00006 | ~$0,00006 | ~$0,0003 | ~$0,00020 |

#### Другие модели

| LLM \ ASR | Локальный ASR | Клауд фри тир | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Gemma 4 E4B & 26B (локальный)** | $0 | $0 | ~$0,0002 | ~$0,00014 |
| **Qwen 3.8 Flash** | ~$0,00006 | ~$0,00006 | ~$0,0003 | ~$0,00020 |

*   *Расчёт: (400 входных + 12 выходных токенов) × 1,2 вызова LLM на фразу.*
*   *Переводов за доллар — по неокруглённым значениям.*
*   *Все цены приблизительны.*
*   *Доля входных токенов из кэша: DeepSeek V4.1 Flash — 65% через OpenRouter и 50% через официальный API, Gemma 4 — 50%, GPT-6 Luna — 70%.*
*   *GPT-6 Luna — по тарифам OpenAI API. При подключении через ChatGPT вместо оплаты API расходуются лимиты Codex.*
*   *Qwen — по тарифам региона Пекин, без скидки за кэш.*
*   *Цены на 30 декабря 2026 г.*

### Бесплатные кредиты

| Сервис | Бесплатный кредит | Срок | Примечание |
|--------|------------|------|------|
| **Deepgram** | $200 | Без ограничений | Карта не нужна |
| **ElevenLabs** | 10 000 кредитов | Сброс каждый месяц | Карта не нужна |
| **Gemini Transcribe Live 1** | Бесплатный тариф | Без ограничений | На бесплатном тарифе фактически без ограничений |
| **Alibaba Cloud** | 1 млн токенов на модель | 90 дней | Регион Сингапур |
| **Alibaba Cloud** | ¥300 | 1 год | Студенты в Китае |

---

## Локальные модели

В PuriPuly встроены следующие локальные модели. Также можно подключать API, совместимые с OpenAI.
Для вычислений на GPU используется Vulkan, в том числе на Radeon и Arc. На совместимых видеокартах NVIDIA можно использовать и CUDA.

**ASR**

| Модель | Среда выполнения | Квантование |
|---|---|---|
| Cohere Transcribe 2 Nano | CPU | Q8_0 |
| GigaAM-v4 e2e-RNN-T | CPU | Q8_0 |
| Fun-ASR-Nano-2512 | CPU | Q8_0 |
| Kanaria v1.0 (ja) | CPU | INT8 |
| Qwen3-ASR 1.7B | GPU | Q6_K |
| Cohere Transcribe 2 2B | GPU | Q6_K |
| OpenAI-совместимый API | — | — |

**LLM**

| Модель | Среда выполнения | Квантование |
|---|---|---|
| Gemma 4 E4B IT QAT | CPU / GPU | UD Q4_K_XL |
| Gemma 4 26B A4B IT QAT | Только GPU | UD Q4_K_XL |
| OpenAI-совместимый API | — | — |

---

# Спросите встроенного агента Puri обо всём, что хотите узнать!

## Использование

1. Скачайте последнюю версию со [страницы загрузки](https://github.com/kapitalismho/PuriPuly-heart/releases/latest).
2. Установите PuriPuly.
3. Нажмите кнопку **TALK**.
4. Нажмите **TRANS**. После установки приложение использует Index-Translate 35B без API-ключа. Если модель отвечает медленно или недоступна, приложение может перевести текст с помощью 9B, не меняя настройки. Если появятся подсказки, следуйте им.
5. Нажмите кнопку **CAPTIONS** для включения субтитров в VR.
6. *(Необязательно)* Нажмите кнопку **LISTEN** для включения перевода речи собеседника.

   > Для перевода речи собеседника требуется тихое окружение. В VRChat используйте Earmuff.

7. Включите OSC в VRChat: Меню действий → Настройки → OSC → Включить.

Настройка двустороннего управления и стабильный ABI параметров описаны в разделе [Управление VRChat через OSC](../vrchat-osc.md).

---

### Пользователям из Китая

Если Soniox / Gemini / Deepgram у вас заблокированы, попробуйте такую связку:

- STT: **Qwen Audio**
- LLM: **DeepSeek V4.1 Flash**

   > Вместо Discord можно авторизоваться через QQ.

---

### Свои API-ключи

Выберите нужный сервис и следуйте инструкции.

Для перевода рекомендуем Gemma 4 через OpenRouter.

А заодно настройте и распознавание речи!
PuriPuly работает лучше всего с облачным ASR.
Кроме того, с опцией Cloud Free Tier им можно пользоваться бесплатно.

Для облачного ASR рекомендуем начать с **Gemini Transcribe Live 1**.

<details>
<summary><h3>OpenRouter</h3></summary>

1. Откройте **Настройки > Перевод** и установите параметры, обведённые красным, как на скриншоте.
   ![Настройки PuriPuly: для модели перевода Gemma 4 26B + 31B выбран OpenRouter](../images/openrouter/0.png)

2. Прокрутите вниз до **API-ключи**, откройте **OpenRouter** и нажмите кнопку, обведённую красным.
   ![Экран API-ключа OpenRouter в PuriPuly, обведена кнопка Authenticate with OpenRouter](../images/openrouter/1.png)

3. Войдите в OpenRouter.
   ![Форма регистрации в OpenRouter](../images/openrouter/2.png)

4. Нажмите обведённую кнопку, чтобы выйти из экрана оплаты.
   ![Выбор суммы пополнения OpenRouter, обведена ссылка Maybe later для пропуска оплаты](../images/openrouter/3.png)

5. Нажмите **Authorize**.
   ![Запрос авторизации OpenRouter, обведена кнопка Authorize](../images/openrouter/4.png)

6. Пополните баланс на нужную сумму.
   ![Страница Credits в OpenRouter, обведена кнопка Add Credits](../images/openrouter/5.png)

<details>
<summary><h3>Если кнопка Authorize не сработала</h3></summary>

Можно обойти авторизацию в браузере: создайте API-ключ по инструкции ниже и вставьте его в **Настройки > Перевод > API-ключи > OpenRouter**. Приложение сразу сохранит и проверит его; повторно нажимать кнопку авторизации не нужно.

Ошибки сети, прокси, TLS-сертификата или сервиса не означают, что ключ недействителен. Приложение различает эти сбои и автоматически записывает безопасные диагностические данные без ключа и кода авторизации. Поддерживаются SOCKS5-прокси; нативная версия Windows сохраняет явно заданные настройки сертификатов CA. Проверка сертификатов остаётся включённой, а недоступный прокси не обходится автоматически.

6. Нажмите на аккаунт в правом верхнем углу → вкладка API Keys → кнопка Create.
   ![Страница API Keys в OpenRouter, обведены меню аккаунта, вкладка API Keys и кнопка Create](../images/openrouter/6.png)

7. Нажмите Create.
   ![Форма создания API-ключа OpenRouter, обведена кнопка Create](../images/openrouter/7.png)

8. Скопируйте API-ключ и вставьте его в **Настройки > Перевод > API-ключи > OpenRouter**.
   ![Новый API-ключ OpenRouter, обведена кнопка копирования](../images/openrouter/8.png)

</details>

</details>

<details>
<summary><h3>DeepSeek</h3></summary>

1. Откройте **Настройки > Перевод** и установите параметры, обведённые красным, как на скриншоте.
   ![Настройки PuriPuly: для модели перевода DeepSeek V4.1 Flash выбран DeepSeek API](../images/deepseek/0.png)

2. Перейдите на [официальный сайт DeepSeek](https://www.deepseek.com/en/) и нажмите **Access API**.
   ![Главная страница DeepSeek, обведена кнопка Access API](../images/deepseek/1.png)

3. Войдите на сайт.
   ![Страница входа в DeepSeek Platform](../images/deepseek/2.png)

4. Перейдите на вкладку API Keys → **Create new API Keys**.
   ![Страница API keys в DeepSeek, обведена кнопка Create new API key](../images/deepseek/3.png)

5. Скопируйте API-ключ и вставьте его в **Настройки > Перевод > API-ключи > DeepSeek**.
   ![Новый API-ключ DeepSeek, обведена кнопка Copy](../images/deepseek/4.png)

6. Перейдите на вкладку Top Up и пополните баланс.
   ![Страница Top up в DeepSeek: суммы пополнения и способы оплаты](../images/deepseek/5.png)

</details>

<details>
<summary><h3>Cloud Free Tier ASR (Gemini, Deepgram, ElevenLabs)</h3></summary>

1. Откройте **Настройки > Перевод** и установите оба параметра ASR так, как показано на скриншоте.
   ![Настройки PuriPuly: распознавание своей речи и речи собеседника в режиме Auto Select (Cloud Free Tier)](../images/ASR_freetier/1.png)

2. *(Необязательно)* Откройте **API-ключи**, нажмите вверху **Автовыбор (клауд фри тир)** и выберите провайдеров ASR, которых хотите использовать.
   ![Выбор распознавания речи Cloud Free Tier в PuriPuly: ElevenLabs Scribe, Gemini Transcribe Live 1 и Deepgram](../images/ASR_freetier/2.png)

3. Получите API-ключи по инструкциям ниже и вставьте их в разделе **API-ключи**.

<details>
<summary><h3>Gemini</h3></summary>

1. Перейдите в [Google AI Studio](https://aistudio.google.com/apikey) → **Get API key**.
   ![Страница API Keys в Google AI Studio, обведена кнопка Create API key](../images/gemini/1.png)

2. Создайте новый проект.
   ![Создание ключа в Google AI Studio, в списке проектов обведён пункт Create project](../images/gemini/2.png)

3. Введите любое имя.
   ![Новый проект в Google AI Studio, обведены поле имени и кнопка Create project](../images/gemini/3.png)

4. Выберите проект → **Create key**.
   ![Создание ключа в Google AI Studio с выбранным проектом, обведена кнопка Create key](../images/gemini/4.png)

5. Нажмите на обведённую область.
   ![Список API-ключей в Google AI Studio, обведён новый ключ Gemini](../images/gemini/5.png)

6. Скопируйте ключ.
   ![Сведения об API-ключе Gemini, обведена кнопка копирования](../images/gemini/6.png)

<details>
<summary><h3>Для платных подписчиков Gemini</h3></summary>

7. Перейдите в [Google Developer Program](https://developers.google.com/program/my-benefits) и присоединитесь.
   ![Страница преимуществ Google Developer Program, обведена кнопка Join the program](../images/gemini/8.png)

8. Выберите проект с платным тарифом.
   ![Преимущества Google Developer Program, обведён выбор платёжного аккаунта для ежемесячных кредитов Gen AI и Cloud](../images/gemini/9.png)

</details>

</details>

<details>
<summary><h3>Deepgram</h3></summary>

1. Войдите в [Deepgram Console](https://console.deepgram.com/).
   ![Главная страница Deepgram, обведена кнопка Sign Up Free](../images/deepgram/1.png)

2. Если видите приветствие — нажмите **Skip**.
   ![Приветственный опрос Deepgram, обведена кнопка Skip](../images/deepgram/2.png)

3. Выберите **STT (Speech-to-Text)**.
   ![Выбор сервиса в Deepgram, обведён пункт Speech to Text](../images/deepgram/3.png)

4. В меню API Keys нажмите **Create a New API Key**.
   ![Консоль Deepgram, обведена кнопка Free API Key](../images/deepgram/4.png)

5. Введите имя ключа (например, `puripuly`) и создайте.
   ![Форма создания API-ключа Deepgram, обведены поле имени и кнопка Create Key](../images/deepgram/5.png)

6. Скопируйте ключ и вставьте в настройки PuriPuly.
   ![Новый API-ключ Deepgram, обведена кнопка копирования](../images/deepgram/6.png)

</details>

<details>
<summary><h3>ElevenLabs</h3></summary>

1. Перейдите на [ElevenLabs](https://elevenlabs.io) и нажмите **Sign up**.
   ![Главная страница ElevenLabs, обведена кнопка Sign up](../images/elevenlabs/1.png)

2. Нажмите **Continue**.
   ![Выбор платформы ElevenLabs, обведена кнопка Continue](../images/elevenlabs/2.png)

3. Введите имя, отметьте флажок и нажмите **Next**.
   ![Анкета ElevenLabs, обведены флажок подтверждения возраста и кнопка Next](../images/elevenlabs/3.png)

4. Нажимайте **Skip** на следующих экранах.
   ![Вопрос при регистрации в ElevenLabs, обведена кнопка Skip](../images/elevenlabs/4.png)

5. Если появится экран оплаты, нажмите **Skip**.
   ![Выбор тарифа ElevenLabs, обведена кнопка Skip](../images/elevenlabs/5.png)

6. Нажмите **Switch** в левом нижнем углу и переключитесь на **ElevenAPI**.
   ![Меню ElevenLabs внизу слева, обведены Switch и ElevenAPI](../images/elevenlabs/6.png)

7. Откройте **API keys** в левой панели и нажмите **Create Key** по центру.
   ![Страница API Keys в ElevenLabs, обведена кнопка Create Key](../images/elevenlabs/7.png)

8. Выдайте разрешение **Speech to Text** и нажмите **Create Key**.
   ![Права API-ключа ElevenLabs, обведены доступ к Speech to Text и кнопка Create Key](../images/elevenlabs/8.png)

9. Скопируйте API-ключ и вставьте его в PuriPuly.
   ![Новый API-ключ ElevenLabs и кнопка Copy to Clipboard](../images/elevenlabs/9.png)

</details>

</details>

<details>
<summary><h3>Qwen</h3></summary>

1. Откройте Alibaba Cloud Model Studio:
   - [Материковый Китай](https://bailian.console.aliyun.com/cn-beijing)
   - [Остальной мир](https://bailian.console.alibabacloud.com)

2. Войдите. Убедитесь, что выбран правильный регион (например, Пекин).
   ![Alibaba Cloud Model Studio, выделены регион China (Beijing) и кнопка Log In](../images/qwen/1.png)

3. Нажмите **значок шестерёнки** в правом верхнем углу.
   ![Alibaba Cloud Model Studio, обведён значок шестерёнки справа вверху](../images/qwen/2.png)

4. Создайте рабочее пространство → страница **API-KEY**.
   ![Страница Workspaces в Alibaba Cloud Model Studio, обведены Add Workspace и API Key](../images/qwen/3.png)

5. **Create API Key**.
   ![Страница API Key в Alibaba Cloud Model Studio, обведена кнопка Create API Key](../images/qwen/4.png)

6. Назначьте аккаунт и рабочее пространство → OK.
   ![Форма создания API-ключа Qwen, обведены аккаунт, рабочее пространство и кнопка OK](../images/qwen/5.png)

7. Скопируйте ключ.
   ![Список API-ключей Qwen, обведена кнопка копирования](../images/qwen/6.png)

</details>

<details>
<summary><h3>Soniox</h3></summary>

1. Войдите в [Soniox Console](https://console.soniox.com/).
   ![Главная страница Soniox, обведена кнопка Build with API](../images/soniox/1.png)

2. Введите название организации.
   ![Окно ввода названия организации в Soniox](../images/soniox/2.png)

3. Нажмите **Add Funds** для привязки оплаты.
   ![Панель консоли Soniox, обведена ссылка Add now для добавления способа оплаты](../images/soniox/3.png)

4. Soniox требует предоплаты. После пополнения перейдите в **API Keys**.
   ![Страница способа оплаты Soniox, обведены Add payment method и меню API Keys](../images/soniox/4.png)

5. Создайте новый API Key.
   ![Форма создания API-ключа Soniox](../images/soniox/5.png)

6. Скопируйте ключ и вставьте в настройки PuriPuly.
   ![Список API-ключей Soniox, обведена кнопка копирования](../images/soniox/6.png)

</details>


---

## Архитектура

См. [`docs/architecture.md`](../architecture.md).

---

## Признание

- Включён в бенчмарк [NL2Repo-Pro](https://arxiv.org/abs/2611.38050), развивающий NL2Repo-Bench (ICML 2026).

---

## Разработка

В ветке `dev` у приложения для Windows интерфейс на Flutter и ядро на Rust. Python используется для инструментов разработки и тестов производительности. См. [запуск из исходников](../verification.md#running-from-source), [управление через CLI](../cli.md) и [руководство для участников](../../.github/CONTRIBUTING.md).

---

## Участники

<a href="https://github.com/kapitalismho/PuriPuly-heart/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=kapitalismho/PuriPuly-heart&v=2" alt="Contributors" />
</a>

## Special Thanks

SUI\_32C, Nagikokoro, motoka96, \_Ykol魚, kascr\_, Just Monika V, FLUVIA, Han โชเล่ย์, EA\_PE, Ephedrine, ~ eri ~, fzcfweasdferttgg-png, Welcius, nunu299, 梅雨Shiro, xxxxxShiro, KOZ39, Cornerfish, morgan9e

---

## Лицензия

[AGPL-3.0-or-later](../../LICENSE)

Сторонние лицензии и уведомления: `src/puripuly_heart/data/THIRD_PARTY_NOTICES.txt`
