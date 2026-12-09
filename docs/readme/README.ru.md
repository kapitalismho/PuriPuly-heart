<p align="center">
  <img src="../../src/puripuly_heart/data/icons/icon.png" alt="PuriPuly — двусторонний голосовой переводчик для VRChat в реальном времени" width="128" />
</p>

<h1 align="center">PuriPuly<br>
  <sub>двусторонний голосовой переводчик для VRChat в реальном времени</sub>
</h1>

<p align="center">
  <img src="https://img.shields.io/badge/version-2.14.0-blue" alt="Version" />
  <img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-blue" alt="License: AGPL-3.0-or-later" />
  <img src="https://img.shields.io/badge/python-3.14-yellow" alt="Python" />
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

## Finally, talk like real friends.

Бывало же.
Хочешь поддержать друга,
а получается только: «Ты в порядке?»

Ты и сам знаешь, что «переводчик»
не способен передать то, что на сердце.

Поэтому я создал такой, который может.

## Что такое PuriPuly?

PuriPuly — двусторонний голосовой переводчик для Windows: переводит в реальном времени вашу речь и речь собеседника.
Мы стремимся к естественному переводу с помощью LLM.
За рамками сухого перевода — к настоящему общению между людьми.
Работает во многих средах, включая VRChat и Discord.

- **Перевод на основе LLM** — сленг, разговорная речь, твои и ваши — всё звучит естественно.
- **Память контекста** — перевод помнит, о чём вы говорили раньше, и не теряет нить беседы.
- **Голосовой перевод в обе стороны** — переводит и вашу речь, и речь собеседника. Есть субтитры в VR.
- **Перевод фото** — мгновенно переводит фотографии, снятые в VR, бесплатно каждый день.
- **Без настройки** — Не нужно самому делать сложные настройки: встроенный агент предоставит лучший опыт.
- **Локальное распознавание и перевод** — запускайте распознавание Cohere и Qwen и перевод Gemma на своём компьютере.

## Вопросы и ответы

- **Насколько хорошее качество перевода?**
→ Можно без труда вести самые глубокие разговоры, на какие только способны люди. К тому же он с большим отрывом опережает традиционные коммерческие сервисы перевода. Подробности — в разделе «Сравнение перевода» ниже.

- **Сколько времени от фразы до перевода?**
→ В оптимальных условиях задержка составляет около 1 секунды с момента, когда собеседник закончил говорить.

- **Это стоит денег?**
→ Можно сразу пользоваться бесплатно. Одних бесплатных вариантов уже хватает для хорошего качества. Платные модели тоже очень дёшевы: тысячи использований за $1.

- **Распознавание речи работает медленно**
→ При использовании локального ASR нехватка вычислительных ресурсов может замедлить обработку. В таком случае рекомендуем переключиться на облачный сервис STT.

- **Как обрабатываются личные данные?**
→ Голос и текст разговоров не отправляются на серверы PuriPuly. Кроме того, весь исходный код открыт в этом репозитории, поэтому вы можете напрямую проверить сетевую активность программы.

### [📥 Скачать](https://github.com/kapitalismho/PuriPuly-heart/releases/latest)

---

## Сравнение перевода

![Средний штраф за предложение. С корейского на английский / японский / китайский (упрощённый), 216 многоходовых примеров, оценка Gemba MQM; чем ниже, тем лучше. Коралловые столбцы — модели, доступные в PuriPuly: GPT-6 Luna (0.189), DeepSeek V4.1 Flash (0.452), Gemma 4 26B A4B (0.639), Index-Translate 35B A3B (1.090), Gemma 4 E4B QAT Q4 (1.927). Серые столбцы — внешние решения для сравнения: Qwen 3.8 Live Translate (1.168), Papago (2.784), Gemini 3.5 Live Translate (2.969), Soniox Translate (3.501), DeepL (3.938), Google Translate (4.477). Для Qwen 3.8, Gemini 3.5 и Soniox отобраны только результаты с долей ошибочных символов (CER) не выше 5%. Модель-оценщик: GPT-6 Astra (high reasoning effort).](../images/performance/1.png)

![Средний штраф за предложение для бесплатных вариантов. Перевод с корейского на английский, японский и упрощённый китайский. 216 многоходовых примеров, оценка Gemba MQM. Чем ниже, тем лучше. У каждого столбца указаны балл и кратность относительно PuriPuly. Index-Translate 35B A3B в PuriPuly: 1.103 (1.0×), VRCLS: 2.694 (2.4×), Gemini 3.5 Live Translate в KiKitan: 2.969 (2.7×), PLaMo 3 Translate 0.8B Q4 в VRCS: 3.932 (3.6×), DeepL в VRCT: 3.974 (3.6×), Google Translate в KiKitan и VRCT: 4.503 (4.1×), Hy-MT2 1.8B Q4 в OVR Overlay Translator: 5.048 (4.6×). Для Gemini 3.5 Live Translate выбраны только результаты с долей ошибочных символов (CER) не выше 5%. Модель-оценщик GPT-6 Astra с высоким уровнем рассуждения.](../images/performance/2.png)

- Коралловые столбцы показывают конфигурации PuriPuly на момент тестирования.
- Для эксперимента использован фреймворк Microsoft Gemba MQM.
- Тесты шли в диалоговом формате — ближе к реальному разговору.
- Полные результаты — [здесь](https://github.com/kapitalismho/korean-llm-context-translation-benchmark).

## Стоимость

### Переводов за доллар

#### Рекомендуемые модели

| LLM \ ASR | Локальный ASR | Клауд фри тир | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Index-Translate 35B A3B** | Без ограничений | Без ограничений | 5 000 | 7 260 |
| **Gemma 4 26B A4B + 31B** | 13 940 | 13 940 | 3 680 | 4 770 |
| **DeepSeek V4.1 Flash** | 16 800 | 16 800 | 3 860 | 5 070 |
| **GPT-6 Luna** | 8 680 | 8 680 | 3 170 | 3 950 |

#### Другие модели

| LLM \ ASR | Локальный ASR | Клауд фри тир | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Gemma 4 E4B & 26B (локальный)** | Без ограничений | Без ограничений | 5 000 | 7 260 |
| **Qwen 3.8 Flash** | 7 460 | 7 460 | 2 990 | 3 680 |

### Цена одной фразы

#### Рекомендуемые модели

| LLM \ ASR | Локальный ASR | Клауд фри тир | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Index-Translate 35B A3B** | $0 | $0 | ~$0,0002 | ~$0,00014 |
| **Gemma 4 26B A4B + 31B** | ~$0,00007 | ~$0,00007 | ~$0,0003 | ~$0,00021 |
| **DeepSeek V4.1 Flash** | ~$0,00006 | ~$0,00006 | ~$0,0003 | ~$0,00020 |
| **GPT-6 Luna** | ~$0,00012 | ~$0,00012 | ~$0,0003 | ~$0,00025 |

#### Другие модели

| LLM \ ASR | Локальный ASR | Клауд фри тир | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Gemma 4 E4B & 26B (локальный)** | $0 | $0 | ~$0,0002 | ~$0,00014 |
| **Qwen 3.8 Flash** | ~$0,0001 | ~$0,0001 | ~$0,0003 | ~$0,00027 |

*   *Расчёт: (900 входных + 12 выходных токенов) × 1,2 вызова LLM на фразу.*
*   *Переводов за доллар — по неокруглённым значениям.*
*   *Все цены приблизительны.*
*   *DeepSeek V4.1 Flash — с учётом 70% попаданий в кэш.*
*   *GPT-6 Luna — по тарифам OpenAI API, без скидки за кэш. При подключении через ChatGPT вместо оплаты API расходуются лимиты Codex.*
*   *Qwen — по тарифам региона Пекин.*
*   *Цены на 17 октября 2026 г.*

### Бесплатные кредиты

| Сервис | Бесплатный кредит | Срок | Примечание |
|--------|------------|------|------|
| **Deepgram** | $200 | Без ограничений | Карта не нужна |
| **ElevenLabs** | 10 000 кредитов | Сброс каждый месяц | Карта не нужна |
| **Gemini 3.5 Transcribe** | Бесплатный тариф | Без ограничений | На бесплатном тарифе фактически без ограничений |
| **Alibaba Cloud** | 1 млн токенов на модель | 90 дней | Регион Сингапур |
| **Alibaba Cloud** | ¥300 | 1 год | Студенты в Китае |

---

## Локальные модели

В PuriPuly встроены следующие локальные модели. Также можно подключать API, совместимые с OpenAI.
GPU-инференс работает на Vulkan. Подходит для любого производителя — хоть Radeon, хоть Arc.

**ASR**

| Модель | Среда выполнения | Квантование |
|---|---|---|
| Cohere Transcribe 2 Nano | CPU | Q8_0 |
| GigaAM-v4 e2e-RNN-T | CPU | Q8_0 |
| Fun-ASR-Nano-2512 | CPU | Q8_0 |
| Parakeet TDT-CTC 0.6B (ja) | CPU | INT8 |
| Qwen3-ASR 1.7B | GPU | Q6_K |
| Cohere Transcribe 2 2B | GPU | Q6_K |
| OpenAI-совместимый API | — | — |

Автовыбор CPU включён по умолчанию и поддерживает 15 исходных языков. Nano используется для арабского, немецкого, греческого, английского, испанского, французского, итальянского, корейского, нидерландского, польского, португальского и вьетнамского; Parakeet — для японского, Fun-ASR-Nano — для китайского (путунхуа), GigaAM — для русского. Модель выбирается по заданному исходному языку, а не по автоматическому определению речи. Для остальных языков выводится ошибка без автоматического перехода на GPU или облако.

Сохранённый выбор Granite или Fun-ASR-MLT заменяется автовыбором CPU в соответствующем канале; уже скачанные файлы моделей сохраняются. Qwen остаётся моделью GPU по умолчанию, а Cohere 2B доступна отдельно. Оба канала могут использовать одну модель GPU, но разные модели одновременно не запускаются. Перед переключением остановите каналы, использующие текущую модель.

**LLM**

| Модель | Среда выполнения | Квантование |
|---|---|---|
| Gemma 4 E4B IT QAT | CPU / GPU | UD Q4_K_XL |
| Gemma 4 26B A4B IT QAT | Только GPU (Vulkan) | UD Q4_K_XL |
| OpenAI-совместимый API | — | — |

---

# Спросите встроенного агента Puri обо всём, что хотите узнать!

## Использование

1. Скачайте последнюю версию со [страницы загрузки](https://github.com/kapitalismho/PuriPuly-heart/releases/latest).
2. Установите PuriPuly.
3. Нажмите кнопку **TALK**.
4. Нажмите **TRANS**. При новой установке используется Index без API-ключа; при необходимости пройдите предложенную авторизацию или настройку.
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

Для облачного ASR рекомендуем начать с **Gemini 3.5 Transcribe**.

<details>
<summary><h3>OpenRouter</h3></summary>

1. Установите параметры, обведённые красным, как на скриншоте.
   ![step0](../images/openrouter/0.png)

2. В приложении нажмите кнопку, обведённую красным.
   ![step1](../images/openrouter/1.png)

3. Войдите в OpenRouter.
   ![step2](../images/openrouter/2.png)

4. Нажмите обведённую кнопку, чтобы выйти из экрана оплаты.
   ![step3](../images/openrouter/3.png)

5. Нажмите **Authorize**.
   ![step4](../images/openrouter/4.png)

6. Пополните баланс на нужную сумму.
   ![step5](../images/openrouter/5.png)

<details>
<summary><h3>Если кнопка Authorize не сработала</h3></summary>

Можно обойти авторизацию в браузере: создайте API-ключ по инструкции ниже и вставьте его в поле OpenRouter API Key. Нажмите вне поля для сохранения и проверки; повторно нажимать кнопку авторизации не нужно.

Ошибки сети, прокси, TLS-сертификата или сервиса не означают, что ключ недействителен. Приложение различает эти сбои и автоматически записывает безопасные диагностические данные без ключа и кода авторизации. Поддерживаются SOCKS5-прокси; нативная версия Windows сохраняет явно заданные настройки сертификатов CA. Проверка сертификатов остаётся включённой, а недоступный прокси не обходится автоматически.

6. Нажмите на аккаунт в правом верхнем углу → вкладка API Keys → кнопка Create.
   ![step6](../images/openrouter/6.png)

7. Нажмите Create.
   ![step7](../images/openrouter/7.png)

8. Скопируйте API-ключ и вставьте его на вкладку API переводчика.
   ![step8](../images/openrouter/8.png)

</details>

</details>

<details>
<summary><h3>DeepSeek</h3></summary>

1. Установите параметры, обведённые красным, как на скриншоте.
   ![step0](../images/deepseek/0.png)

2. Перейдите на [официальный сайт DeepSeek](https://www.deepseek.com/en/) и нажмите **Access API**.
   ![step1](../images/deepseek/1.png)

3. Войдите на сайт.
   ![step2](../images/deepseek/2.png)

4. Перейдите на вкладку API Keys → **Create new API Keys**.
   ![step3](../images/deepseek/3.png)

5. Скопируйте API-ключ и вставьте его на вкладку API переводчика.
   ![step4](../images/deepseek/4.png)

6. Перейдите на вкладку Top Up и пополните баланс.
   ![step5](../images/deepseek/5.png)

</details>

<details>
<summary><h3>Cloud Free Tier ASR (Gemini, Deepgram, ElevenLabs)</h3></summary>

1. Установите оба параметра ASR так, как показано на скриншоте.
   ![step1](../images/ASR_freetier/1.png)

2. *(Необязательно)* Выберите провайдеров ASR, которых хотите использовать.
   ![step2](../images/ASR_freetier/2.png)

3. Получите API-ключи по инструкциям ниже и введите их в поля для API-ключей.

<details>
<summary><h3>Gemini</h3></summary>

1. Перейдите в [Google AI Studio](https://aistudio.google.com/apikey) → **Get API key**.
   ![step1](../images/gemini/1.png)

2. Создайте новый проект.
   ![step2](../images/gemini/2.png)

3. Введите любое имя.
   ![step3](../images/gemini/3.png)

4. Выберите проект → **Create key**.
   ![step4](../images/gemini/4.png)

5. Нажмите на обведённую область.
   ![step5](../images/gemini/5.png)

6. Скопируйте ключ.
   ![step6](../images/gemini/6.png)

<details>
<summary><h3>Для платных подписчиков Gemini</h3></summary>

7. Перейдите в [Google Developer Program](https://developers.google.com/program/my-benefits) и присоединитесь.
   ![step8](../images/gemini/8.png)

8. Выберите проект с платным тарифом.
   ![step9](../images/gemini/9.png)

</details>

</details>

<details>
<summary><h3>Deepgram</h3></summary>

1. Войдите в [Deepgram Console](https://console.deepgram.com/).
   ![step1](../images/deepgram/1.png)

2. Если видите приветствие — нажмите **Skip**.
   ![step2](../images/deepgram/2.png)

3. Выберите **STT (Speech-to-Text)**.
   ![step3](../images/deepgram/3.png)

4. В меню API Keys нажмите **Create a New API Key**.
   ![step4](../images/deepgram/4.png)

5. Введите имя ключа (например, `puripuly`) и создайте.
   ![step5](../images/deepgram/5.png)

6. Скопируйте ключ и вставьте в настройки PuriPuly.
   ![step6](../images/deepgram/6.png)

</details>

<details>
<summary><h3>ElevenLabs</h3></summary>

1. Перейдите на [ElevenLabs](https://elevenlabs.io) и нажмите **Sign up**.
   ![step1](../images/elevenlabs/1.png)

2. Нажмите **Continue**.
   ![step2](../images/elevenlabs/2.png)

3. Введите имя, отметьте флажок и нажмите **Next**.
   ![step3](../images/elevenlabs/3.png)

4. Нажимайте **Skip** на следующих экранах.
   ![step4](../images/elevenlabs/4.png)

5. Если появится экран оплаты, нажмите **Skip**.
   ![step5](../images/elevenlabs/5.png)

6. Нажмите **Switch** в левом нижнем углу и переключитесь на **ElevenAPI**.
   ![step6](../images/elevenlabs/6.png)

7. Откройте **API keys** в левой панели и нажмите **Create Key** по центру.
   ![step7](../images/elevenlabs/7.png)

8. Выдайте разрешение **Speech to Text** и нажмите **Create Key**.
   ![step8](../images/elevenlabs/8.png)

9. Скопируйте API-ключ и вставьте его в PuriPuly.
   ![step9](../images/elevenlabs/9.png)

</details>

</details>

<details>
<summary><h3>Qwen</h3></summary>

1. Откройте Alibaba Cloud Model Studio:
   - [Материковый Китай](https://bailian.console.aliyun.com/cn-beijing)
   - [Остальной мир](https://bailian.console.alibabacloud.com)

2. Войдите. Убедитесь, что выбран правильный регион (например, Пекин).
   ![step2](../images/qwen/1.png)

3. Нажмите **значок шестерёнки** в правом верхнем углу.
   ![step3](../images/qwen/2.png)

4. Создайте рабочее пространство → страница **API-KEY**.
   ![step4](../images/qwen/3.png)

5. **Create API Key**.
   ![step5](../images/qwen/4.png)

6. Назначьте аккаунт и рабочее пространство → OK.
   ![step6](../images/qwen/5.png)

7. Скопируйте ключ.
   ![step7](../images/qwen/6.png)

</details>

<details>
<summary><h3>Soniox</h3></summary>

1. Войдите в [Soniox Console](https://console.soniox.com/).
   ![step1](../images/soniox/1.png)

2. Введите название организации.
   ![step2](../images/soniox/2.png)

3. Нажмите **Add Funds** для привязки оплаты.
   ![step3](../images/soniox/3.png)

4. Soniox требует предоплаты. После пополнения перейдите в **API Keys**.
   ![step4](../images/soniox/4.png)

5. Создайте новый API Key.
   ![step5](../images/soniox/5.png)

6. Скопируйте ключ и вставьте в настройки PuriPuly.
   ![step6](../images/soniox/6.png)

</details>


---

## Архитектура

См. [`docs/architecture.md`](../architecture.md).

---

## Разработка

Для разработки нужны Windows x64 и обычная сборка CPython **3.14.10** с GIL. Сначала установите Python. Версию [uv](https://docs.astral.sh/uv/) возьмите из `UV_VERSION` в [конфигурации CI](../../.github/workflows/pr-ci.yml). Выполняйте команды из корня репозитория.

### Установка

```powershell
uv sync --locked --extra dev --python 3.14.10
```

### GUI

Перед первым запуском GUI из исходников [соберите клиент для разработки под Windows](../verification.md#shared-entrypoints-and-evidence): в стандартном клиенте Flet нет элементов прокрутки этого приложения. После сборки при изменениях только в коде Python достаточно перезапустить приложение командой ниже.

```powershell
uv run python -m puripuly_heart.main run-gui
```

### CLI

CLI позволяет запускать приложение без GUI и управлять уже работающим приложением. Команды описаны в [руководстве по CLI](../cli.md).

```powershell
uv run python -m puripuly_heart.main cli --help
```

### Проверка

```powershell
uv run --locked black --check .
uv run --locked ruff check .
uv run --locked python scripts/ci/check_test_selection.py
```

---

## Участники

<a href="https://github.com/kapitalismho/PuriPuly-heart/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=kapitalismho/PuriPuly-heart" alt="Contributors" />
</a>

## Special Thanks

SUI\_32C, Nagikokoro, motoka96, \_Ykol魚, kascr\_, Just Monika V, FLUVIA, Han โชเล่ย์, EA\_PE, Ephedrine, ~ eri ~, fzcfweasdferttgg-png, Welcius, nunu299, 梅雨Shiro, xxxxxShiro, KOZ39

---

## Лицензия

[AGPL-3.0-or-later](../../LICENSE)

Сторонние лицензии и уведомления: `src/puripuly_heart/data/THIRD_PARTY_NOTICES.txt`
