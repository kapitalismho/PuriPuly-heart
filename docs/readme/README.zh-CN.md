<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../images/hero-dark.png" />
    <img src="../images/hero-light.png" alt="PuriPuly" width="420" />
  </picture><br>
  <sub>VRChat 实时双向语音翻译工具</sub>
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
  🇨🇳 简体中文 ·
  <a href="README.ru.md">🇷🇺 Русский</a>
</h2>

---

## 演示

https://github.com/user-attachments/assets/c667f44d-b91d-42a9-b24a-e6a993b392d3

https://github.com/user-attachments/assets/74e46802-95b4-41e6-bed0-4405fd01c8d6

如果你想看更多通过 PuriPuly 与其他外国朋友实际交流的画面：
- [演示 1](https://www.youtube.com/watch?v=3p0CamYui0o)
- [演示 2](https://youtu.be/DoX36Y7J_lc?si=YjbeVTS8v3jGQB1w)
- [演示 3](https://www.youtube.com/watch?v=D0npvp68xNY)

---

<h2 align="center">Finally, talk like real friends.</h2>

<p align="center">
想安慰对方，<br>
却只说得出一句<code>你还好吗？</code><br>
——对吧。
</p>

<br>

<p align="center">
想传达的心意，<br>
靠"翻译器"是传不到的，你知道的。
</p>

<br>

<p align="center">
所以，我做了这个。
</p>

<br>

## Why PuriPuly?

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/performance/overall-dark.png" />
  <img src="../images/performance/overall-light.png" alt="每句平均错误惩罚，越低越好。PuriPuly 中可用的模型：GPT-6 Luna 0.19, DeepSeek V4.1 Flash 0.65, Gemma 4 26B A4B 0.76, Index-Translate 35B A3B 1.49, Gemma 4 E4B QAT Q4 2.24, Gemini 4 Live Translate 3.72。其他：Papago 4.56, DeepL 5.85, PLaMo 3 Translate 0.8B Q4 6.54, Hy-MT3 1.8B Q8 6.80, Google Translate 7.45。韩语译为英语、日语和简体中文，216 个多轮样本，Gemba MQM 评估。评估模型：Claude Opus 5.6 (high reasoning effort)。" />
</picture>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/performance/free-dark.png" />
  <img src="../images/performance/free-light.png" alt="免费选项的每句平均错误惩罚，越低越好。倍数以 PuriPuly 的 Index-Translate 为基准。PuriPuly：Index-Translate 35B A3B 1.49 (1.0×), Gemma 4 E4B QAT Q4 2.24 (1.5×), Gemini 4 Live Translate 3.72 (2.5×)。其他：VRCLS 4.63 (3.1×), DeepL 5.85 (3.9×), PLaMo 3 Translate 0.8B Q4 6.54 (4.4×), Hy-MT3 1.8B Q8 6.80 (4.5×), Google Translate 7.45 (5.0×)。韩语译为英语、日语和简体中文，216 个多轮样本，Gemba MQM 评估。评估模型：Claude Opus 5.6 (high reasoning effort)。" />
</picture>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/performance/natural-dark.png" />
  <img src="../images/performance/natural-light.png" alt="自然度评分为 5 分（满分 5 分）的译文比例，越高越好。PuriPuly 中可用的模型：GPT-6 Luna 59%, Gemma 4 26B A4B 58%, Index-Translate 35B A3B 36%, DeepSeek V4.1 Flash 28%, Gemma 4 E4B QAT Q4 24%, Gemini 4 Live Translate 8%。其他：DeepL 11%, PLaMo 3 Translate 0.8B Q4 8%, Google Translate 4%, Papago 3%, Hy-MT3 1.8B Q8 2%。韩语译为英语、日语和简体中文，216 个多轮样本。评估模型：Claude Opus 5.6 (high reasoning effort)。" />
</picture>
</p>

<sub>[评估方法与完整结果](https://github.com/kapitalismho/korean-llm-context-translation-benchmark)</sub>

### [📥 下载](https://github.com/kapitalismho/PuriPuly-heart/releases/latest)

## PuriPuly 是什么？

PuriPuly 是一款实时翻译你和对方语音的 Windows 双向语音翻译器。
我们追求通过 LLM 实现自然的翻译。
超越生硬的翻译，让真正的人与人之间的交流成为可能。
可用于 VRChat、Discord 等多种环境。

- **基于大语言模型的本地化**：俚语、口语，乃至敬语与平语，都能自然转换
- **记忆上下文**：结合语境，保持自然流畅的对话节奏
- **双向语音翻译**：同时翻译对方的语音，支持 VR 字幕浮层
- **照片翻译**：即时翻译在 VR 中拍摄的照片，每天免费提供
- **无需设置即可使用**：无需自己进行复杂设置，内置智能体就会提供最佳体验。
- **本地语音识别与翻译**：在自己的电脑上运行 Cohere、Qwen 语音识别和 Gemma 翻译。

## 常见问题

- **翻译质量如何？**
→ 人与人之间最深入的交流也能轻松顺畅地进行。此外，它大幅超越了传统的商业翻译服务。详情请参阅上方的翻译比较图表。

- **从说话到翻译完成需要多长时间？**
→ 在最佳环境下，延迟约为 1 秒左右。以对方说话结束的时刻为基准。

- **使用需要付费吗？**
→ 可以立刻免费使用。只靠免费选项，效果也已经足够好。付费模型同样非常便宜，1 美元可以用数千次。

- **语音识别速度慢**
→ 使用本地 ASR 时，若计算资源不足，处理时间可能会变长。此时建议切换为云端 STT 服务。

- **个人数据如何处理？**
→ **语音翻译时，您的语音和对话内容不会发送到 PuriPuly 服务器。** 所有源代码均在本仓库公开，您可以自行验证网络行为。  
  使用云端模型时，所需的音频或文本会直接发送给相应的服务商。[您与 Puri 的聊天以及您主动提交的支持报告](../../PRIVACY.md#6-puri-assistant-and-voluntary-support-reports)会经过 PuriPuly 服务器。

---

## 费用

### 每 1 美元可用次数

#### 推荐模型

| LLM \ ASR | 本地 ASR | 云免费档 | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Index-Translate 35B A3B** | 无限制 | 无限制 | 5,000 次 | 7,260 次 |
| **Gemma 4 26B A4B + 31B** | 44,230 次 | 44,230 次 | 4,490 次 | 6,240 次 |
| **DeepSeek V4.1 Flash (OpenRouter)** | 35,010 次 | 35,010 次 | 4,380 次 | 6,010 次 |
| **DeepSeek V4.1 Flash (官方 API)** | 22,050 次 | 22,050 次 | 4,080 次 | 5,460 次 |
| **GPT-6 Luna** | 15,730 次 | 15,730 次 | 3,790 次 | 4,970 次 |

#### 其他模型

| LLM \ ASR | 本地 ASR | 云免费档 | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Gemma 4 E4B & 26B (本地)** | 无限制 | 无限制 | 5,000 次 | 7,260 次 |
| **Qwen 3.8 Flash** | 16,740 次 | 16,740 次 | 3,850 次 | 5,060 次 |

### 每次发言成本

#### 推荐模型

| LLM \ ASR | 本地 ASR | 云免费档 | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Index-Translate 35B A3B** | 0 元 | 0 元 | ~0.001 元 | ~0.001 元 |
| **Gemma 4 26B A4B + 31B** | ~0.0002 元 | ~0.0002 元 | ~0.002 元 | ~0.0012 元 |
| **DeepSeek V4.1 Flash (OpenRouter)** | ~0.0002 元 | ~0.0002 元 | ~0.002 元 | ~0.0012 元 |
| **DeepSeek V4.1 Flash (官方 API)** | ~0.0003 元 | ~0.0003 元 | ~0.002 元 | ~0.0013 元 |
| **GPT-6 Luna** | ~0.0005 元 | ~0.0005 元 | ~0.002 元 | ~0.0014 元 |

#### 其他模型

| LLM \ ASR | 本地 ASR | 云免费档 | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Gemma 4 E4B & 26B (本地)** | 0 元 | 0 元 | ~0.001 元 | ~0.001 元 |
| **Qwen 3.8 Flash** | ~0.0004 元 | ~0.0004 元 | ~0.002 元 | ~0.0014 元 |

*   *(假设输入 400 token + 输出 12 token) × 每次发言平均 LLM 调用次数 1.2 次*
*   *每 1 美元可用次数以「每次发言成本」表中四舍五入前的计算值为准*
*   *所有费用与可用次数均为近似计算*
*   *缓存命中率（输入 token 中命中缓存的比例）假设为：DeepSeek V4.1 Flash 在 OpenRouter 上 65%、官方 API 50%，Gemma 4 为 50%，GPT-6 Luna 为 70%*
*   *GPT-6 Luna 按 OpenAI API 价格计算；通过 ChatGPT 连接时不产生 API 费用，而是使用 Codex 额度*
*   *Qwen API 计费以北京区域为准，假设无缓存折扣*
*   *资费标准截至：2026 年 12 月 30 日*
*   *1 美元 ≈ 7.2 元人民币*

### 免费额度

| 服务 | 免费额度 | 期限 | 备注 |
|--------|------------|------|------|
| **Deepgram** | $200 | 无限制 | 无需信用卡 |
| **ElevenLabs** | 10,000 点数 | 每月重置 | 无需信用卡 |
| **Gemini Transcribe Live 1** | 免费档 | 无限制 | 免费档下实际无限制 |
| **阿里云** | 每个模型 100 万 token | 90 天 | 新加坡区域为准 |
| **阿里云** | ¥300 | 1 年 | 面向中国境内学生 |

---

## 本地模型

PuriPuly 内置了以下本地模型，还可以连接 OpenAI 兼容 API。
GPU 推理支持 Vulkan，Radeon 和 Arc 显卡也能使用。兼容的 NVIDIA 显卡还可使用 CUDA。

**ASR**

| 模型 | 运行环境 | 量化 |
|---|---|---|
| Cohere Transcribe 2 Nano | CPU | Q8_0 |
| GigaAM-v4 e2e-RNN-T | CPU | Q8_0 |
| Fun-ASR-Nano-2512 | CPU | Q8_0 |
| Kanaria v1.0 (ja) | CPU | INT8 |
| Qwen3-ASR 1.7B | GPU | Q6_K |
| Cohere Transcribe 2 2B | GPU | Q6_K |
| OpenAI 兼容 API | — | — |

**LLM**

| 模型 | 运行环境 | 量化 |
|---|---|---|
| Gemma 4 E4B IT QAT | CPU / GPU | UD Q4_K_XL |
| Gemma 4 26B A4B IT QAT | 仅 GPU | UD Q4_K_XL |
| OpenAI 兼容 API | — | — |

---

# 想知道的事，问问内置智能体 Puri 吧！

## 使用方法

1. 从[下载页面](https://github.com/kapitalismho/PuriPuly-heart/releases/latest)下载最新版本
2. 安装 PuriPuly
3. 点击 **TALK** 按钮
4. 点击 **TRANS**。新安装默认使用无需 API 密钥的 Index-Translate 35B。如果响应缓慢或服务不可用，应用可以在不更改设置的情况下使用 9B 翻译。如有提示，请按指引完成设置。
5. 点击 **CAPTIONS** 按钮开启 VR 字幕
6. （可选）点击 **LISTEN** 按钮开启对方语音翻译

   > 对方语音翻译功能正常工作需要噪音较少的环境。若在 VRChat 中使用，请通过 Earmuff 功能控制环境。

7. 在 VRChat 中启用 OSC：Action menu → Settings → OSC → Enable

双向控制设置和稳定的参数 ABI 请参阅 [VRChat OSC 控制](../vrchat-osc.md)。

---

### 中国大陆用户指南

如果您所在地区无法访问 Soniox / Gemini / Deepgram，请使用以下组合。

- STT：**Qwen Audio**
- LLM：**DeepSeek V4.1 Flash**

   > 可以通过 QQ 认证，而不是 Discord。

---

### 使用您自己的 API 密钥

请根据您要使用的服务，参考对应指南操作。

翻译用 LLM 建议通过 OpenRouter 使用 Gemma 4 模型。

如果方便的话，既然要设置，何不顺便把 ASR 也一起配置好呢？
PuriPuly 与云端 ASR 结合时能提供最佳体验。
而且通过云免费档选项可以免费使用。

云端 ASR 建议先从 **Gemini Transcribe Live 1** 开始。

<details>
<summary><h3>OpenRouter</h3></summary>

1. 打开**设置 > 翻译**，按下方截图所示设置红色圆圈内的选项。
   ![PuriPuly 设置界面，翻译模型 Gemma 4 26B + 31B 的连接方式为 OpenRouter](../images/openrouter/0.png)

2. 向下滚动，在**API密钥**中打开 **OpenRouter**，然后点击红色圆圈内的按钮。
   ![PuriPuly 的 OpenRouter API 密钥界面，圈出 Authenticate with OpenRouter 按钮](../images/openrouter/1.png)

3. 在 OpenRouter 中登录。
   ![OpenRouter 账号注册界面](../images/openrouter/2.png)

4. 点击红色圆圈内的按钮以退出付款窗口。
   ![OpenRouter 充值金额界面，圈出跳过付款的 Maybe later 链接](../images/openrouter/3.png)

5. 点击 **Authorize** 按钮。
   ![OpenRouter 授权请求界面，圈出 Authorize 按钮](../images/openrouter/4.png)

6. 按需充值预付金。
   ![OpenRouter 余额页面，圈出 Add Credits 按钮](../images/openrouter/5.png)

<details>
<summary><h3>点击 Authorize 后仍未完成认证</h3></summary>

可以按下方步骤创建 API 密钥，并粘贴到**设置 > 翻译 > API密钥 > OpenRouter**，以跳过浏览器授权。粘贴后会立即保存并验证，无需再次点击认证按钮。

网络、代理、TLS 证书或服务错误并不代表密钥无效。应用会区分故障类型，并自动记录不含密钥或授权码的安全诊断信息。支持 SOCKS5 代理，Windows 原生版会保留显式配置的 CA 证书设置。应用不会关闭证书验证，也不会在代理不可用时自动绕过代理。

6. 点击右上角账户后，进入左侧的 API Keys 标签，再点击中央的 Create 按钮。
   ![OpenRouter API Keys 页面，圈出账号菜单、API Keys 标签和 Create 按钮](../images/openrouter/6.png)

7. 点击 Create 按钮。
   ![OpenRouter API 密钥创建窗口，圈出 Create 按钮](../images/openrouter/7.png)

8. 点击按钮复制 API 密钥，然后粘贴到**设置 > 翻译 > API密钥 > OpenRouter**。
   ![新建的 OpenRouter API 密钥，圈出复制按钮](../images/openrouter/8.png)

</details>

</details>

<details>
<summary><h3>DeepSeek</h3></summary>

1. 打开**设置 > 翻译**，按下方截图所示设置红色圆圈内的选项。
   ![PuriPuly 设置界面，翻译模型 DeepSeek V4.1 Flash 的连接方式为 DeepSeek API](../images/deepseek/0.png)

2. 访问 [DeepSeek 官网](https://www.deepseek.com/en/) 并点击 **Access API** 按钮。
   ![DeepSeek 官网，圈出 Access API 按钮](../images/deepseek/1.png)

3. 在主页登录。
   ![DeepSeek Platform 登录界面](../images/deepseek/2.png)

4. 切换到 API Keys 标签后，点击 **Create new API Keys**。
   ![DeepSeek API keys 页面，圈出 Create new API key 按钮](../images/deepseek/3.png)

5. 点击按钮复制 API 密钥后，粘贴到**设置 > 翻译 > API密钥 > DeepSeek**。
   ![新建的 DeepSeek API 密钥，圈出 Copy 按钮](../images/deepseek/4.png)

6. 切换到 Top Up 标签，按需充值预付金。
   ![DeepSeek Top up 页面，显示充值金额和付款方式](../images/deepseek/5.png)

</details>

<details>
<summary><h3>Cloud Free Tier ASR (Gemini, Deepgram, ElevenLabs)</h3></summary>

1. 打开**设置 > 翻译**，按下方截图所示设置两项 ASR 选项。
   ![PuriPuly 设置界面，自己和对方的语音识别均设为 Auto Select（Cloud Free Tier）](../images/ASR_freetier/1.png)

2. （可选）打开**API密钥**，点击上方的**自动选择（云免费档）**，选择您希望使用的 ASR 提供商。
   ![PuriPuly 的 Cloud Free Tier 语音识别选择界面：ElevenLabs Scribe、Gemini Transcribe Live 1、Deepgram](../images/ASR_freetier/2.png)

3. 参考下方指南申请 API 密钥后，粘贴到**API密钥**中。

<details>
<summary><h3>Gemini</h3></summary>

1. 访问 [Google AI Studio](https://aistudio.google.com/apikey) 并点击 **Get API key** 按钮。
   ![Google AI Studio API Keys 页面，圈出 Create API key 按钮](../images/gemini/1.png)

2. 创建一个新项目。
   ![Google AI Studio 密钥创建窗口，圈出项目列表中的 Create project](../images/gemini/2.png)

3. 随意起一个名字。
   ![Google AI Studio 新建项目窗口，圈出名称输入框和 Create project 按钮](../images/gemini/3.png)

4. 选择创建好的项目并点击 **Create key**。
   ![已选择项目的 Google AI Studio 密钥创建窗口，圈出 Create key 按钮](../images/gemini/4.png)

5. 点击圆圈标记的地方。
   ![Google AI Studio API 密钥列表，圈出新建的 Gemini API 密钥](../images/gemini/5.png)

6. 点击圆圈标记的地方并复制密钥。
   ![Gemini API 密钥详情窗口，圈出复制按钮](../images/gemini/6.png)

<details>
<summary><h3>Gemini 付费订阅用户</h3></summary>

7. 前往 [Google Developer Program](https://developers.google.com/program/my-benefits) 并加入该计划。
   ![Google Developer Program 权益页面，圈出 Join the program 按钮](../images/gemini/8.png)

8. 选择付费方案项目。
   ![Google Developer Program 权益列表，圈出每月 Gen AI & Cloud 赠金的结算账号选项](../images/gemini/9.png)

</details>

</details>

<details>
<summary><h3>Deepgram</h3></summary>

1. 访问并登录 [Deepgram Console](https://console.deepgram.com/)。
   ![Deepgram 官网，圈出 Sign Up Free 按钮](../images/deepgram/1.png)

2. 当出现欢迎信息或调查问卷时，请点击 **Skip** 跳过。
   ![Deepgram 注册问卷界面，圈出 Skip 按钮](../images/deepgram/2.png)

3. 在服务选择界面中，选择 **STT (Speech-to-Text)**。
   ![Deepgram 服务选择界面，圈出 Speech to Text](../images/deepgram/3.png)

4. 在 API Keys 菜单中，点击 **Create a New API Key**。
   ![Deepgram 控制台，圈出 Free API Key 按钮](../images/deepgram/4.png)

5. 输入密钥名称（例如：`puripuly`）并生成。
   ![Deepgram API 密钥创建窗口，圈出名称输入框和 Create Key 按钮](../images/deepgram/5.png)

6. 复制生成的密钥并粘贴到 PuriPuly 设置中。
   ![新建的 Deepgram API 密钥，圈出复制按钮](../images/deepgram/6.png)

</details>

<details>
<summary><h3>ElevenLabs</h3></summary>

1. 访问 [ElevenLabs](https://elevenlabs.io) 并点击 **Sign up** 按钮。
   ![ElevenLabs 官网，圈出 Sign up 按钮](../images/elevenlabs/1.png)

2. 点击 **Continue** 按钮。
   ![ElevenLabs 平台选择界面，圈出 Continue 按钮](../images/elevenlabs/2.png)

3. 填写姓名并勾选复选框，然后点击 **Next** 按钮。
   ![ElevenLabs 注册信息界面，圈出年龄确认复选框和 Next 按钮](../images/elevenlabs/3.png)

4. 连续点击 **Skip** 按钮跳过。
   ![ElevenLabs 注册提问界面，圈出 Skip 按钮](../images/elevenlabs/4.png)

5. 如果出现付款页面，点击 **Skip** 按钮。
   ![ElevenLabs 套餐选择界面，圈出 Skip 按钮](../images/elevenlabs/5.png)

6. 点击左下角的 **Switch** 按钮，切换为 **ElevenAPI**。
   ![ElevenLabs 左下角菜单，圈出 Switch 按钮和 ElevenAPI](../images/elevenlabs/6.png)

7. 在左侧标签中点击 **API keys**，再点击中央的 **Create Key**。
   ![ElevenLabs API Keys 页面，圈出 Create Key 按钮](../images/elevenlabs/7.png)

8. 勾选 **Speech to Text** 权限后，点击 **Create Key** 按钮。
   ![ElevenLabs API 密钥权限设置，圈出 Speech to Text 权限和 Create Key 按钮](../images/elevenlabs/8.png)

9. 复制 API 密钥并粘贴到 PuriPuly 中。
   ![新建的 ElevenLabs API 密钥和 Copy to Clipboard 按钮](../images/elevenlabs/9.png)

</details>

</details>

<details>
<summary><h3>Qwen</h3></summary>

1. 根据您所在的地区，选择合适的链接访问阿里云百炼平台：
   - [中国大陆](https://bailian.console.aliyun.com/cn-beijing)
   - [中国大陆以外的地区](https://bailian.console.alibabacloud.com)

2. 在访问的地址中登录。请准确选择您希望申请 API 密钥的区域（Region）。（例如：Beijing）
   ![阿里云百炼（Model Studio）首页，标出 China (Beijing) 地域和 Log In 按钮](../images/qwen/1.png)

3. 点击右上角的 **齿轮图标**。
   ![阿里云百炼（Model Studio），圈出右上角的齿轮图标](../images/qwen/2.png)

4. 创建一个工作空间（Workspace），然后进入 **API-KEY** 页面。
   ![阿里云百炼（Model Studio）业务空间页面，圈出 Add Workspace 按钮和 API Key 菜单](../images/qwen/3.png)

5. 点击 **Create API Key**。
   ![阿里云百炼（Model Studio）API Key 页面，圈出 Create API Key 按钮](../images/qwen/4.png)

6. 分配账号和工作空间，然后点击 OK 按钮。
   ![Qwen API 密钥创建窗口，圈出账号、业务空间和 OK 按钮](../images/qwen/5.png)

7. 点击圆圈标记的地方以复制密钥。
   ![Qwen API 密钥列表，圈出复制按钮](../images/qwen/6.png)

</details>

<details>
<summary><h3>Soniox</h3></summary>

1. 登录 [Soniox Console](https://console.soniox.com/)。
   ![Soniox 官网，圈出 Build with API 按钮](../images/soniox/1.png)

2. 随意填写一个组织名称。
   ![Soniox 组织名称输入窗口](../images/soniox/2.png)

3. 点击 **Add Funds** 按钮以绑定支付方式。
   ![Soniox 控制台概览，圈出添加付款方式的 Add now 链接](../images/soniox/3.png)

4. Soniox 需要预先充值余额。充值完成后，请前往 **API Keys** 菜单。
   ![Soniox 付款方式页面，圈出 Add payment method 按钮和 API Keys 菜单](../images/soniox/4.png)

5. 创建一个新的 API Key。
   ![Soniox API 密钥创建窗口](../images/soniox/5.png)

6. 复制生成的密钥并粘贴到 PuriPuly 设置中。
   ![Soniox API 密钥列表，圈出复制按钮](../images/soniox/6.png)

</details>


---

## 架构

参见 [`docs/architecture.md`](../architecture.md)。

---

## 收录

- 收录于 NL2Repo-Bench（ICML 2026）的后续基准 [NL2Repo-Pro](https://arxiv.org/abs/2611.38050)。

---

## 开发

`dev` 分支的 Windows 应用采用 Flutter 界面和 Rust 核心。Python 用于开发工具和基准测试。请参阅[从源码运行](../verification.md#running-from-source)、[命令行操作](../cli.md)和[贡献指南](../../.github/CONTRIBUTING.md)。

---

## 贡献者

<a href="https://github.com/kapitalismho/PuriPuly-heart/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=kapitalismho/PuriPuly-heart&v=2" alt="Contributors" />
</a>

## Special Thanks

SUI\_32C, Nagikokoro, motoka96, \_Ykol魚, kascr\_, Just Monika V, FLUVIA, Han โชเล่ย์, EA\_PE, Ephedrine, ~ eri ~, fzcfweasdferttgg-png, Welcius, nunu299, 梅雨Shiro, xxxxxShiro, KOZ39, Cornerfish, morgan9e

---

## 许可证

[AGPL-3.0-or-later](../../LICENSE)

第三方许可证与声明：`src/puripuly_heart/data/THIRD_PARTY_NOTICES.txt`
