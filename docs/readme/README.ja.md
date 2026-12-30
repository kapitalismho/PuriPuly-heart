<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../images/hero-dark.png" />
    <img src="../images/hero-light.png" alt="PuriPuly" width="420" />
  </picture><br>
  <sub>VRChat向けリアルタイム双方向音声翻訳ツール</sub>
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
  🇯🇵 日本語 ·
  <a href="README.zh-CN.md">🇨🇳 简体中文</a> ·
  <a href="README.ru.md">🇷🇺 Русский</a>
</h2>

---

## デモ

https://github.com/user-attachments/assets/c667f44d-b91d-42a9-b24a-e6a993b392d3

https://github.com/user-attachments/assets/74e46802-95b4-41e6-bed0-4405fd01c8d6

PuriPulyを通じて他の外国人の友達と実際に交流している様子をもっと見たい方は：
- [デモ 1](https://www.youtube.com/watch?v=3p0CamYui0o)
- [デモ 2](https://youtu.be/DoX36Y7J_lc?si=YjbeVTS8v3jGQB1w)
- [デモ 3](https://www.youtube.com/watch?v=D0npvp68xNY)

---

<h2 align="center">Finally, talk like real friends.</h2>

<p align="center">
慰めたかったのに、<br>
<code>大丈夫？</code>としか声がかけられなかったこと、ありますよね。
</p>

<br>

<p align="center">
伝えたい気持ちが、<br>
ただの「翻訳機」じゃ届かないこと、わかってますよね。
</p>

<br>

<p align="center">
だから、作ったんです。
</p>

<br>

## Why PuriPuly?

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/performance/overall-dark.png" />
  <img src="../images/performance/overall-light.png" alt="文あたりの平均エラーペナルティ。低いほど良い。PuriPulyで使用できるモデル：GPT-6 Luna 0.19, DeepSeek V4.1 Flash 0.65, Gemma 4 26B A4B 0.76, Index-Translate 35B A3B 1.49, Gemma 4 E4B QAT Q4 2.24, Gemini 4 Live Translate 3.72。その他：Papago 4.56, DeepL 5.85, PLaMo 3 Translate 0.8B Q4 6.54, Hy-MT3 1.8B Q8 6.80, Google Translate 7.45。韓国語から英語、日本語、中国語（簡体字）への翻訳、216件のマルチターンサンプル、Gemba MQM評価。評価モデル：Claude Opus 5.6 (high reasoning effort)。" />
</picture>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/performance/free-dark.png" />
  <img src="../images/performance/free-light.png" alt="無料オプションの文あたりの平均エラーペナルティ。低いほど良い。倍率はPuriPulyのIndex-Translateが基準。PuriPuly：Index-Translate 35B A3B 1.49 (1.0×), Gemma 4 E4B QAT Q4 2.24 (1.5×), Gemini 4 Live Translate 3.72 (2.5×)。その他：VRCLS 4.63 (3.1×), DeepL 5.85 (3.9×), PLaMo 3 Translate 0.8B Q4 6.54 (4.4×), Hy-MT3 1.8B Q8 6.80 (4.5×), Google Translate 7.45 (5.0×)。韓国語から英語、日本語、中国語（簡体字）への翻訳、216件のマルチターンサンプル、Gemba MQM評価。評価モデル：Claude Opus 5.6 (high reasoning effort)。" />
</picture>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/performance/natural-dark.png" />
  <img src="../images/performance/natural-light.png" alt="自然さが5点満点中5点と評価された翻訳の割合。高いほど良い。PuriPulyで使用できるモデル：GPT-6 Luna 59%, Gemma 4 26B A4B 58%, Index-Translate 35B A3B 36%, DeepSeek V4.1 Flash 28%, Gemma 4 E4B QAT Q4 24%, Gemini 4 Live Translate 8%。その他：DeepL 11%, PLaMo 3 Translate 0.8B Q4 8%, Google Translate 4%, Papago 3%, Hy-MT3 1.8B Q8 2%。韓国語から英語、日本語、中国語（簡体字）への翻訳、216件のマルチターンサンプル。評価モデル：Claude Opus 5.6 (high reasoning effort)。" />
</picture>
</p>

<sub>[評価方法と全結果](https://github.com/kapitalismho/korean-llm-context-translation-benchmark)</sub>

### [📥 ダウンロード](https://github.com/kapitalismho/PuriPuly-heart/releases/latest)

## PuriPulyとは？

PuriPulyは、自分の声と相手の声をリアルタイムで翻訳するWindows向け双方向音声翻訳ツールです。
LLMによる自然な翻訳を追求しています。
硬い翻訳を超えて、本当の人と人とのコミュニケーションができるように。
VRChatやDiscordを含む、さまざまな環境で使えます。

- **LLMベースのローカライズ**：スラング、口語、タメ口/敬語まで自然に
- **文脈の記憶**：前後の流れを踏まえた自然な会話を維持
- **双方向の音声翻訳**：相手の音声も一緒に翻訳、VR字幕オーバーレイ対応
- **写真翻訳**：VR内で撮った写真をすぐ翻訳、毎日無料で利用可能
- **設定なしですぐ使える**：自分で複雑に設定しなくても、内蔵エージェントが最適な体験を提供します。
- **ローカル音声認識と翻訳**：Cohere・Qwenの音声認識とGemmaの翻訳を自分のPCで実行できます。

## よくある質問

- **翻訳の品質はどのくらいですか？**
→ 人と人が交わす最も深い会話まで、無理なく自然に話せます。また、従来の商用翻訳サービスを大きく上回っています。詳しくは上の翻訳比較グラフをご覧ください。

- **話してから翻訳されるまでどのくらいかかりますか？**
→ 最適な環境であれば、遅延は約1秒ほどです。相手の話が終わった時点が基準です。

- **使うのにお金はかかりますか？**
→ 無料ですぐに使えます。無料オプションだけでも十分な性能が出ます。有料モデルもとても安く、1ドルで数千回使えます。

- **音声認識が遅いです**
→ ローカルASRを使用している際、マシンスペックが不足していると処理が遅くなることがあります。その場合はクラウドSTTサービスへの切り替えをおすすめします。

- **個人データはどのように扱われますか？**
→ **音声翻訳の際、PuriPulyのサーバーに音声や会話の内容が送信されることはありません。** すべてのソースコードをこのリポジトリで公開しているので、通信の仕組みをご自身で確認できます。  
  クラウドモデルを使う場合、必要な音声やテキストは提供元に直接送信されます。[Puriとのチャットや、ご自身で送信するサポートレポート](../../PRIVACY.md#6-puri-assistant-and-voluntary-support-reports)はPuriPulyのサーバーを経由します。

---

## コスト

### 1ドルあたりの使用可能回数

#### 推奨モデル

| LLM \ ASR | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Index-Translate 35B A3B** | 無制限 | 無制限 | 5,000回 | 7,260回 |
| **Gemma 4 26B A4B + 31B** | 44,230回 | 44,230回 | 4,490回 | 6,240回 |
| **DeepSeek V4.1 Flash (OpenRouter)** | 35,010回 | 35,010回 | 4,380回 | 6,010回 |
| **DeepSeek V4.1 Flash (公式API)** | 22,050回 | 22,050回 | 4,080回 | 5,460回 |
| **GPT-6 Luna** | 15,730回 | 15,730回 | 3,790回 | 4,970回 |

#### その他のモデル

| LLM \ ASR | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Gemma 4 E4B & 26B (Local)** | 無制限 | 無制限 | 5,000回 | 7,260回 |
| **Qwen 3.8 Flash** | 16,740回 | 16,740回 | 3,850回 | 5,060回 |

### 発話あたりのコスト

#### 推奨モデル

| LLM \ ASR | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Index-Translate 35B A3B** | 0円 | 0円 | ~0.03円 | ~0.02円 |
| **Gemma 4 26B A4B + 31B** | ~0.003円 | ~0.003円 | ~0.03円 | ~0.02円 |
| **DeepSeek V4.1 Flash (OpenRouter)** | ~0.004円 | ~0.004円 | ~0.03円 | ~0.02円 |
| **DeepSeek V4.1 Flash (公式API)** | ~0.007円 | ~0.007円 | ~0.04円 | ~0.03円 |
| **GPT-6 Luna** | ~0.01円 | ~0.01円 | ~0.04円 | ~0.03円 |

#### その他のモデル

| LLM \ ASR | Local ASR | Cloud Free Tier ASR | Soniox | Qwen Audio |
|---|---|---|---|---|
| **Gemma 4 E4B & 26B (Local)** | 0円 | 0円 | ~0.03円 | ~0.02円 |
| **Qwen 3.8 Flash** | ~0.009円 | ~0.009円 | ~0.04円 | ~0.03円 |

*   *（入力 400トークン + 出力 12トークン）× 発話1回あたりの平均LLM呼び出し回数 1.2回と仮定*
*   *1ドルあたりの使用可能回数は、発話あたりのコスト表の四捨五入前の値を基準に算出*
*   *すべてのコストと使用可能回数は概算*
*   *キャッシュヒット率（入力トークンのうちキャッシュされた割合）は、DeepSeek V4.1 FlashのOpenRouterで65%、公式APIで50%、Gemma 4で50%、GPT-6 Lunaで70%と仮定*
*   *GPT-6 LunaはOpenAI APIの料金を基準としています。ChatGPTで接続した場合はAPI料金の代わりにCodexの利用上限を使います*
*   *Qwen APIコストは北京リージョン基準、キャッシュ割引なしを仮定*
*   *料金表基準: 2026年12月30日*
*   *1ドル = 150円*

### 無料クレジット

| サービス | 無料クレジット | 期限 | 備考 |
|--------|------------|------|------|
| **Deepgram** | $200 | なし | カード登録不要 |
| **ElevenLabs** | 10,000クレジット | 毎月更新 | カード登録不要 |
| **Gemini Transcribe Live 1** | 無料枠 | なし | 無料枠で実質無制限 |
| **Alibaba Cloud** | モデルごと100万トークン | 90日 | シンガポールリージョン基準 |
| **Alibaba Cloud** | ¥300 | 1年 | 中国国内の学生向け |

---

## ローカルモデル

PuriPulyには、次のローカルモデルが搭載されています。さらにOpenAI互換APIにも接続できます。
GPU推論はVulkanに対応しており、RadeonやArcでも使えます。対応するNVIDIA製GPUではCUDAも使えます。

**ASR**

| モデル | 実行環境 | 量子化 |
|---|---|---|
| Cohere Transcribe 2 Nano | CPU | Q8_0 |
| GigaAM-v4 e2e-RNN-T | CPU | Q8_0 |
| Fun-ASR-Nano-2512 | CPU | Q8_0 |
| Kanaria v1.0 (ja) | CPU | INT8 |
| Qwen3-ASR 1.7B | GPU | Q6_K |
| Cohere Transcribe 2 2B | GPU | Q6_K |
| OpenAI互換API | — | — |

**LLM**

| モデル | 実行環境 | 量子化 |
|---|---|---|
| Gemma 4 E4B IT QAT | CPU / GPU | UD Q4_K_XL |
| Gemma 4 26B A4B IT QAT | GPU専用 | UD Q4_K_XL |
| OpenAI互換API | — | — |

---

# 気になることは、内蔵エージェントのPuriに聞いてみてください！

## 使い方

1. [ダウンロードページ](https://github.com/kapitalismho/PuriPuly-heart/releases/latest)から最新バージョンをダウンロード
2. PuriPulyをインストール
3. **TALK** ボタンをクリック
4. **TRANS** をクリック。初期設定ではAPIキー不要のIndex-Translate 35Bを使います。応答が遅い場合や利用できない場合は、設定を変えずに9Bで翻訳できます。設定画面が表示されたら案内に従ってください。
5. **CAPTIONS** ボタンを押してVR字幕をオン
6. （任意）**LISTEN** ボタンを押して相手の音声翻訳をオン

   > 相手の音声翻訳機能がきちんと動作するには、騒がしくない環境が必要です。VRChatで使う場合は、Earmuff機能を使って環境をコントロールしてください。

7. VRChatでOSCを有効化: Action menu → Settings → OSC → Enable

双方向コントロールの設定と安定したパラメーターABIについては、[VRChat OSCコントロール](../vrchat-osc.md)を参照してください。

---

### 中国のユーザーへ向けた案内

Soniox / Gemini / Deepgramへのアクセスがブロックされている地域の場合は、以下の組み合わせをお使いください。

- STT: **Qwen Audio**
- LLM: **DeepSeek V4.1 Flash**

   > Discordの代わりにQQで認証できます。

---

### 自分のAPIキーを使う

利用するサービスに合わせて、適切なガイドを見ながら進めてください。

翻訳用LLMは、OpenRouter経由でGemma 4モデルを使うことをおすすめします。

もしよければ、設定するついでに、ASR側も一緒に設定しませんか？
PuriPulyはクラウドASRと組み合わせると最良の体験になります。
また、Cloud Free Tierオプションを使えば無料で利用できます。

クラウドASRは、まず **Gemini Transcribe Live 1** から始めるのをおすすめします。

<details>
<summary><h3>OpenRouter</h3></summary>

1. **設定 > 翻訳**を開き、赤い丸の中のオプションをスクリーンショットのとおりに設定してください。
   ![翻訳モデルGemma 4 26B + 31Bの接続先をOpenRouterにしたPuriPulyの設定画面](../images/openrouter/0.png)

2. 下にスクロールして**APIキー**から**OpenRouter**を開き、赤い丸の中のボタンを押します。
   ![PuriPulyのOpenRouter APIキー画面、Authenticate with OpenRouterボタンの位置](../images/openrouter/1.png)

3. OpenRouterでログインします。
   ![OpenRouterのアカウント作成画面](../images/openrouter/2.png)

4. 赤い丸の中のボタンを押して決済画面を抜けます。
   ![OpenRouterのクレジット金額選択画面、支払いをスキップするMaybe laterリンクの位置](../images/openrouter/3.png)

5. **Authorize** ボタンを押します。
   ![OpenRouterの認証リクエスト画面、Authorizeボタンの位置](../images/openrouter/4.png)

6. 使う分だけ前払いでチャージします。
   ![OpenRouterのクレジットページ、Add Creditsボタンの位置](../images/openrouter/5.png)

<details>
<summary><h3>Authorizeボタンを押しても認証されない場合</h3></summary>

以下の手順でAPIキーを発行し、**設定 > 翻訳 > APIキー > OpenRouter**に貼り付けると、ブラウザー認証を省略できます。貼り付けるとすぐに保存と検証が行われます。認証ボタンをもう一度押す必要はありません。

ネットワーク、プロキシ、TLS証明書、サービスのエラーは、キーが無効であることを意味しません。アプリは失敗の種類を区別し、キーや認証コードを含まない安全な診断情報を自動記録します。SOCKS5プロキシに対応し、Windowsネイティブ版は明示的なCA証明書設定を維持します。証明書検証を無効にしたり、接続できないプロキシを自動的に迂回したりしません。

6. 右上のアカウントをクリックし、左のAPI Keysタブを開いて、中央のCreateボタンを押します。
   ![OpenRouterのAPI Keysページ、アカウントメニュー、API Keysタブ、Createボタンの位置](../images/openrouter/6.png)

7. Createボタンを押します。
   ![OpenRouterのAPIキー作成画面、Createボタンの位置](../images/openrouter/7.png)

8. ボタンを押してAPIキーをコピーし、**設定 > 翻訳 > APIキー > OpenRouter**に貼り付けます。
   ![新しく作成したOpenRouter APIキー、コピーボタンの位置](../images/openrouter/8.png)

</details>

</details>

<details>
<summary><h3>DeepSeek</h3></summary>

1. **設定 > 翻訳**を開き、赤い丸の中のオプションをスクリーンショットのとおりに設定してください。
   ![翻訳モデルDeepSeek V4.1 Flashの接続先をDeepSeek APIにしたPuriPulyの設定画面](../images/deepseek/0.png)

2. [DeepSeek公式サイト](https://www.deepseek.com/en/)にアクセスし、**Access API** ボタンをクリックします。
   ![DeepSeek公式サイト、Access APIボタンの位置](../images/deepseek/1.png)

3. サイトでログインします。
   ![DeepSeek Platformのログイン画面](../images/deepseek/2.png)

4. API Keysタブに移動して **Create new API Keys** を押します。
   ![DeepSeekのAPI keysページ、Create new API keyボタンの位置](../images/deepseek/3.png)

5. ボタンを押してAPIキーをコピーし、**設定 > 翻訳 > APIキー > DeepSeek**に貼り付けます。
   ![新しく作成したDeepSeek APIキー、Copyボタンの位置](../images/deepseek/4.png)

6. Top Upタブに移動し、使う分だけ前払いでチャージします。
   ![DeepSeekのTop upページ、チャージ金額と支払い方法](../images/deepseek/5.png)

</details>

<details>
<summary><h3>Cloud Free Tier ASR (Gemini, Deepgram, ElevenLabs)</h3></summary>

1. **設定 > 翻訳**を開き、2つのASRオプションをスクリーンショットのとおりに設定してください。
   ![自分と相手の音声認識を両方Auto Select（Cloud Free Tier）にしたPuriPulyの設定画面](../images/ASR_freetier/1.png)

2. （任意）**APIキー**を開き、上の**自動選択（クラウドフリーティア）**を押して、利用したいASRプロバイダーを選択してください。
   ![PuriPulyのCloud Free Tier音声認識の選択画面：ElevenLabs Scribe、Gemini Transcribe Live 1、Deepgram](../images/ASR_freetier/2.png)

3. 下のガイドを参考にAPIキーを発行し、**APIキー**に貼り付けてください。

<details>
<summary><h3>Gemini</h3></summary>

1. [Google AI Studio](https://aistudio.google.com/apikey)にアクセスし、**Get API key** ボタンをクリックします。
   ![Google AI StudioのAPI Keysページ、Create API keyボタンの位置](../images/gemini/1.png)

2. 新しいプロジェクトを作成します。
   ![Google AI Studioのキー作成画面、プロジェクト一覧のCreate projectの位置](../images/gemini/2.png)

3. 任意の名前を付けます。
   ![Google AI Studioの新規プロジェクト画面、名前の入力欄とCreate projectボタンの位置](../images/gemini/3.png)

4. 作成したプロジェクトを選択し、**Create key** を押します。
   ![プロジェクトを選択したGoogle AI Studioのキー作成画面、Create keyボタンの位置](../images/gemini/4.png)

5. 丸で囲まれた部分を押します。
   ![Google AI StudioのAPIキー一覧、新しく作成したGemini APIキーの位置](../images/gemini/5.png)

6. 丸で囲まれた部分を押してキーをコピーします。
   ![Gemini APIキーの詳細画面、コピーボタンの位置](../images/gemini/6.png)

<details>
<summary><h3>Geminiの有料サブスクリプションをお持ちの方</h3></summary>

7. [Google Developer Program](https://developers.google.com/program/my-benefits) にアクセスし、プログラムに参加してください。
   ![Google Developer Programの特典ページ、Join the programボタンの位置](../images/gemini/8.png)

8. 有料プランのプロジェクトを選択してください。
   ![Google Developer Programの特典一覧、毎月のGen AI & Cloudクレジットの請求先アカウント選択欄の位置](../images/gemini/9.png)

</details>

</details>

<details>
<summary><h3>Deepgram</h3></summary>

1. [Deepgram Console](https://console.deepgram.com/)にアクセスしてログインします。
   ![Deepgram公式サイト、Sign Up Freeボタンの位置](../images/deepgram/1.png)

2. 歓迎メッセージとアンケートが表示されたら、**Skip** を押してスキップします。
   ![Deepgramの登録アンケート画面、Skipボタンの位置](../images/deepgram/2.png)

3. サービス選択画面で **STT (Speech-to-Text)** を選択します。
   ![Deepgramのサービス選択画面、Speech to Textの位置](../images/deepgram/3.png)

4. API Keysメニューで **Create a New API Key** をクリックします。
   ![Deepgramコンソール、Free API Keyボタンの位置](../images/deepgram/4.png)

5. キーの名前を入力し（例：`puripuly`）、作成します。
   ![DeepgramのAPIキー作成画面、キー名の入力欄とCreate Keyボタンの位置](../images/deepgram/5.png)

6. 作成されたキーをコピーして、PuriPulyの設定に貼り付けます。
   ![新しく作成したDeepgram APIキー、コピーボタンの位置](../images/deepgram/6.png)

</details>

<details>
<summary><h3>ElevenLabs</h3></summary>

1. [ElevenLabs](https://elevenlabs.io)にアクセスし、**Sign up** ボタンを押します。
   ![ElevenLabs公式サイト、Sign upボタンの位置](../images/elevenlabs/1.png)

2. **Continue** ボタンを押します。
   ![ElevenLabsのプラットフォーム選択画面、Continueボタンの位置](../images/elevenlabs/2.png)

3. 名前を入力してチェックボックスにチェックを入れ、**Next** ボタンを押します。
   ![ElevenLabsの登録情報入力画面、年齢確認のチェックボックスとNextボタンの位置](../images/elevenlabs/3.png)

4. そのまま **Skip** ボタンを押し続けます。
   ![ElevenLabsの登録時の質問画面、Skipボタンの位置](../images/elevenlabs/4.png)

5. 決済画面が表示されたら **Skip** ボタンを押します。
   ![ElevenLabsの料金プラン選択画面、Skipボタンの位置](../images/elevenlabs/5.png)

6. 左下の **Switch** ボタンを押して **ElevenAPI** に切り替えます。
   ![ElevenLabsの左下メニュー、SwitchボタンとElevenAPIの位置](../images/elevenlabs/6.png)

7. 左のタブから **API keys** を開き、中央の **Create Key** を押します。
   ![ElevenLabsのAPI Keysページ、Create Keyボタンの位置](../images/elevenlabs/7.png)

8. **Speech to Text** の権限を付与してから **Create Key** ボタンを押します。
   ![ElevenLabsのAPIキー権限設定、Speech to Textの権限とCreate Keyボタンの位置](../images/elevenlabs/8.png)

9. APIキーをコピーして、PuriPulyに貼り付けます。
   ![新しく作成したElevenLabs APIキーとCopy to Clipboardボタン](../images/elevenlabs/9.png)

</details>

</details>

<details>
<summary><h3>Qwen</h3></summary>

1. 地域に合った経路でAlibaba Cloud Model Studioにアクセスします。
   - [中国本土](https://bailian.console.aliyun.com/cn-beijing)
   - [中国本土以外の地域](https://bailian.console.alibabacloud.com)

2. アクセスしたアドレスからログインします。APIキーを発行したいリージョン（Region）を正確に選択してください（例：Beijing）。
   ![Alibaba Cloud Model Studioのトップ画面、China (Beijing)リージョンとLog Inボタンの位置](../images/qwen/1.png)

3. 右上の **歯車アイコン** をクリックします。
   ![Alibaba Cloud Model Studio、右上の歯車アイコンの位置](../images/qwen/2.png)

4. ワークスペースを作成し、**API-KEY** ページに移動します。
   ![Alibaba Cloud Model Studioのワークスペースページ、Add WorkspaceボタンとAPI Keyメニューの位置](../images/qwen/3.png)

5. **Create API Key** をクリックします。
   ![Alibaba Cloud Model StudioのAPI Keyページ、Create API Keyボタンの位置](../images/qwen/4.png)

6. アカウントとワークスペースを割り当てて、OKボタンを押します。
   ![Qwen APIキーの作成画面、アカウント、ワークスペース、OKボタンの位置](../images/qwen/5.png)

7. 丸で囲まれた部分を押してキーをコピーします。
   ![Qwen APIキーの一覧、コピーボタンの位置](../images/qwen/6.png)

</details>

<details>
<summary><h3>Soniox</h3></summary>

1. [Soniox Console](https://console.soniox.com/)にログインします。
   ![Soniox公式サイト、Build with APIボタンの位置](../images/soniox/1.png)

2. 組織の名前を任意で入力します。
   ![Sonioxの組織名入力画面](../images/soniox/2.png)

3. **Add Funds** ボタンを押し、支払い方法を登録します。
   ![Sonioxコンソールのダッシュボード、支払い方法を追加するAdd nowリンクの位置](../images/soniox/3.png)

4. Sonioxはプリペイド方式のチャージが必要です。チャージ完了後、**API Keys** メニューへ移動します。
   ![Sonioxの支払い方法ページ、Add payment methodボタンとAPI Keysメニューの位置](../images/soniox/4.png)

5. 新しいAPI Keyを作成します。
   ![SonioxのAPIキー作成画面](../images/soniox/5.png)

6. 作成されたキーをコピーして、PuriPulyの設定に貼り付けます。
   ![SonioxのAPIキー一覧、コピーボタンの位置](../images/soniox/6.png)

</details>


---

## アーキテクチャ

[`docs/architecture.md`](../architecture.md) を参照してください。

---

## 選出

- NL2Repo-Bench（ICML 2026）の後続ベンチマーク [NL2Repo-Pro](https://arxiv.org/abs/2611.38050) に収録。

---

## 開発

`dev` ブランチのWindowsアプリは、Flutterの画面とRustのコアで構成されています。Pythonは開発ツールとベンチマークに使用します。[ソースからの起動](../verification.md#running-from-source)、[CLIでの操作](../cli.md)、[貢献ガイド](../../.github/CONTRIBUTING.md)をご覧ください。

---

## コントリビューター

<a href="https://github.com/kapitalismho/PuriPuly-heart/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=kapitalismho/PuriPuly-heart&v=2" alt="Contributors" />
</a>

## Special Thanks

SUI\_32C, Nagikokoro, motoka96, \_Ykol魚, kascr\_, Just Monika V, FLUVIA, Han โชเล่ย์, EA\_PE, Ephedrine, ~ eri ~, fzcfweasdferttgg-png, Welcius, nunu299, 梅雨Shiro, xxxxxShiro, KOZ39, Cornerfish, morgan9e

---

## ライセンス

[AGPL-3.0-or-later](../../LICENSE)

サードパーティライセンスおよび通知: `src/puripuly_heart/data/THIRD_PARTY_NOTICES.txt`
