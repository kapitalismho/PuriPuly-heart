# Privacy Policy

This policy covers the PuriPuly app and project-operated servers. External services you use have their own policies.

## 1. Usage statistics and your choice

- To estimate user numbers, the app sends a random identifier and the UTC activity date; the server stores a derived identifier with those dates separately from account authentication. Statistics exclude conversations, audio, translations, and API keys.
- Statistics are on by default for new installations. Declining on the installer's Privacy Policy page disables them before first launch without blocking installation. Settings can change this later; upgrades preserve the choice.
- Turning statistics off stops transmission and removes the local identifier; turning them on creates a new one. Server records remain until cleanup removes activity older than 35 UTC days; records for 36 dates including today may remain.

## 2. Audio, translation, and integrations

- Local models process data on your device. External recognition sends audio; external translation sends text and necessary context. Providers and custom servers receive configured authentication under their own retention, training, and charging policies.
- New installations use Bilibili's no-key Index-Translate API at `index-translate.bilibili.com` for translations; a translation may send the same request more than once. When translation is turned on with the 35B model selected, the app may send a short fixed test phrase, without your text, to check that 35B responds. The request also goes to the 9B model on the same API while 35B is unconfirmed, slow, or unavailable. If both are unavailable, the translation fails, keeping the selection. Free availability is not guaranteed.
- Qwen Audio sends locally detected speech with leading and trailing audio (pauses, background sound, overlapping context); capture selection and mute controls still apply.
- Managed translation goes to OpenRouter and its inference provider with a user reference, not the project's authentication server. Use local models or disable the feature to avoid external audio/text processing.
- Gemini 4 Live Translate, when selected for Self or Peer speech, sends captured speech audio directly to Google's Gemini API using your Gemini API key, separately from the text translation provider; manual text does not use it.
- Photo translation uploads an image only after authorization. Managed photo translation goes through Relay to OpenAI with the derived installation identifier as a safety identifier. Other routes send the image and prompt to the selected provider; custom servers also receive configured extra request fields and any configured API key. With automatic coordinates for an unknown model convention, the custom server may first receive a synthetic calibration image.
- SteamVR voice commands record up to 6 seconds of microphone audio in memory and recognize it with your configured Self recognition, so a cloud or custom recognizer receives that audio. The app first interprets the transcript locally. If that fails and an eligible OpenRouter connection exists (your key or a managed connection), the transcript and your preset names are sent to OpenRouter's free Perplexity Decider; a managed connection also sends its user reference. If no eligible OpenRouter connection exists or Decider is unavailable, and you have verified your own Gemini API key in the app, the same transcript and preset names are sent directly to Google's Gemini Decision 2 with that key. A request that Decider rejects is not sent to Google. If your key is on the unpaid Gemini API tier, Google may use the data to improve its products and human reviewers may read it, under [Google's Gemini API terms](https://aistudio.google.com/docs/terms). The app does not save command audio or transcripts or send them to the chatbox, History or Direct Link. Voice Control preferences (on/off, hand, sound, haptics) are saved locally.
- Direct Link is off until you turn it on after a short notice. It then stays on, including after a restart, until you turn it off. While it is on, your final recognized Self text, not audio or translations, is sent directly to the other people connected to you: PuriPuly users who also have Direct Link on in the same eligible VRChat instance, or members of an invitation group you create or join, up to four people in total. Receivers translate the text with their own configured providers. Anyone who has a group's invitation can join it for 30 minutes after it is made; PuriPuly does not send invitations or include them in clipboard translation. Peers find each other through the public HyperDHT network, which can expose your IP address to them. No project server relays this traffic. In VRChat, peers exchange the VRChat user IDs and instance ID read from local VRChat logs to admit each other. The names shown in the app come from your own logs; they are not sent to peers or saved by PuriPuly.
- VRChat context may include participant counts, not names or raw logs. OSC sends subtitles and controls to the configured destination and may discover or advertise local-network services; its default is local, and Settings can change or disable it.

## 3. Managed accounts and security

Discord, QQ, and managed services process authentication data, account references, installation/device identifiers, and hardware hashes for access, entitlements, credential delivery, and abuse prevention. Server records include entitlements, key issuance, historical rewards, and IP-based security data, separate from optional statistics with different retention. Activity and key-issuance aggregates go to an operational Discord channel.

## 4. Network activity even with statistics off

The app checks GitHub for updates at startup and downloads models from services such as Hugging Face or ModelScope. On compatible NVIDIA systems it may download CUDA runtime files from GitHub and `files.pythonhosted.org`. Authentication and external features communicate independently of usage statistics; local models and disabled statistics do not make the app fully offline.

OpenRouter sign-in returns through the project homepage (`puripulyheart.salee.sarl`), which passes the one-time authorization code to the app on your device; Cloudflare processes ordinary request metadata, and the project does not store the code. OpenRouter requests name the app by that address without adding user data.

Caption reading aids run on your device. Japanese furigana downloads UniDic-lite if needed from PyPI's file service (`files.pythonhosted.org`) or its Tsinghua (`pypi.tuna.tsinghua.edu.cn`) and Aliyun (`mirrors.aliyun.com`) mirrors; Chinese locales try mirrors first, others the file service first. No caption text is sent.

Image translation downloads a bold font for your language if needed from GitHub (`raw.githubusercontent.com`) or its GH-Proxy mirror (`gh-proxy.com`); Chinese locales try the mirror first. Setup can download it for the installer language. No image or text is sent.

Update/download requests contain no statistics identifier, conversations, or audio, but recipients and Cloudflare process IP addresses and ordinary request metadata. Deleting current records does not remove backups immediately or erase earlier-version records.

## 5. Local information and deletion

Settings, models, and logs live mainly in `%LOCALAPPDATA%\puripuly-heart`. The runtime log holds recognized text and translations, rotates at 20 MiB with one backup, and is not automatically uploaded; it may be incomplete. Local diagnostic queries return limited metadata kept in memory until restart, not conversation text or raw logs.

The window and engine communicate locally on your device. Other programs running under the same Windows account can connect to the engine. Live conversation text and Puri chat go only to clients that request them. Saved keys are not part of ordinary state updates, but a client can explicitly request a saved key for display.

Credentials live in Windows Credential Manager or encrypted files. Known secret patterns are redacted from logs, but ordinary sensitive prose may remain; review logs before sharing. Removing the app data folder does not remove all credentials or external-service records.

## 6. Puri assistant and voluntary support reports

### Assistant requests

Opening the Puri chat connects to Broker and Relay in advance so your first message is faster. These requests carry the app version but no message, installation identifier, or credential; as with any connection, the servers see your IP address. Puri itself starts on your message without a separate consent dialog. Relay classifies using your current message, excerpts from up to four recent user or assistant messages, short summaries of the current task and Puri's last action, and names of earlier app-context modules. It tries Perplexity's Decider V1.3 via OpenRouter (free, then paid if free is unavailable); if Decider is unavailable, Relay may send the same data directly to Google's Gemini Decision 2, not through OpenRouter. A safety refusal does not try another provider.

OpenAI's Terra is the primary reply model; if it reaches the project's daily routing threshold or is unavailable, Relay may fall back to Meta's Muse Ember 1.1 via OpenRouter. Reply providers receive the messages, assistant instructions, required conversation and tool history, and allowlisted app-state and technical-diagnostic summaries. For Muse continuity, Relay resends visible messages and tool calls/results, including tool names, arguments, results, and matching call IDs, but not OpenAI's encrypted reasoning or cache controls. If an OpenRouter free offering is unavailable, Relay may try its paid offering through the project's account without switching Google to paid service or charging a configured translation key.

Changing providers does not permit action or bypass approval. Voice transcripts, translations, audio, raw logs, complete settings, and API keys are not automatically included in assistant requests. Diagnostic tools may send synthetic input to your configured recognition or translation service under its policies and charges.

Use the app's secure credential fields, never chat, for API keys; known-pattern blocking cannot catch every typed secret. Keys and their hashes are not tool inputs. Puri history and encrypted reasoning stay in app memory. Reset removes active model context but may keep the app-run report archive and recent setting-change facts; restart clears them.

Broker authenticates the installation. Relay receives a derived installation identifier, not the raw ID, and sends it to OpenAI as a safety identifier, adding neither it nor the random prompt-turn identifier to Google or OpenRouter model requests. Message content is not anonymous. Required records of usage, known costs, app protocol versions, random prompt-turn identifiers, request limits, and abuse controls remain active with statistics off. Broker uses derived IP identifiers without raw-IP storage. Ordinary Relay databases and logs retain no conversation content, setting values, or raw diagnostics.

**OpenAI.** `store: false` does **not** mean Zero Data Retention. Per [OpenAI's data controls](https://developers.openai.com/api/docs/guides/your-data), checked 2026-10-30:

- API data is not used for training unless the customer opts in.
- Abuse-monitoring content may persist up to 30 days, or longer for legal or harm-prevention reasons.
- Encrypted prompt-cache tensors may persist up to 24 hours.
- Special retention controls require provider approval and have limits; the project does not claim they are enabled.

**Google, for fallback direct classification.** The project uses the free Gemini Developer API tier. Under [Google's Gemini API terms](https://aistudio.google.com/docs/terms), unpaid inputs and outputs may be used to improve Google products and machine-learning technologies, and human reviewers may read them; do not send personal, sensitive, or confidential information. Standard paid API service does not use prompts or responses to improve its products. Google separately [describes 55-day retention](https://aistudio.google.com/docs/usage-policies) of prompts, context, and outputs for abuse monitoring and required legal disclosures. OpenRouter's privacy filters do not apply to this direct request.

**OpenRouter, for primary classification and fallback replies.** Relay requests OpenRouter's `data_collection: "deny"` routing filter for Decider and Muse and sets `store: false` for Muse; neither guarantees zero retention. OpenRouter lists the [free Perplexity Decider endpoint](https://openrouter.ai/perplexity/pplx-decider-v1.3:free) as not training on or retaining prompts.

Meta develops Muse but is not necessarily its serving provider. OpenRouter's [catalog for the exact free Muse model](https://openrouter.ai/api/v1/models/meta/muse-ember-1.1:free/endpoints) lists Meta and Google Vertex as hosts and neither endpoint as training on prompts. The Meta endpoint lists **30-day prompt retention**; the Google Vertex endpoint lists **no routine prompt retention** but permits [retention for abuse monitoring](https://openrouter.ai/docs/guides/features/zdr#google-safety-retention). This is Muse on Vertex via OpenRouter, not the project's direct Gemini classification. Hosts and terms can change; free-endpoint policies do not establish paid-offering terms.

[OpenRouter itself](https://openrouter.ai/docs/guides/privacy/data-collection) keeps request metadata such as token counts and latency; prompt logging and content use for product improvement are separate opt-in settings. Safety review, reporting, and legal preservation may also require retention. Gateway policies are separate from [serving provider policies](https://openrouter.ai/docs/guides/privacy/provider-logging).

### Voluntary support reports

Project servers retain conversation content only in reports you explicitly send in-chat. A suggestion alone creates or uploads nothing. A report contains:

- This app run's entire Puri conversation, including before resets, tool calls/results, and notices; reasoning blobs are excluded.
- The current runtime log, including recognized text and translations; rotated backups are excluded.
- A random ticket, app/OS/protocol details, Puri's summary, and diagnostic codes.

Secret masking cannot remove all sensitive prose. Reports go to a private, developer-access-only Cloudflare R2 bucket with a 30-day lifecycle; deletion normally follows within about 24 hours after expiry. Discord notifications contain only the ticket, app version, compressed size, and diagnostic codes, never conversation or log text.

Reports are limited to 25 MB compressed and three per installation per UTC day, separate from model usage. Uploading or receiving a receipt makes no model request. Uncertain delivery requires explicit retry; authentication rejection may trigger one token refresh for the same authorized upload.

## 7. Contact

The project operator is kapitalismho on GitHub. Contact routes: https://github.com/kapitalismho/PuriPuly-heart
