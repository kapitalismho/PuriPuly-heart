# Privacy Policy

This policy covers the PuriPuly app and project-operated servers. External services you use have their own policies.

## 1. Usage statistics and your choice

- To estimate user numbers, the app sends a random identifier and the UTC activity date. The server stores a derived identifier with those dates, separately from account authentication. Statistics contain no conversations, audio, translations, or API keys.
- Statistics are on by default for new installations. Declining on the installer's Privacy Policy page disables them before first launch without blocking installation. Settings lets you change this later; upgrades preserve your choice.
- Turning statistics off stops transmission and removes the local identifier. Turning them back on creates a new one. Existing server records remain until cleanup, which removes activity more than 35 UTC days old; records for 36 dates including today may remain.

## 2. Audio, translation, and integrations

- Local models process data on your device. External recognition sends audio; external translation sends text and necessary context. Selected providers and custom servers receive the authentication information configured for them. Their retention, training, and charging policies apply.
- New installations select Bilibili's no-key Index-Translate API at `index-translate.bilibili.com`. Requests are sent only for translations, and an ordinary translation may send the same request twice. If the service is unavailable, that translation fails and the selection stays unchanged. Free availability is not guaranteed.
- Qwen Audio sends locally detected speech with leading and trailing audio, which can include pauses, background sound, and overlapping context. Capture selection and mute controls still apply.
- Managed translation goes to OpenRouter and its inference provider with a user reference, not through the project's authentication server. Choose local models or disable the relevant feature to avoid external audio/text processing.
- SteamVR voice commands record up to 6 seconds of microphone audio in memory and recognize it with your configured Self recognition, so a cloud or custom recognizer receives that audio. The app first interprets the transcript locally. If that fails and an eligible OpenRouter connection exists (your key or a managed connection), the transcript and your preset names are sent to OpenRouter's free Perplexity Decider; a managed connection also sends its user reference. The app does not save command audio or transcripts or send them to the chatbox, History or Source Sharing. Voice Control preferences (on/off, hand, sound, haptics) are saved locally.
- Source Sharing is off until you start it after a disclosure, and it stops when the app closes. While on, your final recognized Self text, not audio or translations, is sent directly to other PuriPuly users who also share in the same eligible VRChat instance of up to four people; receivers translate it with their own configured providers. Peers find each other through the public HyperDHT network, which can expose your IP address to them. No project server relays this traffic. To admit each other, peers exchange VRChat user IDs read from local VRChat logs; display names are not sent.
- VRChat context can include participant counts, not names or raw logs. OSC sends subtitles and controls to the configured destination and can discover and advertise services on the local network. Its default destination is local; Settings lets you change or disable it.

## 3. Managed accounts and security

Discord, QQ, and managed services process authentication data, account references, installation/device identifiers, and hardware hashes for access, entitlements, credential delivery, and abuse prevention. Server records include entitlements, key issuance, historical rewards, and IP-based security information. These are separate from optional statistics and have different retention periods. Activity and key-issuance aggregates are sent to an operational Discord channel.

## 4. Network activity even with statistics off

The app checks GitHub for updates at startup and downloads models from services such as Hugging Face or ModelScope. Authentication and external features communicate independently of usage statistics. Local models and disabled statistics do not make the app fully offline.

Caption reading aids run on your device. Enabling Japanese furigana downloads the UniDic-lite dictionary from PyPI’s file service (`files.pythonhosted.org`) if needed. No caption text is sent for this download.

Update/download requests contain no statistics identifier, conversations, or audio, but recipients and Cloudflare infrastructure process IP addresses and ordinary request metadata. Deleting current server records does not immediately remove backups or records retained from earlier versions.

## 5. Local information and deletion

Settings, models, and logs are stored mainly in `%LOCALAPPDATA%\puripuly-heart`. The runtime log includes recognized text and translations, rotates at 20 MiB, and retains one backup. It is not automatically uploaded and may be incomplete. Separate bounded, metadata-only diagnostics stay in memory and reset on restart; authenticated local diagnostic queries do not expose conversation text or raw log files.

Credentials are stored in Windows Credential Manager or encrypted files. Known secret patterns are redacted from logs, but ordinary sensitive prose may remain. Review logs before sharing. Removing the app data folder does not remove all credentials or external-service records.

## 6. Puri assistant and voluntary support reports

### Assistant requests

Puri starts when you send a message, without a separate chat-start consent dialog. To classify the request, the project's Relay sends Google's Gemini Decision 1 your current message, excerpts from up to four recent user or assistant messages, short summaries of the current task and Puri's last action, and the names of app-context modules used earlier. This request goes directly to Google, not through OpenRouter. If Google is unavailable, Relay may send the same classification data through OpenRouter to Perplexity's Decider V1.3. A safety refusal is not a reason to try another provider.

OpenAI's Terra is the primary reply model. If Terra reaches the project's daily routing threshold or is unavailable, Relay may use Meta's Muse Ember 1.1 through OpenRouter as a fallback. Reply providers receive the messages, assistant instructions, necessary conversation and tool history, and allowlisted app-state and technical-diagnostic summaries needed for the reply. To continue a conversation with Muse, Relay resends the relevant visible messages and tool calls and results, including tool names, arguments, results and matching call IDs. It does not forward OpenAI's encrypted reasoning or cache controls to OpenRouter. If an OpenRouter free offering is unavailable, Relay may try the same model's paid offering using the project's account. This does not switch the Google project to paid service or charge a translation key you configured.

Changing providers does not grant permission to act or bypass an approval. Voice transcripts, translations, audio, raw logs, complete settings and your API keys are not automatically included in assistant requests. Diagnostic tools may send synthetic input to your configured recognition or translation service under its normal policies and charges.

Use the app's secure credential fields, never chat, for API keys. Known-pattern blocking cannot detect every secret you type. Keys and their hashes are not tool inputs. The app keeps its copy of Puri history and encrypted reasoning in memory. Reset removes active model context but can retain the app-run report archive and recent setting-change facts; restarting clears them.

Broker authenticates the installation. Relay receives a derived installation identifier, not the raw ID, and sends the derived identifier to OpenAI as a safety identifier. Relay does not add the installation identifier or the app's random prompt-turn identifier to Google or OpenRouter model requests. This does not make message content anonymous. Required records of usage, known costs, app protocol versions, random prompt-turn identifiers, request limits and abuse controls remain active with statistics off. Broker uses derived IP identifiers rather than adding raw-IP storage. Ordinary Relay databases and logs retain no conversation content, setting values or raw diagnostics.

**OpenAI.** `store: false` does **not** mean Zero Data Retention. According to [OpenAI's data controls](https://developers.openai.com/api/docs/guides/your-data), checked 2026-10-30:

- API data is not used for training unless the customer opts in.
- Abuse-monitoring content can remain for up to 30 days, or longer for legal or harm-prevention reasons.
- Encrypted prompt-cache tensors can remain for up to 24 hours.
- Special retention controls require provider approval and have limitations; this project does not claim they are enabled.

**Google, for direct classification.** The project uses the free Gemini Developer API tier. Under [Google's Gemini API terms](https://aistudio.google.com/docs/terms), unpaid-service inputs and outputs may be used to improve Google products and machine-learning technologies, and human reviewers may read them. Do not send personal, sensitive or confidential information to the unpaid service. For standard paid API service, Google does not use prompts or responses to improve its products. Google separately [describes 55-day retention](https://aistudio.google.com/docs/usage-policies) of prompts, context and outputs for abuse monitoring and required legal disclosures. OpenRouter's privacy filters do not apply to this direct request.

**OpenRouter, for fallback classification and replies.** Relay requests OpenRouter's `data_collection: "deny"` routing filter for Decider and Muse, and sets `store: false` for Muse. Neither guarantees zero retention. OpenRouter lists the [free Perplexity Decider endpoint](https://openrouter.ai/perplexity/pplx-decider-v1.3:free) as not training on or retaining prompts.

Meta develops Muse, but it is not necessarily the provider that receives a Muse request. OpenRouter's [catalog for the exact free Muse model](https://openrouter.ai/api/v1/models/meta/muse-ember-1.1:free/endpoints) lists both Meta and Google Vertex as hosts. OpenRouter lists neither endpoint as training on prompts. The Meta endpoint lists **30-day prompt retention**. The Google Vertex endpoint lists **no routine prompt retention**, but permits [retention for abuse monitoring](https://openrouter.ai/docs/guides/features/zdr#google-safety-retention). This is Muse hosted on Vertex through OpenRouter, not the project's direct Gemini classification service. Hosts and terms can change; the free endpoints' policies do not establish the terms of a paid offering.

[OpenRouter itself](https://openrouter.ai/docs/guides/privacy/data-collection) keeps request metadata such as token counts and latency. Its own prompt logging and use of content for product improvement are separate opt-in settings. Safety review, reporting and legal preservation can also require retention. These gateway policies are separate from the [serving provider's policies](https://openrouter.ai/docs/guides/privacy/provider-logging).

### Voluntary support reports

Project servers retain conversation content only in reports you explicitly send with the in-chat button. A suggestion alone creates or uploads nothing. A report contains:

- This app run's entire Puri conversation, including before resets, tool calls/results, and notices; reasoning blobs are excluded.
- The current runtime log, including recognized text and translations; rotated backups are excluded.
- A random ticket, app/OS/protocol details, Puri's summary, and diagnostic codes.

Secret masking cannot remove all sensitive prose. Reports go to a private, developer-access-only Cloudflare R2 bucket with a 30-day lifecycle; deletion normally follows within about 24 hours after expiry. Discord notifications contain only the ticket, app version, compressed size, and diagnostic codes, never conversation or log text.

Reports are limited to 25 MB compressed and three per installation per UTC day, separately from model usage. Uploading or receiving a receipt makes no model request. Uncertain delivery requires an explicit retry; authentication rejection may trigger one token refresh for the same authorized upload.

## 7. Contact

The project operator is kapitalismho on GitHub. Contact routes: https://github.com/kapitalismho/PuriPuly-heart
