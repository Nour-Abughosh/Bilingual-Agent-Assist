# /ask Examples

## Response schema

`POST /ask` takes `{"question": str, "language": "en"|"ar"|null, "top_k": int = 5}`
and streams newline-delimited JSON (`application/x-ndjson`), one event per
line, so an agent isn't left waiting in silence for the full answer:

| Event `type` | When | Fields |
|---|---|---|
| `meta` | Once, immediately (before generation starts) | `detected_language`, `sources` (list of `{source_file, topic, section, language, score}`), `retrieved_chunks` (the raw chunk text each source came from) |
| `token` | Repeated, as the answer streams | `text` (one incremental piece of the answer) |
| `done` | Once, at the end | `answer` (the full assembled answer text), `token_cost` (`{prompt_tokens, completion_tokens, reasoning_tokens, total_tokens}`) |
| `error` | Instead of the above, on a rejected request (HTTP 400) | `error` (a short code: `empty_question` / `question_too_long`), `message` |

Sources are returned pre-filtered to the detected/requested language (see
`cross-language.md` for why), each with its similarity `score` so a caller
can judge retrieval confidence, not just trust the answer blindly.

## Examples

10 English + 10 Arabic questions run against the live `/ask` endpoint
(retrieval: `multilingual_e5`, top_k=5, language-filtered per
`cross-language.md`; generation: `qwen/qwen3.6-27b` via Groq,
`reasoning_effort="none"`, `reasoning_format="hidden"` - see `api/app.py`
for why). Same 20 test queries as Task 3's retrieval-quality evaluation
(`Ingestion/test_queries.py`), so these are the same real, paraphrased
questions, now run through the full generation pipeline. Every answer below
is a real model output, not edited or cherry-picked - including the flawed
ones, discussed under Observations.

## English

### How do I set up an Orange Money wallet?
**Answer:** You can open an Orange Money wallet for free through self-registration on the mobile app by downloading it, creating a profile, and uploading a photo of your ID. Alternatively, you can visit an authorized point of sale to complete the full registration process in person.
**Sources:** help-center_orange-money.html → "How can I open an Orange Money wallet?" (0.887); "How can I top up my wallet through a bank Card?" (0.875); "How do I transfer money from my wallet to another mobile wallet?" (0.872)

### What does data carry over mean?
**Answer:** Data carry over allows you to transfer the remaining internet bundle from your current month to the next month. This feature is available when you renew your subscription on time or earlier.
**Sources:** help-center_mobile-lines.html → "What is Data carry over feature?" (0.831); "Data Carry Over" (0.807); "Always-on data feature" (0.785)

### Tell me about Orange Fiber internet
**Answer:** Orange Fiber provides high-speed internet with speeds up to 1000 megabits per second, featuring unlimited download capacity and a secured connection. This service ensures a special experience when using various applications.
**Sources:** help-center_fiber-adsl.html → "What is Orange Fiber?" (0.894); "What is Orange Fiber Features?" (0.877); "What is the difference between Orange Internet and Orange Internet+ offers ?" (0.855)

### Which credit cards can I use to pay my bill?
**Answer:** You can use Visa and MasterCard debit or credit cards to pay your bill. Please ensure that your card is activated for online transactions.
**Sources:** help-center_bills-payment.html → "What types of credit cards are accepted ?" (0.871); help-center_orange-money.html → "Which types of cards can I use?" (0.867); help-center_bills-payment.html → "What services can I pay bills for?" (0.845)

### How do I stop the Dandana ringback tone subscription?
**Answer:** To unsubscribe from the Dandana ring back tone service, please press *949# on your mobile.
**Sources:** help-center_short-codes.html → "unsubscribe from Dandana ring back tone service" (0.870); help-center_mobile-lines.html → "Important short codes" (0.858); "How can I stop advertising messages (ADV messages)?" (0.837)

### How can I control my roaming data bill?
**Answer:** You can control your out-of-bundle internet consumption by dialing *979# or using the Max it application. This service allows you to set a specific spending limit between 10 and 10,000 JDs to prevent high bills while roaming.
**Sources:** help-center_international-roaming.html → "Roaming Data Bill Control" (0.878); "International Roaming" (0.835); help-center_mobile-lines.html → "Receiving Calls While Roaming" (0.834)

### Where can I deposit cash into my Orange Money wallet?
**Answer:** You can cash in to your wallet at Orange shops, authorized Points of Sale, Orange Money partners, and selected Total Gas stations. You can also use Cardless Cash In through Housing Bank, Jordan Kuwait Bank, Arab Bank, Cairo Amman Bank, and Capital Bank ATMs, or via eFAWATEERcom.
**Sources:** help-center_orange-money.html → "Where can I Cash in to my wallet?" (0.884); "How do I transfer money from my wallet to another mobile wallet?" (0.881); "How can I collect the money to my wallet?" (0.879)

### How do I configure internet settings on my phone?
**Answer:** You can get the settings to access the internet for your handset by dialing *140#.
**Sources:** help-center_mobile-lines.html → "Internet settings on your handset" (0.881); help-center_bills-payment.html → "What browsers version do I need to have ?" (0.829); help-center_short-codes.html → "to control your out of bundle internet consumption" (0.824)

### What's the code to check my remaining minutes for India?
**Answer:** To check the remaining minutes to India, press *155*11#. This code allows you to see how many minutes are left on your balance for calls to India.
**Sources:** help-center_short-codes.html → "check the remaining minutes to India" (0.898); "check the remaining minutes to Bangladesh" (0.873); help-center_mobile-lines.html → "Important short codes" (0.849)

### Is fiber better than ADSL or 4G?
**Answer:** Yes, fiber optic is the fastest Internet option available. It is not shared and provides far greater speeds to enhance your experience compared to ADSL or 4G.
**Sources:** help-center_fiber-adsl.html → "What's better … Fiber optic, ADSL or 4G?" (0.887); "Is the quality of service effected by Fiber line speed for Digital Voice line?" (0.833); "If I switch my ADSL service to Orange fiber , do I get to keep my same phone number?" (0.827)

## Arabic

### كيف أفتح محفظة أورنج موني؟
**Answer:** بامكانك افتتاح محفظة Orange Money مجاناً عبر التطبيق من خلال تنزيله وإنشاء ملفك الشخصي ومن ثم إدخال رقم موبايلك ومعلوماتك الشخصيه لتفعيلها تلقائيا.同时也可以 زيارة اي من نقاط البيع المعتمده أو معارضنا لتعبئة نموذج فتح المحفظه وتقديم الوثائق المطلوبه لعملية التسجيل الكامله.
**⚠️ See Observations - this answer has a stray Chinese phrase mid-sentence.**
**Sources:** help-center_orange-money.html → "كيف بقدر افتح محفظه Orange Money؟" (0.872); "مين بيقدر يفتح محفظه Orange Money؟" (0.837); "كيف يمكنني الوصول الى خدمه اداره الرقم السري؟" (0.835)

### شو معنى ترحيل باقة الإنترنت؟
**Answer:** ترحيل حزم الإنترنت يعني أنك بتقدر تستفيد من المتبقي في حزمتك الأساسية للشهر التالي. تستفيد من هذه الميزة لما تجدد اشتراكك بموعده أو في أي وقت قبل انتهاء فترة الاشتراك الشهري.
**Sources:** help-center_mobile-lines.html → "ما هي ميزه ترحيل حزم الانترنت؟" (0.838); "ميزه انترنت لا محدود" (0.811); help-center_fiber-adsl.html → "ما هو جهاز المودم او الموزع للانترنت هل هو سلكي ام لاسلكي؟" (0.807)

### احكيلي عن خدمة أورنج فايبر
**Answer:** خدمة أورنج فايبر هي الأسرع بين خيارات الإنترنت وتتميز بسرعات فائقة واتصال ثابت. كما يوفر سعة تحميل غير محدودة وحماية كبيرة لتجربة متميزة على جميع التطبيقات. بالإضافة إلى ذلك، الأجهزة متوفرة مجانًا مع كل عروض أورنج فايبر.
**Sources:** help-center_fiber-adsl.html → (intro/no heading) (0.854); "ما هي مميزات خدمه Orange فايبر؟" (0.846); "ما هي الخدمه الافضل ADSL, Orange Fiber Or 4G ؟" (0.846)

### شو أنواع بطاقات الائتمان المقبولة للدفع؟
**Answer:** نقبل بطاقات فيزا وماستركارد سواء كانت ائتمانية أو خصم مباشر أو مسبقة الدفع. ويشترط أن تكون البطاقة مفعلة للشراء عبر الإنترنت لضمان إتمام عملية الدفع بنجاح.
**Sources:** help-center_bills-payment.html → "ما هي انواع بطاقات الائتمان المقبوله ؟" (0.886); help-center_orange-money.html → "ما هي انواع البطاقات التي يمكنني استخدامها؟" (0.864); help-center_bills-payment.html → "هل من الامن حقا استخدام معلومات بطاقه الائتمان / الدفع الخاصه بي؟" (0.839)

### كيف بلغي اشتراك نغمة دندنة؟
**Answer:** لا يمكن الوثائق الحالية من الإجابة على هذا السؤال، إذ تشير فقط إلى أن الكود *949# مخصص لإيقاف خدمة الدندنة للنغمات دون ذكر طريقة الاشتراك فيها.
**Sources:** help-center_short-codes.html → "لمعرفه نوع اشتراك خطك" (0.795); "لايقاف خدمه دندنه للنغمات" (0.793); help-center_mobile-lines.html → "الرموز المهمه" (0.784)
**Note:** correctly hedges - the docs cover unsubscribing (*949#), not subscribing, and the model says so instead of guessing. See Observations for why this exact query was unstable across repeated runs.

### كيف أتحكم بفاتورة بيانات التجوال؟
**Answer:** يمكنك تحديد حد استهلاك للبيانات بين 10 و10,000 دينار أردني عبر تطبيق Max it أو الاتصال على *979#. سيصلك إشعار عند وصول استهلاكك إلى 50%، و75%، و99% قبل إيقاف الخدمة وتجنب ارتفاع الفاتورة. الحد الافتراضي هو 500 دينار أردني ويمكن تعديله حسب رغبتك.
**Sources:** help-center_international-roaming.html → "التحكم في فاتوره بيانات التجوال" (0.868); "ميزه التحكم بفاتوره الانترنت اثناء التجوال" (0.857); "حزمه المسافر للتجوال على متن الطائره" (0.834)

### من وين بقدر أشحن محفظتي؟
**Answer:** تستطيع شحن محفظتك من خلال معارض اورنج ونقاط البيع المعتمدة وشركاء اورنج موني. يمكنك ايضاً الشحن من محطات توتال المختاره، او عبر شبكات الصرافات الآليه لاورنج للاسكان والبنك الاردني الكويتي والبنك العربي وبنك القاعره عمان وبنك كابتال. وتتيح الخدمة ايضاً الشحن من خلال موقع eFAWATEER.com من حسابك البنكي، او عن طريق ربط بطاقه بنكيه محليه او دوليه.
**Sources:** help-center_orange-money.html → "هل في حد ادنى لازم احافظ عليه بمحفظتي؟" (0.845); "شو بقدر اعمل بمحفظتي؟" (0.836); "وين بقدر اودع بمحفظتي؟" (0.827)
**Note:** longer than the 2-3 sentence target (3 sentences, but dense with bank names) - borderline on the "suitable for reading aloud" requirement.

### كيف أستبدل شريحة الخط؟
**Answer:** يمكنك استبدال شريحة الخط عن طريق زيارة أحد معارض Orange. تبلغ تكلفة الشريحة الجديدة 3 دنانير غير شامله الضريبه.
**Sources:** help-center_mobile-lines.html → "استبدال شريحه الخط" (0.854); help-center_short-codes.html → "لمعرفه نوع اشتراك خطك" (0.818); help-center_orange-money.html → "هل بقدر اغير رمز Pin لبطاقتي المرافقه؟" (0.811)

### شو الكود لمعرفة الدقائق المتبقية للهند؟
**Answer:** لمعرفة الحزم المتبقية للهند اضغط *155*11#
يُرجى التأكد من كتابة الرموز كما وردت لضمان عمل الكود
**Sources:** help-center_short-codes.html → "لمعرفه الحزم المتبقيه للهند" (0.827); help-center_mobile-lines.html → "الرموز المهمه" (0.820); "الدقائق المرنه" (0.814)
**Note:** correct code, but the second line echoes my own prompt instruction ("make sure to write the code exactly as given") as if it were customer-facing advice - a minor over-compliance quirk, see Observations.

### شو مميزات خدمة أورنج فايبر؟
**Answer:** خدمة أورنج فايبر توفر سرعة اتصال تصل إلى 1000 ميجابت في الثانية مع سعة تحميل غير محدودة. كما تضمن انترنت ثابتا وفائق السرعة بحماية كبيرة وتجربة متميزة عند استخدام جميع انواع التطبيقات.
**Sources:** help-center_fiber-adsl.html → "ما هي مميزات خدمه Orange فايبر؟" (0.889); "ما هي خدمه Orange فايبر ؟" (0.872); "ما هي الخدمه الافضل ADSL, Orange Fiber Or 4G ؟" (0.860)

## Observations

These aren't cherry-picked successes - three real issues turned up while
generating this set, and rather than quietly re-running until they
disappeared, they're documented here since they're directly relevant to
whether this endpoint is trustworthy for a live call.

**1. Exact-value dropping - found and fixed.** The first version of
`prompts/rag_answer_en.txt` / `rag_answer_ar.txt` had no instruction about
preserving codes verbatim. The Dandana query's first run answered "dial
number 949" instead of "*949#" - the model paraphrased away the `*` and `#`
symbols while making the sentence sound more natural to read aloud. Verified
the source data itself was correct (`*949#` intact in `ingested_records.json`)
before concluding this was a generation-time defect, not a retrieval or
ingestion one. Fixed by adding an explicit instruction to both prompt files
to repeat any code/fee/number exactly as written. This is the single most
impactful thing found in this task, given how much this whole project's
corpus is built around exact values (fees, limits, short codes).

**2. Retrieval-precision-driven instability, not fully fixed (out of
Task 4's scope).** Even after the prompt fix, re-running the Dandana query
several times gave different results: two runs correctly cited *949#, one
correctly hedged that the docs don't cover subscribing, and one (before the
final version above) cited an unrelated customer-service phone number
instead. The root cause: the correct chunk is only rank 2 in retrieval
(score 0.793), barely behind an unrelated chunk (rank 1, score 0.795) -
borderline retrieval, not a prompt problem. This is exactly what Task 5
(hybrid search + reranking) and Task 6 (relevance thresholds) exist to
improve; Task 4's endpoint mechanics are working as designed, but the
underlying retrieval precision isn't perfect, and that shows up here
honestly rather than being hidden by a lucky re-run.

**3. A stray Chinese phrase in one Arabic answer.** The first Orange-Money
wallet answer above contains `同时也可以` ("at the same time you can also")
injected mid-sentence in otherwise correct Arabic. This is a real LLM
reliability glitch - an unprompted, unexplained language leak - not a
prompt or retrieval issue (the retrieved Arabic context contained no
Chinese at all). Kept in this document rather than silently regenerated,
because a system that can inject unrelated foreign text into a live-call
answer is a real product risk worth having on record, not a cosmetic flaw
to average away across 20 examples.

**Cost note:** total token cost across all 20 queries above:
prompt tokens ranged 409-2134 (roaming/wallet questions with more retrieved
context cost more), completion tokens 21-118, `reasoning_tokens: 0`
throughout (confirms `reasoning_effort="none"` held for every call, not
just the ones tested during setup).
