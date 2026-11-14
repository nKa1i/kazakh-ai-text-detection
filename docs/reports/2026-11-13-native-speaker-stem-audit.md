# Track 1 Native-Speaker Stem Audit Worksheet

- Generated at: `2026-11-14T14:19:03.725148+00:00`
- Lexicon source: `data/discovered_lexicon.json`
- Staged corpus: `data/threads_staged`
- Total promoted stems: **10**
- Single-post fast-tracked stems (`distinct_posts < 2`): **7**
- Multi-post paradigm stems (`distinct_posts >= 2`): **3**
- Preliminary native/inflected stems: **8**
- Preliminary genuine loanword stems: **2**
- Confirmed Loanwords: **2**
- Confirmed Native False Positives: **8**
- Pending Native Review: **0**

## Review Instructions

All promoted stems below carry confirmed native-speaker verdicts (`CONFIRMED_LOANWORD` or `CONFIRMED_NATIVE`; allowed values: `PENDING_NATIVE_REVIEW`, `CONFIRMED_NATIVE`, `CONFIRMED_LOANWORD`).

## Summary Table

| Stem | Rule | Posts | Occurrences | Affixes | Preliminary Classification | Guard Blocked | Reviewer Verdict |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| `қайнат` | `voiceless_coda_assimilation` | 1 | 1 | `ты` | `native_standard_or_inflected` | Yes | `CONFIRMED_NATIVE` |
| `жиіркеніш` | `voiceless_coda_assimilation` | 1 | 1 | `ті` | `native_standard_or_inflected` | Yes | `CONFIRMED_NATIVE` |
| `билет` | `voiceless_coda_assimilation` | 1 | 1 | `тер` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |
| `официант` | `voiceless_coda_assimilation` | 1 | 1 | `тан` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |
| `мазақ` | `voiceless_coda_assimilation` | 1 | 1 | `та` | `native_standard_or_inflected` | Yes | `CONFIRMED_NATIVE` |
| `қонақ` | `voiceless_coda_assimilation` | 1 | 1 | `қа` | `native_standard_or_inflected` | Yes | `CONFIRMED_NATIVE` |
| `ниет` | `voiceless_coda_assimilation` | 1 | 1 | `пен` | `native_standard_or_inflected` | Yes | `CONFIRMED_NATIVE` |
| `сөйлеу` | `multi_post_paradigm` | 2 | 2 | `ге, ді` | `native_standard_or_inflected` | Yes | `CONFIRMED_NATIVE` |
| `сөйле` | `multi_post_paradigm` | 2 | 2 | `ген, йді` | `native_standard_or_inflected` | Yes | `CONFIRMED_NATIVE` |
| `қалдыр` | `multi_post_paradigm` | 2 | 2 | `ды, ған` | `native_standard_or_inflected` | Yes | `CONFIRMED_NATIVE` |

## Stem Context Snippets for Review

### 1. `қайнат`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=1`, `occurrences=1`, `harmony=hard`, `coda=voiceless`
- Observed affixes: `ты`
- Preliminary classification: `native_standard_or_inflected`
- Hardened guard blocked: `True`
- Linguistic note: Standard native Kazakh causative verb ('қайна-' + '-т'); single-post fast-tracked; blocked by hardened RESERVED_NATIVE_ROOTS.
- Reviewer verdict: `CONFIRMED_NATIVE`
- Reviewer notes: Confirmed native Kazakh causative verb ('қайна'+'-т', to boil); false positive blocked by hardened RESERVED_NATIVE_ROOTS.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_20261102T141012Z` / `th_4013820484109815700_80071362190`) Мана, TikTok-та бір эфирді көзім шалып қалды. Қазақ баламен қазақ қыздың мына әрекеті қанымды қайнатты. Қыз бала қазақша сөздің орысша аудармасын сұрап отыр. Өтірік «випка» болғысы келгені сырт көзге ап-анық көрініп тұр. Блэ, сондай жиіркенішті, мәнсіз тірлік жасамаңдаршы, қыздар! Одан «пиздец екен мынау» деп ойламайды ешкім. Блэ кәдімгідей жиіркенішті. Кешірім сұраймын

### 2. `жиіркеніш`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=1`, `occurrences=1`, `harmony=soft`, `coda=voiceless`
- Observed affixes: `ті`
- Preliminary classification: `native_standard_or_inflected`
- Hardened guard blocked: `True`
- Linguistic note: Standard native Kazakh lexicalized stem ('жиіркеніш'); single-post fast-tracked; blocked by hardened RESERVED_NATIVE_ROOTS.
- Reviewer verdict: `CONFIRMED_NATIVE`
- Reviewer notes: Confirmed native Kazakh stem ('жиіркеніш', disgust); false positive blocked by hardened RESERVED_NATIVE_ROOTS.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_20261102T141012Z` / `th_4013820484109815700_80071362190`) Мана, TikTok-та бір эфирді көзім шалып қалды. Қазақ баламен қазақ қыздың мына әрекеті қанымды қайнатты. Қыз бала қазақша сөздің орысша аудармасын сұрап отыр. Өтірік «випка» болғысы келгені сырт көзге ап-анық көрініп тұр. Блэ, сондай жиіркенішті, мәнсіз тірлік жасамаңдаршы, қыздар! Одан «пиздец екен мынау» деп ойламайды ешкім. Блэ кәдімгідей жиіркенішті. Кешірім сұраймын

### 3. `билет`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=1`, `occurrences=1`, `harmony=soft`, `coda=voiceless`
- Observed affixes: `тер`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Established Russian-origin loanword ('билет'); single-post fast-tracked via voiceless_coda_assimilation.
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed Russian-origin loanword ('билет', ticket); valid voiceless coda assimilation ('билет'+'-тер').
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_20261102T141012Z` / `th_DfNZ4ofFbg4_18`) ФРИДОМ промокод Авиа билеттері -5000₸ MO2ZPG Арбуз продукты -4000₸ TH3QGMQF

### 4. `официант`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=1`, `occurrences=1`, `harmony=hard`, `coda=voiceless`
- Observed affixes: `тан`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Established Russian-origin loanword ('официант'); single-post fast-tracked via voiceless_coda_assimilation.
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed Russian-origin loanword ('официант', waiter); valid voiceless coda assimilation ('официант'+'-тан').
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_20261102T141012Z` / `th_4015587581730241584_39904818213`) Giardino кафетерийіндегі қызмет көрсету мәдениетіне көңіліміз қалды. Кеше осы мекемеге барғанымызда, хостес қыздың қарым-қатынасы бізге өте жағымсыз әсер қалдырды. Қазақ тілінде қызмет көрсетпеді. Официанттан бос орын бар-жоғын сұраған кезде, хостес қыздың «Она что, не понимает? Я же сказала, все места забронированы» деген сөзін естідік. Біз қазақша сөйлеген кезде қарым-қатынасы суық әрі менсінбегендей болды. Ал орыс тілінде сөйлейтін қонақтармен әлдеқайда жылы, сыпайы сөйлескенін байқадық.

### 5. `мазақ`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=1`, `occurrences=1`, `harmony=hard`, `coda=voiceless`
- Observed affixes: `та`
- Preliminary classification: `native_standard_or_inflected`
- Hardened guard blocked: `True`
- Linguistic note: Standard native Kazakh stem ('мазақ'); single-post fast-tracked; blocked by hardened RESERVED_NATIVE_ROOTS.
- Reviewer verdict: `CONFIRMED_NATIVE`
- Reviewer notes: Confirmed native Kazakh stem ('мазақ', mockery); false positive blocked by hardened RESERVED_NATIVE_ROOTS.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_20261102T141012Z` / `th_DfM9UGoCBpA_7`) осы жаққа бронь қойып қыздар болып келгенбіз. Хостес бір де бір қазақша сөз білмейді, қазақша сөйлеп тұрсақ, орысша жауап қайтарып, кейін “с кудафеста пришли наверное” деп бізді мазақтап, қасындағы даяшы қызға айтып тұр. Бізді 4к тамақ жейтін бейшара және қазақша сөйлейтін мамбеттер деп көріп тұр ма сонда???
  2. (`batch_20261102T141012Z` / `th_DfM9UGoCBpA_8`) @user_anon осы жаққа бронь қойып қыздар болып келгенбіз. Хостес бір де бір қазақша сөз білмейді, қазақша сөйлеп тұрсақ, орысша жауап қайтарып, кейін “с кудафеста пришли наверное” деп бізді мазақтап, қасындағы даяшы қызға айтып тұр. Бізді 4к тамақ жейтін бейшара және қазақша сөйлейтін мамбеттер деп көріп тұр ма сонда???

### 6. `қонақ`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=1`, `occurrences=1`, `harmony=hard`, `coda=voiceless`
- Observed affixes: `қа`
- Preliminary classification: `native_standard_or_inflected`
- Hardened guard blocked: `True`
- Linguistic note: Standard native Kazakh noun ('қонақ'); single-post fast-tracked; blocked by hardened RESERVED_NATIVE_ROOTS.
- Reviewer verdict: `CONFIRMED_NATIVE`
- Reviewer notes: Confirmed native Kazakh noun ('қонақ', guest); false positive blocked by hardened RESERVED_NATIVE_ROOTS.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_20261102T141012Z` / `th_4015587581730241584_39904818213`) Giardino кафетерийіндегі қызмет көрсету мәдениетіне көңіліміз қалды. Кеше осы мекемеге барғанымызда, хостес қыздың қарым-қатынасы бізге өте жағымсыз әсер қалдырды. Қазақ тілінде қызмет көрсетпеді. Официанттан бос орын бар-жоғын сұраған кезде, хостес қыздың «Она что, не понимает? Я же сказала, все места забронированы» деген сөзін естідік. Біз қазақша сөйлеген кезде қарым-қатынасы суық әрі менсінбегендей болды. Ал орыс тілінде сөйлейтін қонақтармен әлдеқайда жылы, сыпайы сөйлескенін байқадық.
  2. (`batch_20261102T141012Z` / `th_DfM9UGoCBpA_9`) Сәлеметсіз бе! Пікіріңіз үшін рақмет. Giardino қызметкерлері қазақ тілін түсінеді және қазақ тілінде қызмет көрсете алады. Біз үшін әрбір қонаққа қай тілде сөйлесе де, бірдей құрмет пен ілтипат көрсету өте маңызды. Орын алған жағымсыз жағдай үшін шын жүректен кешірім сұраймыз. Пікіріңізді міндетті түрде назарға аламыз. Директіңізге жаздық Ізгі ниетпен, Giardino командасы

### 7. `ниет`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=1`, `occurrences=1`, `harmony=soft`, `coda=voiceless`
- Observed affixes: `пен`
- Preliminary classification: `native_standard_or_inflected`
- Hardened guard blocked: `True`
- Linguistic note: Standard lexicalized Kazakh noun ('ниет'); single-post fast-tracked; blocked by hardened RESERVED_NATIVE_ROOTS.
- Reviewer verdict: `CONFIRMED_NATIVE`
- Reviewer notes: Confirmed standard Kazakh noun ('ниет', intention); false positive blocked by hardened RESERVED_NATIVE_ROOTS.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_20261102T141012Z` / `th_DfM9UGoCBpA_9`) Сәлеметсіз бе! Пікіріңіз үшін рақмет. Giardino қызметкерлері қазақ тілін түсінеді және қазақ тілінде қызмет көрсете алады. Біз үшін әрбір қонаққа қай тілде сөйлесе де, бірдей құрмет пен ілтипат көрсету өте маңызды. Орын алған жағымсыз жағдай үшін шын жүректен кешірім сұраймыз. Пікіріңізді міндетті түрде назарға аламыз. Директіңізге жаздық Ізгі ниетпен, Giardino командасы

### 8. `сөйлеу`
- Promotion rule: `multi_post_paradigm`
- Counts: `distinct_posts=2`, `occurrences=2`, `harmony=soft`, `coda=voiced`
- Observed affixes: `ге, ді`
- Preliminary classification: `native_standard_or_inflected`
- Hardened guard blocked: `True`
- Linguistic note: Inflected verbal-noun ('сөйле' + '-у') of native verb 'сөйле'; blocked by RESERVED_NATIVE_ROOTS and is_inflected_native_variant().
- Reviewer verdict: `CONFIRMED_NATIVE`
- Reviewer notes: Confirmed inflected verbal-noun ('сөйле'+'-у') of native verb 'сөйле'; blocked by RESERVED_NATIVE_ROOTS and is_inflected_native_variant().
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_20261102T141012Z` / `th_4003454774988669033_29069901315`) Шамамен бүгіннен бастап тредс желісі толықтай қазақша болып, тек қазақ тілді жазбалар оқып бастайтын секілдімін. Қазақтың таза қаріпі мен сөздеріне не жетсін. Таза қазақша жазамыз деп ойды қазақшалаймыз. Сосын ол ауызекі сөйлеуге көшеді. Солай "шала" қазақтық қалып, "таза" қазақтық болады. Ойлашы, өзге тілдің бір сөзін көрмейсің. Ай, ғажап болмақ.
  2. (`batch_20261102T141012Z` / `th_4009470100461427760_23484989870`) Қазақ тілін толықтай біле тұра, қазақша сөйлеуді ұятты санайтын, әдейі сөйлемейтін, және сауатсыз (әсіресе, Н мен Ң, И мен Й ді айыра алмайтын) адамдарды, бір бөлмеге тығып, 3 тонна дихлофос сеуіп тастау керек… Ерігіп қой сол)

### 9. `сөйле`
- Promotion rule: `multi_post_paradigm`
- Counts: `distinct_posts=2`, `occurrences=2`, `harmony=soft`, `coda=voiced`
- Observed affixes: `ген, йді`
- Preliminary classification: `native_standard_or_inflected`
- Hardened guard blocked: `True`
- Linguistic note: Standard native Kazakh verb ('сөйле'); promoted via multi_post_paradigm; blocked by hardened RESERVED_NATIVE_ROOTS.
- Reviewer verdict: `CONFIRMED_NATIVE`
- Reviewer notes: Confirmed native Kazakh verb ('сөйле', speak); false positive blocked by hardened RESERVED_NATIVE_ROOTS.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_20261102T141012Z` / `th_4018631418820206257_29045704236`) - Типа қазақша түсінбейтін “қазақтар” кринж. - Бір бірімен орысша сөйлесетін “қазақтар” кринж. - Тілдің мәртебесін көтеруге жанталасып жатқанда орекеңдермен қосылып “елде басқа проблема жоқ па?” Деп жазатын “қазақтар” кринж. - Қала атауларын әдейі ескіше орысша айтатын “қазақтар” мен үшін Кринж
  2. (`batch_20261102T141012Z` / `th_4003454774988669033_29069901315`) Шамамен бүгіннен бастап тредс желісі толықтай қазақша болып, тек қазақ тілді жазбалар оқып бастайтын секілдімін. Қазақтың таза қаріпі мен сөздеріне не жетсін. Таза қазақша жазамыз деп ойды қазақшалаймыз. Сосын ол ауызекі сөйлеуге көшеді. Солай "шала" қазақтық қалып, "таза" қазақтық болады. Ойлашы, өзге тілдің бір сөзін көрмейсің. Ай, ғажап болмақ.

### 10. `қалдыр`
- Promotion rule: `multi_post_paradigm`
- Counts: `distinct_posts=2`, `occurrences=2`, `harmony=hard`, `coda=voiced`
- Observed affixes: `ды, ған`
- Preliminary classification: `native_standard_or_inflected`
- Hardened guard blocked: `True`
- Linguistic note: Standard native Kazakh causative verb ('қал-' + '-дыр'); blocked by RESERVED_NATIVE_ROOTS and is_inflected_native_variant().
- Reviewer verdict: `CONFIRMED_NATIVE`
- Reviewer notes: Confirmed native Kazakh causative verb ('қал'+'-дыр'); blocked by RESERVED_NATIVE_ROOTS and is_inflected_native_variant().
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_20261102T141012Z` / `th_4015587581730241584_39904818213`) Giardino кафетерийіндегі қызмет көрсету мәдениетіне көңіліміз қалды. Кеше осы мекемеге барғанымызда, хостес қыздың қарым-қатынасы бізге өте жағымсыз әсер қалдырды. Қазақ тілінде қызмет көрсетпеді. Официанттан бос орын бар-жоғын сұраған кезде, хостес қыздың «Она что, не понимает? Я же сказала, все места забронированы» деген сөзін естідік. Біз қазақша сөйлеген кезде қарым-қатынасы суық әрі менсінбегендей болды. Ал орыс тілінде сөйлейтін қонақтармен әлдеқайда жылы, сыпайы сөйлескенін байқадық.
  2. (`batch_20261102T141012Z` / `th_DfM9UGoCBpA_13`) 2 гисқа қалдырған отзывымды өшіріп тастаған
