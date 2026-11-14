# Track 1 Native-Speaker Stem Audit Worksheet

- Generated at: `2026-11-14T14:45:22.807394+00:00`
- Lexicon source: `data/discovered_lexicon_v2.json`
- Staged corpus: `data/social_staged_v2`
- Candidate buffer: `data/sentinel_buffer_v2.json`
- Pending buffer candidates: **324**
- Buffer native leak count (guard-blocked): **0**
- Total promoted stems: **12**
- Single-post fast-tracked stems (`distinct_posts < 2`): **0**
- Multi-post paradigm stems (`distinct_posts >= 2`): **12**
- Preliminary native/inflected stems: **0**
- Preliminary genuine loanword stems: **12**
- Confirmed Loanwords: **12**
- Confirmed Native False Positives: **0**
- Pending Native Review: **0**

## Review Instructions

All promoted stems below carry confirmed native-speaker verdicts (`CONFIRMED_LOANWORD` or `CONFIRMED_NATIVE`; allowed values: `PENDING_NATIVE_REVIEW`, `CONFIRMED_NATIVE`, `CONFIRMED_LOANWORD`).

## Summary Table

| Stem | Rule | Posts | Occurrences | Affixes | Preliminary Classification | Guard Blocked | Reviewer Verdict |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| `адрес` | `voiceless_coda_assimilation` | 2 | 3 | `ті, і` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |
| `пост` | `voiceless_coda_assimilation` | 2 | 2 | `та, тың` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |
| `лимонад` | `voiceless_coda_assimilation` | 2 | 3 | `тар` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |
| `клиент` | `voiceless_coda_assimilation` | 2 | 2 | `пен, тер` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |
| `лаваш` | `voiceless_coda_assimilation` | 2 | 2 | `тар` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |
| `салат` | `voiceless_coda_assimilation` | 2 | 2 | `тар, тың` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |
| `заказ` | `multi_post_paradigm` | 2 | 2 | `да, ды` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |
| `барбершоп` | `voiceless_coda_assimilation` | 2 | 2 | `та, қа` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |
| `мастер` | `cross_post_recurrence` | 3 | 3 | `дің, лер` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |
| `кассир` | `multi_post_paradigm` | 2 | 2 | `дің, лер` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |
| `салон` | `multi_post_paradigm` | 2 | 2 | `ның, ы` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |
| `стил` | `multi_post_paradigm` | 2 | 2 | `і, ім` | `genuine_loanword` | No | `CONFIRMED_LOANWORD` |

## Top Pending Buffer Candidates

| Stem | Posts | Occurrences | Affixes | Guard Blocked | Reviewer Verdict |
| --- | ---: | ---: | --- | --- | --- |
| `аптека` | 3 | 3 | `да` | No | `PENDING_NATIVE_REVIEW` |
| `касса` | 2 | 3 | `да` | No | `CONFIRMED_LOANWORD` |
| `бармен` | 2 | 2 | `ге` | No | `PENDING_NATIVE_REVIEW` |
| `доставка` | 2 | 2 | `сы` | No | `PENDING_NATIVE_REVIEW` |
| `кадр` | 2 | 2 | `ы` | No | `PENDING_NATIVE_REVIEW` |
| `сайт` | 1 | 2 | `ы` | No | `PENDING_NATIVE_REVIEW` |
| `университет` | 1 | 2 | `тер, і` | No | `PENDING_NATIVE_REVIEW` |
| `эпос` | 1 | 2 | `тар, ы` | No | `PENDING_NATIVE_REVIEW` |
| `админ` | 1 | 1 | `нің` | No | `CONFIRMED_LOANWORD` |
| `айлағ` | 1 | 1 | `ы` | No | `PENDING_NATIVE_REVIEW` |
| `айныт` | 1 | 1 | `ты` | No | `PENDING_NATIVE_REVIEW` |
| `айқайла` | 1 | 1 | `йды` | No | `PENDING_NATIVE_REVIEW` |
| `алар` | 1 | 1 | `да` | No | `PENDING_NATIVE_REVIEW` |
| `алаң` | 1 | 1 | `ы` | No | `PENDING_NATIVE_REVIEW` |
| `алфавит` | 1 | 1 | `тер` | No | `PENDING_NATIVE_REVIEW` |

## Stem Context Snippets for Review

### 1. `адрес`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=2`, `occurrences=3`, `harmony=soft`, `coda=voiceless`
- Observed affixes: `ті, і`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Confirmed Russian-origin loanword ('адрес', address); rescued by Option A -сы/-сі 'с'-final disambiguation.
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed Russian-origin loanword ('адрес', address); rescued by Option A -сы/-сі 'с'-final disambiguation.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_001` / `th_4028035108199487281_38193805196`) Қытай адресімен заказ беру жоғалып кеткен жоқ екен Жана посттағы адресті Пиндуодуоға қосып, заказда соны таңдайсың. Доставкасын бұрынғыдай салмағына қарай төлейсің
  2. (`batch_001` / `th_4021564081974413652_77725357944`) Пиндоштан заказ бердім адрес осылай жазылып кетті бірақ бұл жерде Қытайдағы складтың адресі болу керек дейді. Енді не істеуге болады қалай отмена жасауға болады

### 2. `пост`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=2`, `occurrences=2`, `harmony=hard`, `coda=voiceless`
- Observed affixes: `та, тың`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Confirmed Russian/social-media loanword ('пост', post); genuine social-media FST lexicon entry ('посттағы', 'посттың').
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed Russian/social-media loanword ('пост', post); genuine social-media FST lexicon entry ('посттағы', 'посттың').
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_001` / `th_4028035108199487281_38193805196`) Қытай адресімен заказ беру жоғалып кеткен жоқ екен Жана посттағы адресті Пиндуодуоға қосып, заказда соны таңдайсың. Доставкасын бұрынғыдай салмағына қарай төлейсің
  2. (`batch_001` / `th_4028022752157701009_63024279161`) Маған бұрынғыдай заказ берген удобный. Товарды аласың, доставкасын салмағына қарай төлейсің Осы вариантпен әлі де алдыруға болады . Жаңа посттың Қытай адресін таңдау керек

### 3. `лимонад`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=2`, `occurrences=3`, `harmony=hard`, `coda=voiced`
- Observed affixes: `тар`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Confirmed Russian-origin loanword ('лимонад', lemonade); rescued by DEVOICED_LOAN_CODAS assimilation support.
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed Russian-origin loanword ('лимонад', lemonade); rescued by DEVOICED_LOAN_CODAS assimilation support.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_002` / `rev2gis_c_11`) Лимонадтары өте жақсы, дайындып берген Руслан барменге рахмет, өте жоғары деңгейде әзірленген, Лимонадтарын ішіп көріңіздер күшті
  2. (`batch_002` / `rev2gis_c_12`) Лимонадтары өте жақсы , дайындып берген Руслан барменге рахмет ,өте жоғары деңгейде әзірленген,Лимонадтарын ішіп көріңіздер күшт

### 4. `клиент`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=2`, `occurrences=2`, `harmony=soft`, `coda=voiceless`
- Observed affixes: `пен, тер`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Confirmed Russian-origin loanword ('клиент', client/customer); genuine social-media FST lexicon entry.
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed Russian-origin loanword ('клиент', client/customer); genuine social-media FST lexicon entry.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_001` / `th_Dfj3Jr_jOyx_14`) Кадры | Подбор | Customer Support Закрываю 3 направления: +Кадровый учет +Поиск сотрудников +Работа с клиентами Удаленно. Любой бизнес. Вопросы ЛС
  2. (`batch_002` / `rev2gis_c_14`) Директор Асем келген клиентпен сөйлесу білмейді дөрекі даусын көтеріп салғыласып тұр директор осындай болса білмеймін

### 5. `лаваш`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=2`, `occurrences=2`, `harmony=hard`, `coda=voiceless`
- Observed affixes: `тар`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Confirmed culinary loanword ('лаваш', flatbread); genuine social-media FST lexicon entry.
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed culinary loanword ('лаваш', flatbread); genuine social-media FST lexicon entry.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_003` / `rev2gis_c_36`) Ыңғайлы жерде орналасқан, іштегі сотрудниктері сыпайы, әрдайым жылы жүзбен қарсы алып шығарып салады. Бургер,чикен,лаваштары дәмді, қолжетімді бағада. Жиі осы жерден тамақтанып тұрамыз.
  2. (`batch_003` / `rev2gis_c_37`) Лаваштары күшті қызмет көрсетуі жаксы әрбір қонақ маңызды

### 6. `салат`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=2`, `occurrences=2`, `harmony=hard`, `coda=voiceless`
- Observed affixes: `тар, тың`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Confirmed Russian-origin loanword ('салат', salad); genuine social-media FST lexicon entry.
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed Russian-origin loanword ('салат', salad); genuine social-media FST lexicon entry.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_002` / `rev2gis_c_5`) Тамақтары өте дәмді. Салаттары, ыстық тамағы да дәмді. Ресторанның іші жәйлі екен. Қызмет көрсетуі өте жоғары деңгейде. Рақмет, келесі тағы келемін.
  2. (`batch_003` / `rev2gis_c_49`) ең нашар кухня, өтірік мақтап жазып керек емес, ең нашар салат жей алмайсың, малға әкелген сияқты әкеліп тұр

### 7. `заказ`
- Promotion rule: `multi_post_paradigm`
- Counts: `distinct_posts=2`, `occurrences=2`, `harmony=hard`, `coda=voiced`
- Observed affixes: `да, ды`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Confirmed Russian-origin loanword ('заказ', order); genuine social-media FST lexicon entry ('заказда', 'заказды').
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed Russian-origin loanword ('заказ', order); genuine social-media FST lexicon entry ('заказда', 'заказды').
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_001` / `th_4028035108199487281_38193805196`) Қытай адресімен заказ беру жоғалып кеткен жоқ екен Жана посттағы адресті Пиндуодуоға қосып, заказда соны таңдайсың. Доставкасын бұрынғыдай салмағына қарай төлейсің
  2. (`batch_001` / `th_4021564081974413652_77725357944`) Пиндоштан заказ бердім адрес осылай жазылып кетті бірақ бұл жерде Қытайдағы складтың адресі болу керек дейді. Енді не істеуге болады қалай отмена жасауға болады

### 8. `барбершоп`
- Promotion rule: `voiceless_coda_assimilation`
- Counts: `distinct_posts=2`, `occurrences=2`, `harmony=hard`, `coda=voiceless`
- Observed affixes: `та, қа`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Confirmed English/Russian-origin loanword ('барбершоп', barbershop); observed in 2GIS reviews ('барбершопта', 'барбершопқа').
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed English/Russian-origin loanword ('барбершоп', barbershop); observed in 2GIS reviews ('барбершопта', 'барбершопқа').
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_004` / `rev2gis_c_101`) Бүгін осы барбершопта болдым. Іші енді керемет. Нұралы мырза бастаған барша мастерлер өз ісінің нағыз мамандары. Барлық процедуралары көңілімнен шықты. Бүгін маған қызмет көрсеткен мастер Мұстафаға 10/10!!! Өсіңіздер, өніңіздер!!! Өрлей беріңіздер!!! Істеріңізге береке берсін!!!
  2. (`batch_004` / `rev2gis_c_102`) Кіргенде Англиядағы барбершопқа кіргендей болдым Шаштыда керемет алады екен Көңілімнен шықты! Бағасыда қол жетімді. Осыған дейін осылай жақсы шашты алғанды тек Астана, не Алматыда көргенмін

### 9. `мастер`
- Promotion rule: `cross_post_recurrence`
- Counts: `distinct_posts=3`, `occurrences=3`, `harmony=soft`, `coda=voiced`
- Observed affixes: `дің, лер`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Confirmed Russian-origin loanword ('мастер', technician/stylist); genuine social-media FST lexicon entry.
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed Russian-origin loanword ('мастер', technician/stylist); genuine social-media FST lexicon entry.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_002` / `th_Dfk4nKSjIaq_9`) Мастер маникюра Мама. Взламываю код молодости Пробую, наблюдаю, делюсь честно. Кемерово
  2. (`batch_004` / `rev2gis_c_99`) Админнің жұмысына базар жоқ, бірақ жас мастердің жұмысына көңілім толмады шаш алғанына, өте баяу, мен түсінемін тәжірибелі болып жоғарғы баға айтса, бірақ енді бастап жатып орташадан жоғары баға сұрау қате, нақты бағаны да айтпайды, болғасын ұра салатын сияқты

### 10. `кассир`
- Promotion rule: `multi_post_paradigm`
- Counts: `distinct_posts=2`, `occurrences=2`, `harmony=soft`, `coda=voiced`
- Observed affixes: `дің, лер`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Confirmed Russian-origin loanword ('кассир', cashier); genuine social-media FST lexicon entry.
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed Russian-origin loanword ('кассир', cashier); genuine social-media FST lexicon entry.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_003` / `rev2gis_c_30`) Тамақ жақсы, даяшының қызметі тамаша, бірақ кассадағы қызмет жиіркенішті. Олар қате сомаларды қағып алады, түбіртек сұрағанда – кассирдің жүзі несиеге ақша сұрап тұрғандай ренжіді, кассадағы дөрекі адамдар
  2. (`batch_004` / `rev2gis_c_97`) жұмысшылары азық түлікке дұрыс қарамайды. бағаларын дұрыс қоймайды. кассирлері дұрыс ақпарат бермейді толық жұмыс атқармайды. айтып отқаныма ренжімең, бірақ рас зат. халыққа жұмыс атқаруыңызды сұраймын

### 11. `салон`
- Promotion rule: `multi_post_paradigm`
- Counts: `distinct_posts=2`, `occurrences=2`, `harmony=hard`, `coda=voiced`
- Observed affixes: `ның, ы`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Confirmed Russian-origin loanword ('салон', salon); genuine social-media FST lexicon entry.
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed Russian-origin loanword ('салон', salon); genuine social-media FST lexicon entry.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_004` / `rev2gis_c_117`) Ағырыс салоны маған ұнады. Соның ішінде прическа жасайтын Жансая керемет жасайды. Неше рет бардым ,бәрінде көңілімнен шықты. Және шашты да бояйды, мен Жансаяның тұрақты клиентімін. Рахмет жаным қолың дерт көрмесін.Клиенттерің көп болсын. Жұмысыңа сәттілік
  2. (`batch_004` / `rev2gis_c_118`) Өте жақсы салон. Өзіме ұнады. Бұндай негатив айтып жазып отқан адамдарды түсінбедім. Салонның қыздары барлығыда жақсы

### 12. `стил`
- Promotion rule: `multi_post_paradigm`
- Counts: `distinct_posts=2`, `occurrences=2`, `harmony=soft`, `coda=voiced`
- Observed affixes: `і, ім`
- Preliminary classification: `genuine_loanword`
- Hardened guard blocked: `False`
- Linguistic note: Confirmed assimilated stem of Russian/international loanword ('стиль', style); Kazakh drops trailing soft sign 'ь' before vowel-initial suffixes ('стилімді', 'стилі'), analogous to 'сеть'/'сет'.
- Reviewer verdict: `CONFIRMED_LOANWORD`
- Reviewer notes: Confirmed assimilated stem of Russian/international loanword ('стиль', style); Kazakh drops trailing soft sign 'ь' before vowel-initial suffixes ('стилімді', 'стилі'), analogous to 'сеть'/'сет'.
- Allowed verdicts: `PENDING_NATIVE_REVIEW, CONFIRMED_NATIVE, CONFIRMED_LOANWORD`
- Observed verified context snippets:
  1. (`batch_002` / `th_Dfk4nKSjIaq_17`) Современная одежда в стиле премиум минимализм
  2. (`batch_004` / `rev2gis_c_103`) Нұрдаулетке алғысым шексіз! Шеберлігі жоғары, қалаған стилімді дәл жасап берді. Клиентке деген қарым-қатынасы жылы әрі кәсіби. Міндетті түрде тағы да барамын!
