"""Automated regression testing sandbox for candidate root induction."""

from typing import FrozenSet, Iterable, List, Optional, Sequence, Tuple

try:
    from .overlay import DynamicFSTOverlay
except (ImportError, ValueError):
    try:
        from auto_fst.overlay import DynamicFSTOverlay
    except ImportError:
        from src.auto_fst.overlay import DynamicFSTOverlay

GOLDEN_SENTENCES: List[str] = [
    "Кеше кешке орталыққа келгенмін және жұмыстарды көргендіктен қайтарды.",
    "Каспиден доставкасы өте тез болды, оплатасын жасадым.",
    "Бұл жазбаларыңыздан AI арқылы жасалғандықтан, оларды тексеру керек.",
    "Балалардың мектептегі оқулықтары өте қызықты.",
    "Тапсырыс берілген тауарлар қоймадан дер кезінде жеткізілді."
]

# NOTE: Intentionally exclude "биле", "би", "сала", "сал", "клиен", "официан",
# "паке", "сай", "торт" so established loanwords (`билет`, `салат`, `клиент`,
# `официант`, `пакет`, `сайт`, `торт`) cannot collide with stripping/layout rules.
RESERVED_NATIVE_ROOTS = {
    # Pronouns & Grammatical particles
    "бол", "кел", "кет", "ал", "бер", "бар", "көр", "айт", "жаз", "оқы",
    "мен", "сен", "ол", "біз", "сіз", "олар", "бұл", "сол", "осы", "не", "кім",
    "және", "бірақ", "үшін", "туралы", "арқылы", "дейін", "кейін", "бойынша",
    "екен", "кезде", "емес", "ғана", "немесе", "алайда", "әлі", "тағы", "тіпті",
    "тек", "әрі", "сайын",
    # Numerals & Quantifiers
    "бір", "екі", "үш", "төрт", "бес", "алты", "жеті", "сегіз", "тоғыз",
    "жүз", "мың", "бірі", "бірнеше", "барлық", "әрбір", "бүкіл", "астам",
    "артық", "кем",
    # Core Native Nouns & Pronouns
    "ойын", "дос", "достар", "бала", "балалар", "адам", "адамдар", "кісі",
    "өмір", "сөз", "жұмыс", "уақыт", "сағат", "ақша", "баға", "теңге", "сапа",
    "халық", "қала", "ауыл", "көше", "күн", "түн", "үй", "тіл", "қазақ", "орыс",
    "кітап", "дәптер", "қалам", "қол", "аяқ", "бас", "көз", "құлақ",
    "жүрек", "сұрақ", "жауап", "қатты", "өте", "жақсы", "жаман", "ұл", "қыз",
    "әке", "ана", "әже", "аға", "іні", "әпке", "рахмет", "сәлем", "қат", "ұна",
    "жақ", "жақс", "қалай", "қалайс", "қалайсың", "өз", "өзі", "өзім", "өзің", "өзінің",
    # Extended High-Frequency Native Kazakh Stems
    "ғалым", "ғалымдар", "мемлекет", "құрылыс", "білім", "ғылым", "қоғам",
    "табиғат", "мәдениет", "экономика", "тарих", "әдебиет", "бағдарлама",
    "ел", "елдік", "жер", "су", "өзен", "көл", "тау", "дала", "ауа", "орман",
    "заң", "құқық", "билік", "үкімет", "орталық", "мектеп", "сынып", "мұғалім",
    "оқушы", "студент", "ұстаз", "шешім", "нәтиже", "бағыт", "мақсат", "міндет",
    "құрал", "өнер", "әлем", "жаңалық", "бұлақ", "байлық", "еңбек", "кәсіп",
    "талап", "себеп", "кезек", "дерек", "бөлшек", "келешек", "көлік", "бөлік",
    # Russian-layout un-diacritic equivalents
    "омир", "соз", "жумыс", "уакыт", "сагат", "акша", "бага", "сапа",
    "халык", "кала", "кун", "тун", "уй", "тил", "казак", "китап",
    "кол", "аяк", "коз", "кулак", "журек", "сурак", "катты", "оте",
    "жаксы", "ул", "кыз", "аке", "аже", "ага", "ини", "апке", "кат", "уна",
    "галым", "мемлекет", "курылыс", "билим", "гылым", "когам", "алем", "онер",
    "багдарлама", "адебиет", "тарих", "урпак", "жаналык", "укимет",
    # Proper nouns & unassimilated surface forms protected against false suffix peeling
    "қазақстан", "казакстан", "қазақс", "казакс", "астана", "алматы",
    "продук", "продукт", "продукты",
    # Standard native/lexicalized roots audited in Sub-Project 1, Track 1 v1/v2, and pre-2022 corpora
    "қайнат", "қайна", "жиіркеніш", "жиіркен", "мазақ", "ниет", "қонақ",
    "сөйле", "сөйлеу", "қалдыр", "қал", "кешір", "жағым", "әдей", "тас",
    "ала", "алма", "алған", "алғашқы", "апат", "атақ", "болған", "біреу", "бірінші", "бәрі",
    "дәм", "дәрі", "дәрігер", "дөрекі", "екінші", "енді", "ес", "есім", "жаса", "жасау", "жасал",
    "жол", "жоғары", "жыл", "жібер", "жүр", "күт", "күш", "лайық", "маңыз",
    "мекеме", "мәселе", "орналас", "орын", "сияқты", "сыпайы", "тамақ", "тапсырыс",
    "таң", "түр", "шаш", "шебер", "шеберлік", "іс", "істе", "іш", "қажет",
    "қорық", "қорқыныш", "қызмет", "қыс", "үйрен", "ұйықта", "ұқып", "ұқыпты",
    "әдемі", "әсем", "асем", "әсер", "көңіл", "керек", "бос", "көп", "аз", "үлкен", "кіші",
    "жаңа", "ескі", "жоқ", "дәмді", "ыстық", "суық", "жылы", "таза", "лас",
    "тез", "жылдам", "баяу", "ұзақ", "қысқа", "арзан", "қымбат", "ой", "пікір",
    "дайын", "риза", "сұра", "кір", "шық", "тұр", "отыр", "жат", "біл",
    "түсін", "ойла", "ізде", "тап", "қара", "тыңда", "өшір", "қос", "аш", "жап",
    "төле", "сат", "тексер", "көрсет", "тағам", "дәстүр", "дәстүрлі",
    "ыңғай", "ыңғайлы", "сапалы", "ұсыныс", "көмек", "жағдай",
    "басқа", "биыл", "бүгін", "кеше", "ертең", "бұрын", "қазір", "мүмкін",
    "жалпы", "жеке", "белгілі", "негізгі", "сондай", "мұндай", "қандай", "осындай",
    "соны", "сонда", "ерекше", "дұрыс", "бұрыс", "арнайы", "түрлі",
    "жатыр", "еді", "деп", "деген", "деді", "дейді", "рет", "қатар", "бірге", "қарсы",
    "байланыс", "сақта", "қамтамасыз", "жас", "оқу", "дене", "баста",
    "жан", "маман", "сөйлем", "теңіз", "шыны", "иіс", "нан", "алғыс", "деңгей",
    "қатынас", "қатына", "салмақ", "кешік", "қарапайым", "тәтті", "сүйікті", "нақты",
    "әзір", "әзірле", "әзірлен", "піс", "піспе", "тұлға", "нұсқа", "үнемі", "үнем",
    "шек", "шекті", "қар", "ұнамай", "түсінбеді", "болма", "мақта", "дана", "ақын",
    "құрмет", "арнал", "қорша", "жетеле",
    "жігіт", "сату", "сатушы", "сырт", "ұрпақ", "дайында", "соң", "әкім",
    "жарты", "септік", "қызметкер", "ара", "бөл", "негіз", "өнім", "өтін",
    "үшінші", "соңғы", "жоғарғы", "бұрынғы", "өйткені", "әрдайым", "ешкім",
    "қолжетімді", "осында", "әкімші", "ағартушы", "қалаушы", "өкін", "ұста",
    "жоқпын", "жауапгершілік", "сөйлесу", "жұмысшы", "ағарт", "қалау",
    "тегін", "латын", "қаптал", "ұжым", "жара", "атындағы", "даяшы",
    # Safe high-frequency native roots & function words from pre-2022 corpora
    "тиіс", "кез", "ішінде", "кезінде", "аясында", "алдын", "пайда", "толық",
    "қайта", "ата", "атал", "атап", "бастап", "аралас", "әлеумет",
    "оның", "оны", "бұған", "бұдан", "бүгінгі", "пен", "бен",
    # Russian-layout un-diacritic equivalents for newly added core stems (>=3 chars, excluding "торт")
    "жигит", "алгашкы", "атак", "биреу", "биринши", "бари", "дам", "дари", "даригер",
    "дореки", "екинши", "енди", "есим", "жогары", "жибер", "жур", "кут", "куш",
    "лайык", "маныз", "маселе", "сиякты", "сойле", "тамак", "тур", "шеберлик",
    "исте", "кажет", "кайна", "кайнат", "кал", "калдыр", "конак", "корык",
    "коркыныш", "кызмет", "кыс", "уйрен", "уйыкта", "укып", "укыпты",
    "адеми", "асер", "конил", "коп", "улкен", "киши", "жана", "ески", "жок",
    "ушин", "аркылы", "тенге", "дамди", "ыстык", "суык", "узак", "кыска",
    "кымбат", "киси", "коше", "пикир", "натиже", "кор", "корсет", "сура",
    "кир", "шык", "тусин", "изде", "тында", "окы", "ошир", "кос", "толе",
    "тагам", "дастур", "ынгай", "бир", "еки", "жети", "сегиз", "тогыз", "жуз", "мын",
    "гана", "баска", "барлык", "арбир", "букил", "бирнеше", "бугин", "ертен",
    "бурын", "казир", "али", "тагы", "типти", "ари", "мумкин", "негизги",
    "мундай", "кандай", "дурыс", "бурыс", "турли", "еди", "бири", "катар",
    "карсы", "оку", "сакта", "тениз", "алгыс", "денгей", "салмак", "кешик",
    "карапайым", "татти", "суйикти", "накты", "азир", "тулга", "нуска", "унеми",
    "курмет", "макта", "акын",
}

_CLIPPED_NATIVE_STEMS: FrozenSet[str] = frozenset({
    "болғ", "сияқ", "ұйық", "ұқып",
    "әдем", "екінш", "бірінш", "жоғар",
    "енд", "бәр", "алғашқ", "дөрек", "сыпай",
    "алд", "болд", "келд", "күтт", "бард", "дед",
    "дәстүрл", "ыңғайл", "сапал", "кассадағ", "ішіндег", "жұмы",
    "орн", "ұнам", "болм", "қарапай", "дей",
    "берс", "жарт", "үшінш", "соңғ", "жоғарғ", "әкімш",
    "сыртқ", "бұрынғ", "кешег", "тамақғ", "тұрғ",
    "болш", "келш", "келг",
    "берд", "бермед", "көрд", "қалд", "жазд", "сұрад",
    "өйткен", "әрдай", "ешк", "қолжет", "осын",
    "ағартуш", "қалауш", "жоқп",
})

_NATIVE_DERIVATION_SUFFIXES: Tuple[str, ...] = (
    "дыр", "дір", "тыр", "тір", "лық", "лік", "дық", "дік", "тық", "тік",
    "шылық", "шілік", "ыныш", "ініш", "ныш", "ніш",
    "ушы", "уші",
    "ыл", "іл", "ын", "ін", "ас", "ес", "лас", "лес", "дас", "дес", "тас", "тес",
    "ыс", "іс", "ық", "ік", "у", "т", "та", "те", "ла", "ле", "да", "де",
)

_HARMONIC_DIRECT_DERIVATION_SUFFIXES: Tuple[str, ...] = (
    "шылық", "шілік", "ушы", "уші", "шы", "ші",
)

_DISHARMONIC_DIRECT_DERIVATION_SUFFIXES: Tuple[str, ...] = (
    "гершілік", "кершілік", "гер", "кер",
)

_RECOMPOSED_NATIVE_ENDINGS: Tuple[str, ...] = (
    "мадым", "медім", "падым", "педім", "бадым", "бедім",
    "асыздар", "есіздер", "атын", "етін", "йтын", "йтін",
    "мады", "меді", "пады", "педі", "бады", "беді",
    "асыз", "есіз", "ады", "еді", "йды", "йді",
    "дым", "дім", "тым", "тім",
    "сын", "сін", "ғым", "гім", "пын", "пін",
    "шы", "ші", "ғы", "гі", "қы", "кі",
)

_NATIVE_INFLECTION_SUFFIXES: Tuple[str, ...] = (
    "ған", "ген", "қан", "кен",
    "атын", "етін", "йтын", "йтін",
    "ады", "еді", "йды", "йді",
    "дар", "дер", "тар", "тер", "лар", "лер",
    "ның", "нің", "дың", "дің", "тың", "тің",
    "дан", "ден", "тан", "тен",
    "дағ", "дег", "тағ", "тег",
    "ында", "інде", "нда", "нде",
    "ға", "ге", "қа", "ке",
    "мыз", "міз", "ңыз", "ңіз", "ымыз", "іміз",
    "ыңызш", "іңізш", "ыңыз", "іңіз",
    "ым", "ім", "ың", "ің", "ы", "і", "сы", "сі", "ны", "ні",
    "ма", "ме", "ба", "бе", "па", "пе",
    "ды", "ді", "ты", "ті",
    "ып", "іп", "са", "се",
    "а", "е", "й",
)

_ALL_NATIVE_SUFFIXES: Tuple[str, ...] = tuple(
    sorted(
        set(_NATIVE_DERIVATION_SUFFIXES) | set(_NATIVE_INFLECTION_SUFFIXES),
        key=lambda s: (-len(s), s),
    )
)

_RECOMPOSITION_PROBE_TAILS: Tuple[str, ...] = (
    "ты", "ті", "та", "те", "ы", "і", "қа", "ке", "ға", "ге",
    "қ", "к", "ғ", "г",
)

_BACK_VOWELS: FrozenSet[str] = frozenset("аоұыя")
_FRONT_VOWELS: FrozenSet[str] = frozenset("әөүіеэ")
_ALL_HARMONIC_VOWELS: FrozenSet[str] = _BACK_VOWELS | _FRONT_VOWELS
_KAZAKH_VOWELS: FrozenSet[str] = frozenset("аәеёиоөұүыіэюяу")

# Invariant particles whose voiceless final never voices into loanwords (e.g. "тек" vs "тег")
_INVARIANT_VOICING_EXCLUSIONS: FrozenSet[str] = frozenset({"тек"})

# Russian-layout un-diacritic stems where Cyrillic о/у may stand for front ө/ү
_AMBIGUOUS_HARMONY_STEMS: FrozenSet[str] = frozenset({
    "омир", "соз", "кол", "коз", "коп", "конил", "коше", "кор", "корсет",
    "ошир", "оку", "ул", "улкен", "уй", "уйрен", "ушин", "унеми", "унем",
    "укимет", "уакыт", "кун", "тун", "жуз", "журек", "жур", "кут", "куш",
    "бугин", "букил", "бурын", "мумкин", "тусин", "тур", "турли", "тулга",
    "суйикти", "курылыс", "ози", "озим", "озин",
})

# Verb roots allowed to match bare 1-char "-а"/"-е" converb stripping (excludes nouns like "кол")
_NATIVE_CONVERB_VERB_ROOTS: FrozenSet[str] = frozenset({
    "бол", "ал", "бар", "бер", "кел", "кет", "көр", "айт", "жаз", "жүр",
    "тұр", "отыр", "жат", "біл", "кір", "шық", "қал", "қос", "аш", "жап",
    "сат", "күт", "тап", "жібер", "қайнат", "қалдыр", "кешір", "түсін",
    "көрсет", "тексер", "үйрен", "өшір", "орналас", "аралас",
})

_POSSESSIVE_DATIVE_INNER_SUFFIXES: FrozenSet[str] = frozenset({
    "ым", "ім", "ың", "ің", "ыңыз", "іңіз", "ымыз", "іміз", "ын", "ін", "сын", "сін",
})


def _vowel_harmony_class(text: str) -> Optional[str]:
    """Return 'back' or 'front' for the last harmonic vowel in text, else None."""
    for ch in reversed(text):
        if ch in _ALL_HARMONIC_VOWELS:
            return "back" if ch in _BACK_VOWELS else "front"
    return None


def _is_harmonic_suffix(stem: str, suffix: str) -> bool:
    """Check Kazakh front/back vowel harmony between stem and suffix."""
    if stem in _AMBIGUOUS_HARMONY_STEMS:
        return True
    stem_cls = _vowel_harmony_class(stem)
    sfx_cls = _vowel_harmony_class(suffix)
    if stem_cls is not None and sfx_cls is not None and stem_cls != sfx_cls:
        return False
    return True


class RegressionGuard:
    def __init__(self, reserved_roots: Optional[Iterable[str]] = None):
        roots = RESERVED_NATIVE_ROOTS if reserved_roots is None else reserved_roots
        self.reserved_roots: FrozenSet[str] = frozenset(
            str(r).strip().lower() for r in roots if str(r).strip()
        )
        self.baseline_overlay = DynamicFSTOverlay(auto_load_discovered=False)
        self.golden_parses = [self.baseline_overlay.analyze_and_segment(s) for s in GOLDEN_SENTENCES]

    def is_reserved_native(self, candidate_root: str) -> bool:
        """Return True if normalized candidate_root matches a reserved native Kazakh root."""
        if not isinstance(candidate_root, str):
            return False
        norm = candidate_root.strip().lower()
        return bool(norm) and norm in self.reserved_roots

    def _matches_reserved(self, stem: str, allow_voicing: bool = True) -> bool:
        """Return True if stem matches a reserved/clipped stem or a valid voiced alternation."""
        if stem in self.reserved_roots or stem in _CLIPPED_NATIVE_STEMS:
            return True
        if not allow_voicing:
            return False
        if stem.endswith("ғ"):
            candidate = stem[:-1] + "қ"
        elif stem.endswith("г"):
            candidate = stem[:-1] + "к"
        elif stem.endswith("б"):
            candidate = stem[:-1] + "п"
        else:
            return False
        return candidate not in _INVARIANT_VOICING_EXCLUSIONS and candidate in self.reserved_roots

    def _recomposed_matches_native(self, norm: str, suffix_tail: str) -> bool:
        """Check if recomposing norm + suffix_tail forms a reserved root or inflected reserved root."""
        if not suffix_tail:
            return False
        recomposed = norm + suffix_tail
        if recomposed in self.reserved_roots:
            return True
        for ending in _RECOMPOSED_NATIVE_ENDINGS:
            if recomposed.endswith(ending) and len(recomposed) >= len(ending) + 2:
                base = recomposed[: -len(ending)]
                if _is_harmonic_suffix(base, ending) and base in self.reserved_roots:
                    return True
        return False

    def _matches_reserved_derivation(self, stem: str) -> bool:
        """Check -шы/-ші and disharmonic -гер/-кер/-гершілік/-кершілік only on reserved bases."""
        for sfx in _DISHARMONIC_DIRECT_DERIVATION_SUFFIXES:
            if stem.endswith(sfx) and len(stem) > len(sfx) + 1:
                base = stem[: -len(sfx)]
                if base in self.reserved_roots:
                    return True
        for sfx in _HARMONIC_DIRECT_DERIVATION_SUFFIXES:
            if stem.endswith(sfx) and len(stem) > len(sfx) + 1:
                base = stem[: -len(sfx)]
                if _is_harmonic_suffix(base, sfx) and base in self.reserved_roots:
                    return True
        return False

    def is_inflected_native_variant(
        self,
        candidate_root: str,
        peeled_suffixes: Optional[Sequence[str]] = None,
    ) -> bool:
        """Return True if candidate_root is a clipped, inflected, or derived variant of a reserved native root."""
        if not isinstance(candidate_root, str):
            return False
        norm = candidate_root.strip().lower()
        if not norm:
            return False

        if norm in _CLIPPED_NATIVE_STEMS:
            return True

        first_s = ""
        if peeled_suffixes:
            cleaned_suffixes = [
                str(s).lstrip("-").strip().lower()
                for s in peeled_suffixes
                if str(s).lstrip("-").strip()
            ]
            if cleaned_suffixes:
                first_s = cleaned_suffixes[0]
                full_s = "".join(cleaned_suffixes)
                if self._recomposed_matches_native(norm, first_s) or (
                    full_s != first_s and self._recomposed_matches_native(norm, full_s)
                ):
                    return True

        if self._matches_reserved_derivation(norm):
            return True

        # Check voicing alternations on the stem itself (e.g., мектеб -> мектеп, аяғ -> аяқ),
        # while protecting short 3-char loanwords ending in -г/-б without vowel-initial suffix evidence
        allow_root_voicing = (
            norm.endswith("ғ")
            or len(norm) >= 4
            or (bool(first_s) and first_s[0] in _KAZAKH_VOWELS)
        )
        if allow_root_voicing and norm not in self.reserved_roots and self._matches_reserved(norm):
            return True

        # Probe common native word-ending tails for clipped pseudo-stems
        if len(norm) >= 3:
            for tail in _RECOMPOSITION_PROBE_TAILS:
                if tail in ("қа", "ке", "ға", "ге") and len(norm) < 4:
                    continue
                if (norm + tail) in self.reserved_roots:
                    return True

        # 1-layer and 2-layer morphological suffix stripping with vowel harmony
        for sfx in _ALL_NATIVE_SUFFIXES:
            if not (norm.endswith(sfx) and len(norm) > len(sfx) + 1):
                continue
            base1 = norm[: -len(sfx)]
            if not _is_harmonic_suffix(base1, sfx):
                continue
            allow_voicing1 = sfx[0] in _KAZAKH_VOWELS
            if sfx in ("а", "е"):
                if base1 in _NATIVE_CONVERB_VERB_ROOTS:
                    return True
            elif self._matches_reserved(base1, allow_voicing=allow_voicing1):
                return True
            elif self._matches_reserved_derivation(base1):
                return True

            for sfx2 in _ALL_NATIVE_SUFFIXES:
                if not (base1.endswith(sfx2) and len(base1) > len(sfx2) + 1):
                    continue
                if sfx in ("а", "е") and sfx2 not in _POSSESSIVE_DATIVE_INNER_SUFFIXES:
                    continue
                base2 = base1[: -len(sfx2)]
                if not _is_harmonic_suffix(base2, sfx2):
                    continue
                allow_voicing2 = sfx2[0] in _KAZAKH_VOWELS
                if sfx2 in ("а", "е"):
                    if base2 in _NATIVE_CONVERB_VERB_ROOTS:
                        return True
                elif self._matches_reserved(base2, allow_voicing=allow_voicing2):
                    return True

        return False

    def validate_candidate(
        self,
        candidate_root: str,
        peeled_suffixes: Optional[Sequence[str]] = None,
    ) -> Tuple[bool, str]:
        if not isinstance(candidate_root, str):
            return False, "Candidate must be a string."
        c_clean = candidate_root.strip().lower()
        if len(c_clean) < 3:
            return False, f"Candidate '{c_clean}' does not meet minimum length requirement (>= 3 chars)."

        if self.is_reserved_native(c_clean) or self.is_inflected_native_variant(
            c_clean, peeled_suffixes=peeled_suffixes
        ):
            return (
                False,
                f"Reserved native root or inflected native variant collision: '{c_clean}' blocked from autonomous lexicon.",
            )

        # Sandbox testing with isolated overlay
        sandbox_overlay = DynamicFSTOverlay(auto_load_discovered=False)
        sandbox_overlay.register_root(c_clean)

        for orig_sentence, expected_parse in zip(GOLDEN_SENTENCES, self.golden_parses):
            sandbox_parse = sandbox_overlay.analyze_and_segment(orig_sentence)
            if sandbox_parse != expected_parse:
                return False, f"Regression detected on sentence '{orig_sentence}': Expected '{expected_parse}', got '{sandbox_parse}'."

        return True, "Validation passed: 100% agreement on golden baseline."
