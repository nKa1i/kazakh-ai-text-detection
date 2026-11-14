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
    # Russian-layout un-diacritic equivalents for newly added core stems (>=3 chars, excluding "торт")
    "алгашкы", "атак", "биреу", "биринши", "бари", "дам", "дари", "даригер",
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
    "бурын", "казир", "али", "тагы", "типті", "ари", "мумкин", "негизги",
    "мундай", "кандай", "дурыс", "бурыс", "турли", "еди", "бири", "катар",
    "карсы", "оку", "сакта", "тениз", "алгыс", "денгей", "салмак", "кешик",
    "карапайым", "татти", "суйикти", "накты", "азир", "тулга", "нуска", "унеми",
    "курмет", "мактай", "акын",
}

_CLIPPED_NATIVE_STEMS: FrozenSet[str] = frozenset({
    "болғ", "сияқ", "ұйық", "ұқып",
    "әдем", "екінш", "бірінш", "жоғар",
    "енд", "бәр", "алғашқ", "дөрек", "сыпай",
    "алд", "болд", "келд", "күтт", "бард", "дед",
    "дәстүрл", "ыңғайл", "сапал", "кассадағ", "ішіндег", "жұмы",
    "орн", "ұнам", "болм",
})

_NATIVE_DERIVATION_SUFFIXES: Tuple[str, ...] = (
    "дыр", "дір", "тыр", "тір", "лық", "лік", "дық", "дік", "тық", "тік",
    "шылық", "шілік", "ыныш", "ініш", "ныш", "ніш", "гер",
    "ыс", "іс", "ық", "ік", "у", "т", "та", "те", "ла", "ле", "да", "де",
)

_NATIVE_INFLECTION_SUFFIXES: Tuple[str, ...] = (
    "ған", "ген", "қан", "кен",
    "дар", "дер", "тар", "тер", "лар", "лер",
    "ның", "нің", "дың", "дің", "тың", "тің",
    "дан", "ден", "тан", "тен",
    "дағ", "дег", "тағ", "тег",
    "ға", "ге", "қа", "ке",
    "ыңызш", "іңізш", "ыңыз", "іңіз",
    "ым", "ім", "ың", "ің", "ы", "і", "сы", "сі",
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
    "ан", "ен", "ым", "ім", "ды", "ді", "ма", "ме", "а", "е",
)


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

    def _matches_reserved(self, stem: str) -> bool:
        if stem in self.reserved_roots or stem in _CLIPPED_NATIVE_STEMS:
            return True
        if stem.endswith("ғ") and (stem[:-1] + "қ") in self.reserved_roots:
            return True
        if stem.endswith("г") and (stem[:-1] + "к") in self.reserved_roots:
            return True
        if stem.endswith("б") and (stem[:-1] + "п") in self.reserved_roots:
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

        # Check voicing alternations on the stem itself (e.g., мектеб -> мектеп, аяғ -> аяқ)
        if norm not in self.reserved_roots and self._matches_reserved(norm):
            return True

        # Clipped-stem recomposition when the inducer peeled an apparent suffix
        if peeled_suffixes:
            first_s = str(peeled_suffixes[0]).lstrip("-").strip().lower()
            if first_s and (norm + first_s) in self.reserved_roots:
                return True
            full_s = "".join(str(s).lstrip("-").strip().lower() for s in peeled_suffixes)
            if full_s and (norm + full_s) in self.reserved_roots:
                return True

        # Probe common native word-ending tails for clipped pseudo-stems
        if len(norm) >= 3:
            for tail in _RECOMPOSITION_PROBE_TAILS:
                if (norm + tail) in self.reserved_roots:
                    return True

        # 1-layer and 2-layer morphological suffix stripping
        for sfx in _ALL_NATIVE_SUFFIXES:
            if norm.endswith(sfx) and len(norm) > len(sfx) + 1:
                base1 = norm[: -len(sfx)]
                if self._matches_reserved(base1):
                    return True
                for sfx2 in _ALL_NATIVE_SUFFIXES:
                    if base1.endswith(sfx2) and len(base1) > len(sfx2) + 1:
                        base2 = base1[: -len(sfx2)]
                        if self._matches_reserved(base2):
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
