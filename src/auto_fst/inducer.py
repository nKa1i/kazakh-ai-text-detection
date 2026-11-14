"""Automated morphological stem inducer and phonetic profiler for slang and loanwords."""

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import FrozenSet, Iterable, List, Optional, Set, Tuple

try:
    from .guard import RegressionGuard
except (ImportError, ValueError):
    try:
        from auto_fst.guard import RegressionGuard
    except ImportError:
        from src.auto_fst.guard import RegressionGuard

HARD_VOWELS = set('аоұыяё')
SOFT_VOWELS = set('әөүіеэи')
VOICED_CONSONANTS = set('бвгджзлмнңруй')
VOICELESS_CONSONANTS = set('пфкқтсшщхцч')
DEVOICED_LOAN_CODAS = set('бвгд')
VOWELS_FOR_SY_SI = HARD_VOWELS | SOFT_VOWELS
ALL_VOWELS = VOWELS_FOR_SY_SI | {'у', 'ю'}
_NON_GLIDE_VOWELS = ALL_VOWELS - {'и', 'у', 'ю'}
_AMBIGUOUS_CONSONANT_S_VOWELS = ('е', 'и', 'о', 'у', 'ы', 'і')

PLURAL_SUFFIXES: FrozenSet[str] = frozenset({
    '-лар', '-лер', '-дар', '-дер', '-тар', '-тер',
})

# Established vowel-final loanwords where -сы/-сі is true 3p possessive (never 'с'-final)
KNOWN_VOWEL_FINAL_LOANS: FrozenSet[str] = frozenset({
    "кафе", "кофе", "меню", "такси", "суши", "шоу", "пицца", "касса", "бариста",
    "паста", "шаурма", "самса", "оплата", "доставка", "виза", "карта",
    "фирма", "схема", "система", "проблема", "программа", "реклама",
    "тема", "зона", "база", "дата", "форма", "норма", "доза", "пауза",
    "фаза", "фото", "видео", "кино", "метро", "авто", "евро", "бюро", "депо",
    "машина", "витрина", "скидка", "заявка", "сумма", "страница", "приложение",
    "пюре", "филе", "желе", "резюме", "шоссе", "интервью", "барбекю",
})

# Standalone uninflected Russian discourse/function tokens that must not be peeled as Kazakh stems
STANDALONE_UNINFLECTED_TOKENS: FrozenSet[str] = frozenset({
    "вместе", "вместо", "пожалуйста", "вообще", "кстати", "просто", "может",
})

KNOWN_SUFFIX_CHAINS = [
    # 3-Stack Plural + Possessive + Case & Plural + Locative + Relational
    ['-тар', '-ымыз', '-дан'], ['-тер', '-іміз', '-ден'],
    ['-дар', '-ымыз', '-дан'], ['-дер', '-іміз', '-ден'],
    ['-лар', '-ымыз', '-дан'], ['-лер', '-іміз', '-ден'],
    ['-тар', '-ыңыз', '-дан'], ['-тер', '-іңіз', '-ден'],
    ['-дар', '-ыңыз', '-дан'], ['-дер', '-іңіз', '-ден'],
    ['-лар', '-ыңыз', '-дан'], ['-лер', '-іңіз', '-ден'],
    ['-тар', '-ымыз', '-бен'], ['-тер', '-іміз', '-бен'],
    ['-дар', '-ымыз', '-бен'], ['-дер', '-іміз', '-бен'],
    ['-лар', '-ымыз', '-бен'], ['-лер', '-іміз', '-бен'],
    ['-тар', '-ыңыз', '-бен'], ['-тер', '-іңіз', '-бен'],
    ['-дар', '-ыңыз', '-бен'], ['-дер', '-іңіз', '-бен'],
    ['-лар', '-ыңыз', '-бен'], ['-лер', '-іңіз', '-бен'],
    ['-тар', '-ымыз', '-ды'], ['-тер', '-іміз', '-ді'],
    ['-дар', '-ымыз', '-ды'], ['-дер', '-іміз', '-ді'],
    ['-лар', '-ымыз', '-ды'], ['-лер', '-іміз', '-ді'],
    ['-тар', '-ыңыз', '-ды'], ['-тер', '-іңіз', '-ді'],
    ['-дар', '-ыңыз', '-ды'], ['-дер', '-іңіз', '-ді'],
    ['-лар', '-ыңыз', '-ды'], ['-лер', '-іңіз', '-ді'],
    ['-тар', '-ымыз', '-ға'], ['-тер', '-іміз', '-ге'],
    ['-дар', '-ымыз', '-ға'], ['-дер', '-іміз', '-ге'],
    ['-лар', '-ымыз', '-ға'], ['-лер', '-іміз', '-ге'],
    ['-тар', '-ыңыз', '-ға'], ['-тер', '-іңіз', '-ге'],
    ['-дар', '-ыңыз', '-ға'], ['-дер', '-іңіз', '-ге'],
    ['-лар', '-ыңыз', '-ға'], ['-лер', '-іңіз', '-ге'],
    ['-тар', '-ы', '-нан'], ['-тер', '-і', '-нен'],
    ['-дар', '-ы', '-нан'], ['-дер', '-і', '-нен'],
    ['-лар', '-ы', '-нан'], ['-лер', '-і', '-нен'],
    ['-тар', '-ы', '-ның'], ['-тер', '-і', '-нің'],
    ['-дар', '-ы', '-ның'], ['-дер', '-і', '-нің'],
    ['-лар', '-ы', '-ның'], ['-лер', '-і', '-нің'],
    ['-тар', '-ы', '-нда'], ['-тер', '-і', '-нде'],
    ['-дар', '-ы', '-нда'], ['-дер', '-і', '-нде'],
    ['-лар', '-ы', '-нда'], ['-лер', '-і', '-нде'],
    ['-тар', '-ы', '-мен'], ['-тер', '-і', '-мен'],
    ['-дар', '-ы', '-мен'], ['-дер', '-і', '-мен'],
    ['-лар', '-ы', '-мен'], ['-лер', '-і', '-мен'],
    ['-тар', '-ы', '-на'], ['-тер', '-і', '-не'],
    ['-дар', '-ы', '-на'], ['-дер', '-і', '-не'],
    ['-лар', '-ы', '-на'], ['-лер', '-і', '-не'],
    ['-тар', '-да', '-ғы'], ['-тер', '-де', '-гі'],
    ['-дар', '-да', '-ғы'], ['-дер', '-де', '-гі'],
    ['-лар', '-да', '-ғы'], ['-лер', '-де', '-гі'],
    ['-тар', '-ы', '-н'], ['-тер', '-і', '-н'],
    ['-дар', '-ы', '-н'], ['-дер', '-і', '-н'],
    ['-лар', '-ы', '-н'], ['-лер', '-і', '-н'],
    ['-сы', '-нда', '-ғы'], ['-сі', '-нде', '-гі'],
    ['-ы', '-нда', '-ғы'], ['-і', '-нде', '-гі'],
    # 2-Stack Plural + Possessive
    ['-тар', '-ымыз'], ['-тер', '-іміз'],
    ['-дар', '-ымыз'], ['-дер', '-іміз'],
    ['-лар', '-ымыз'], ['-лер', '-іміз'],
    ['-тар', '-ыңыз'], ['-тер', '-іңіз'],
    ['-дар', '-ыңыз'], ['-дер', '-іңіз'],
    ['-лар', '-ыңыз'], ['-лер', '-іңіз'],
    ['-тар', '-ым'], ['-тер', '-ім'],
    ['-дар', '-ым'], ['-дер', '-ім'],
    ['-лар', '-ым'], ['-лер', '-ім'],
    ['-тар', '-ың'], ['-тер', '-ің'],
    ['-дар', '-ың'], ['-дер', '-ің'],
    ['-лар', '-ың'], ['-лер', '-ің'],
    ['-лар', '-ы'], ['-лер', '-і'],
    ['-дар', '-ы'], ['-дер', '-і'],
    ['-тар', '-ы'], ['-тер', '-і'],
    # 2-Stack Plural + Case
    ['-тар', '-мен'], ['-тер', '-мен'],
    ['-дар', '-мен'], ['-дер', '-мен'],
    ['-лар', '-мен'], ['-лер', '-мен'],
    ['-тар', '-дан'], ['-тер', '-ден'],
    ['-дар', '-дан'], ['-дер', '-ден'],
    ['-лар', '-дан'], ['-лер', '-ден'],
    ['-тар', '-дың'], ['-тер', '-дің'],
    ['-дар', '-дың'], ['-дер', '-дің'],
    ['-лар', '-дың'], ['-лер', '-дің'],
    ['-тар', '-ға'], ['-тер', '-ге'],
    ['-дар', '-ға'], ['-дер', '-ге'],
    ['-лар', '-ға'], ['-лер', '-ге'],
    ['-тар', '-ды'], ['-тер', '-ді'],
    ['-дар', '-ды'], ['-дер', '-ді'],
    ['-лар', '-ды'], ['-лер', '-ді'],
    ['-тар', '-да'], ['-тер', '-де'],
    ['-дар', '-да'], ['-дер', '-де'],
    ['-лар', '-да'], ['-лер', '-де'],
    # 2-Stack Possessive + Case / Copula & Locative + Relational
    ['-ымыз', '-дан'], ['-іміз', '-ден'],
    ['-ыңыз', '-дан'], ['-іңіз', '-ден'],
    ['-ымыз', '-ның'], ['-іміз', '-нің'],
    ['-ыңыз', '-ның'], ['-іңіз', '-нің'],
    ['-ымыз', '-бен'], ['-іміз', '-бен'],
    ['-ыңыз', '-бен'], ['-іңіз', '-бен'],
    ['-ымыз', '-ды'], ['-іміз', '-ді'],
    ['-ыңыз', '-ды'], ['-іңіз', '-ді'],
    ['-ымыз', '-ға'], ['-іміз', '-ге'],
    ['-ыңыз', '-ға'], ['-іңіз', '-ге'],
    ['-ымыз', '-да'], ['-іміз', '-де'],
    ['-ыңыз', '-да'], ['-іңіз', '-де'],
    ['-ым', '-мен'], ['-ім', '-мен'],
    ['-ым', '-нан'], ['-ім', '-нен'],
    ['-ым', '-ның'], ['-ім', '-нің'],
    ['-ың', '-ның'], ['-ің', '-нің'],
    ['-ым', '-дан'], ['-ім', '-ден'],
    ['-ым', '-ды'], ['-ім', '-ді'],
    ['-ым', '-да'], ['-ім', '-де'],
    ['-ым', '-ға'], ['-ім', '-ге'],
    ['-ым', '-на'], ['-ім', '-не'],
    ['-ым', '-а'], ['-ім', '-е'],
    ['-ы', '-мын'], ['-і', '-мін'],
    ['-а', '-мын'], ['-е', '-мін'],
    ['-сы', '-мен'], ['-сі', '-мен'],
    ['-сы', '-нан'], ['-сі', '-нен'],
    ['-сы', '-ның'], ['-сі', '-нің'],
    ['-сы', '-нда'], ['-сі', '-нде'],
    ['-ы', '-мен'], ['-і', '-мен'],
    ['-ы', '-нан'], ['-і', '-нен'],
    ['-ы', '-ның'], ['-і', '-нің'],
    ['-ы', '-нда'], ['-і', '-нде'],
    ['-сы', '-на'], ['-сі', '-не'],
    ['-ы', '-на'], ['-і', '-не'],
    ['-да', '-ғы'], ['-де', '-гі'],
    ['-та', '-ғы'], ['-те', '-гі'],
    ['-сы', '-н'], ['-сі', '-н'],
    ['-ы', '-н'], ['-і', '-н'],
    # Complex Verbalizer + Tense + Person
    ['-та', '-ған', '-дықтан'], ['-те', '-ген', '-діктен'],
    ['-ма', '-ды', '-м'], ['-ме', '-ді', '-м'],
    ['-па', '-ды', '-м'], ['-пе', '-ді', '-м'],
    ['-та', '-ған'], ['-те', '-ген'], ['-да', '-ған'], ['-де', '-ген'],
    ['-та', '-дық'], ['-те', '-дік'], ['-да', '-дық'], ['-де', '-дік'],
    ['-та', '-ды'], ['-те', '-ді'], ['-да', '-ды'], ['-де', '-ді'],
    ['-та', '-у'], ['-те', '-у'], ['-да', '-у'], ['-де', '-у'],
    ['-де', '-п'], ['-та', '-п'],
    # Verbal Person & Tense
    ['-сын'], ['-сін'],
    ['-сың'], ['-сің'], ['-сыз'], ['-сіз'],
    ['-мын'], ['-мін'],
    ['-ды', '-м'], ['-ді', '-м'], ['-ты', '-м'], ['-ті', '-м'],
    ['-ады'], ['-еді'], ['-йды'], ['-йді'],
    ['-ған'], ['-ген'], ['-қан'], ['-кен'],
    ['-ды'], ['-ді'], ['-ты'], ['-ті'],
    # Noun Plurals & Cases
    ['-лар'], ['-лер'], ['-дар'], ['-дер'], ['-тар'], ['-тер'],
    ['-ның'], ['-нің'], ['-дың'], ['-дің'], ['-тың'], ['-тің'],
    ['-дан'], ['-ден'], ['-тан'], ['-тен'],
    ['-мен'], ['-бен'], ['-пен'],
    ['-ға'], ['-ге'], ['-қа'], ['-ке'],
    ['-да'], ['-де'], ['-та'], ['-те'],
    ['-ны'], ['-ні'],
    # Simple Noun Possessives
    ['-ымыз'], ['-іміз'], ['-ыңыз'], ['-іңіз'],
    ['-ым'], ['-ім'], ['-ың'], ['-ің'],
    ['-сы'], ['-сі'], ['-ы'], ['-і'],
]

# Russian keyboard flattened variants to canonical Kazakh equivalents
RUSSIAN_LAYOUT_SUFFIX_MAP = {
    'ган': 'ған', 'кан': 'қан',
    'сын': 'сың', 'син': 'сің',
    'гой': 'ғой', 'кой': 'қой',
    'нын': 'ның', 'нин': 'нің',
    'дын': 'дың', 'дин': 'дің',
    'тын': 'тың', 'тин': 'тің',
    'га': 'ға', 'ка': 'қа',
    'дык': 'дық', 'дик': 'дік',
    'тык': 'тық', 'тик': 'тік',
    'мин': 'мін', 'миз': 'міз',
}

_CYRILLIC_TOKEN_RE = re.compile(r'^[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺ]+$')
_MIXED_SCRIPT_RE = re.compile(r'^([A-Za-z0-9_]+)-([а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺ]+)$')
_TOKEN_EXTRACT_RE = re.compile(r'[A-Za-z0-9А-Яа-яӘәІіҢңҒғҮүҰұҚқӨөҺһ\-]+')

_VOICELESS_ONSET_SUFFIXES: FrozenSet[str] = frozenset({
    '-та', '-те', '-тан', '-тен', '-ты', '-ті', '-тың', '-тің',
    '-қа', '-ке', '-қан', '-кен', '-пен',
})
_VOICED_ONSET_SUFFIXES: FrozenSet[str] = frozenset({
    '-да', '-де', '-дан', '-ден', '-ды', '-ді', '-дың', '-дің',
    '-ға', '-ге', '-ған', '-ген', '-бен',
})
_UNAMBIGUOUS_C_STEM_FIRST_SFX: FrozenSet[str] = frozenset({
    '-қа', '-ке', '-ты', '-ті', '-тан', '-тен', '-та', '-те',
    '-тың', '-тің', '-тар', '-тер', '-пен',
    '-ым', '-ім', '-ың', '-ің', '-ымыз', '-іміз', '-ыңыз', '-іңіз',
})


def _chain_affix_variants(chain: List[str]) -> List[str]:
    affix_str = "".join(s.lstrip('-') for s in chain)
    variants = [affix_str]
    flat_affix = affix_str
    for r_k, r_v in RUSSIAN_LAYOUT_SUFFIX_MAP.items():
        flat_affix = flat_affix.replace(r_v, r_k)
    if flat_affix != affix_str:
        variants.append(flat_affix)
    return variants


_SORTED_SUFFIX_CHAINS: List[Tuple[List[str], List[str], List[str]]] = [
    (chain, [s.lstrip('-') for s in chain], _chain_affix_variants(chain))
    for chain in sorted(
        KNOWN_SUFFIX_CHAINS,
        key=lambda c: len("".join(s.lstrip('-') for s in c)),
        reverse=True,
    )
]


@dataclass
class InductionResult:
    stem: str
    suffixes: List[str]
    harmony: str  # "hard" or "soft"
    coda: str     # "voiced" or "voiceless"
    confidence: float = 0.95


class AutoFSTInducer:
    def __init__(self, min_stem_length: int = 3, guard: Optional[RegressionGuard] = None):
        self.min_stem_length = min_stem_length
        self.guard = guard if guard is not None else RegressionGuard()

    def _determine_harmony(self, stem: str) -> str:
        for ch in reversed(stem.lower()):
            if ch in HARD_VOWELS:
                return "hard"
            if ch in SOFT_VOWELS:
                return "soft"
        return "hard"

    def _determine_coda(self, stem: str) -> str:
        for ch in reversed(stem.lower()):
            if ch in VOICELESS_CONSONANTS:
                return "voiceless"
            if ch in VOICED_CONSONANTS or ch in HARD_VOWELS or ch in SOFT_VOWELS:
                return "voiced"
        return "voiced"

    @staticmethod
    def _last_harmonic_vowel(stem_low: str) -> Optional[str]:
        for ch in reversed(stem_low):
            if ch in VOWELS_FOR_SY_SI:
                return ch
        return None

    def _passes_chain_phonotactics(
        self,
        stem_low: str,
        chain: List[str],
        cand_affix: str = "",
    ) -> bool:
        """Validates Kazakh plural/case coda allomorphy and unambiguous harmony."""
        first_s = chain[0]
        coda_ch = stem_low[-2] if (stem_low.endswith('ь') and len(stem_low) >= 2) else stem_low[-1]

        if first_s in PLURAL_SUFFIXES:
            if first_s in ('-тар', '-тер'):
                if coda_ch not in (VOICELESS_CONSONANTS | DEVOICED_LOAN_CODAS):
                    return False
            elif first_s in ('-дар', '-дер'):
                if coda_ch not in {'л', 'м', 'н', 'ң', 'ж', 'з', 'б', 'в', 'г', 'д'}:
                    return False
            elif first_s in ('-лар', '-лер'):
                if coda_ch not in (ALL_VOWELS | {'р', 'й'}):
                    return False

            last_v = self._last_harmonic_vowel(stem_low)
            if last_v is not None:
                is_front_plural = first_s in ('-лер', '-дер', '-тер')
                if is_front_plural and last_v in (HARD_VOWELS - {'о'}):
                    return False
                if not is_front_plural and last_v in SOFT_VOWELS and not stem_low.endswith('и'):
                    return False
            return True

        if chain in (['-ма', '-ды', '-м'], ['-ме', '-ді', '-м'], ['-па', '-ды', '-м'], ['-пе', '-ді', '-м']):
            is_voiceless = first_s in ('-па', '-пе')
            if is_voiceless and coda_ch not in (VOICELESS_CONSONANTS | DEVOICED_LOAN_CODAS):
                return False
            if not is_voiceless and coda_ch in (VOICELESS_CONSONANTS | DEVOICED_LOAN_CODAS):
                return False
            last_v = self._last_harmonic_vowel(stem_low)
            if last_v is not None:
                is_front = first_s in ('-ме', '-пе')
                if is_front and last_v in HARD_VOWELS:
                    return False
                if not is_front and last_v in SOFT_VOWELS:
                    return False
            return True

        if chain in (['-ды', '-м'], ['-ді', '-м'], ['-ты', '-м'], ['-ті', '-м']):
            if first_s in ('-ты', '-ті') and coda_ch not in (VOICELESS_CONSONANTS | DEVOICED_LOAN_CODAS):
                return False
            if first_s in ('-ды', '-ді') and coda_ch in (VOICELESS_CONSONANTS | DEVOICED_LOAN_CODAS):
                return False
            last_v = self._last_harmonic_vowel(stem_low)
            if last_v is not None:
                is_front = first_s in ('-ді', '-ті')
                if is_front and last_v in HARD_VOWELS:
                    return False
                if not is_front and last_v in SOFT_VOWELS:
                    return False
            return (
                self.guard.is_reserved_native(stem_low)
                or self.guard.is_inflected_native_variant(stem_low)
            )

        if chain in (['-сын'], ['-сін']):
            if not self.guard.is_reserved_native(stem_low):
                return False
            last_v = self._last_harmonic_vowel(stem_low)
            if last_v is not None:
                if chain == ['-сін'] and last_v in HARD_VOWELS:
                    return False
                if chain == ['-сын'] and last_v in SOFT_VOWELS:
                    return False
            return True

        if chain in (['-сың'], ['-сің']):
            if cand_affix == 'син' and (
                stem_low.endswith('ь')
                or (not self.guard.is_reserved_native(stem_low) and not stem_low.endswith(('е', 'і', 'й')))
            ):
                return False

        if first_s in _VOICELESS_ONSET_SUFFIXES:
            return coda_ch in (VOICELESS_CONSONANTS | DEVOICED_LOAN_CODAS)

        if first_s in _VOICED_ONSET_SUFFIXES:
            if coda_ch in (VOICELESS_CONSONANTS | DEVOICED_LOAN_CODAS):
                return False
            # Vowel-final nouns take -ның/-нің (not -дың/-дің) and -ны/-ні (not -ды/-ді);
            # preserve known native -а/-е verbs (e.g., жаса+ды, ұна+ды) via reserved_roots.
            if first_s in ('-дың', '-дің') and coda_ch in _NON_GLIDE_VOWELS:
                return False
            if (
                chain in (['-ды'], ['-ді'])
                and coda_ch in _NON_GLIDE_VOWELS
                and not self.guard.is_reserved_native(stem_low)
            ):
                return False
            return True

        if chain in (['-ады'], ['-еді']):
            # Loanwords ending in -ад/-ед (лимонады) use noun possessive -ы/-і;
            # only allow bare -ады/-еді for reserved native verbs or 1-syllable verb roots.
            vowel_count = sum(1 for ch in stem_low if ch in ALL_VOWELS)
            return (
                self.guard.is_reserved_native(stem_low)
                or self.guard._matches_reserved(stem_low, allow_voicing=True)
                or vowel_count <= 1
            )

        if chain in (['-мін'], ['-мын']):
            if (
                cand_affix == 'мин'
                and not self.guard.is_reserved_native(stem_low)
                and not stem_low.endswith(('е', 'і'))
            ):
                return False
            last_v = self._last_harmonic_vowel(stem_low)
            if last_v is not None:
                if chain == ['-мін'] and last_v in HARD_VOWELS and not self.guard.is_reserved_native(stem_low):
                    return False
                if chain == ['-мын'] and last_v in SOFT_VOWELS:
                    return False

        if first_s in ('-ны', '-ні'):
            return stem_low[-1] in ALL_VOWELS

        return True

    def _is_disallowed_sy_si_cut(
        self,
        stem_low: str,
        chain: List[str],
        batch_consonant_stems: Optional[Set[str]],
    ) -> bool:
        """Option A '-сы/-сі' vs 'с'-final and '-ны/-ні' vs 'н'-final disambiguation."""
        first_s = chain[0]
        known_reserved = self.guard.reserved_roots
        known_vowel_roots = known_reserved | KNOWN_VOWEL_FINAL_LOANS

        if first_s in ('-сы', '-сі'):
            if not stem_low or stem_low[-1] not in ALL_VOWELS:
                return True
            stem_c = stem_low + 'с'
            if (batch_consonant_stems and stem_c in batch_consonant_stems) or stem_c in known_reserved:
                return True
            # Unknown stems ending in -е/-и/-о/-у/-ы/-і before -сы/-сі are predominantly
            # consonant-'с' stems (`адрес+і`, `сервис+і`, `вопрос+ы`, `бонус+ы`),
            # whereas known vowel-final roots (`фото+сы`, `кафе+сі`, `касса+сы`) stay allowed.
            if stem_low not in known_vowel_roots and stem_low[-1] in _AMBIGUOUS_CONSONANT_S_VOWELS:
                return True
            return False

        if first_s in ('-сың', '-сің', '-сыз', '-сіз') and stem_low and stem_low[-1] in ALL_VOWELS:
            stem_c = stem_low + 'с'
            if (batch_consonant_stems and stem_c in batch_consonant_stems) or stem_c in known_reserved:
                return True
            is_adj_or_agent = stem_low.endswith(('ды', 'ді', 'ты', 'ті', 'шы', 'ші', 'сы', 'сі', 'лы', 'лі'))
            if stem_low not in known_vowel_roots and not is_adj_or_agent and stem_low[-1] in _AMBIGUOUS_CONSONANT_S_VOWELS:
                return True

        if first_s in ('-ны', '-ні') and stem_low:
            stem_n = stem_low + 'н'
            if (batch_consonant_stems and stem_n in batch_consonant_stems) or stem_n in known_reserved:
                return True
            if stem_low not in known_vowel_roots and stem_low[-1] in ('е', 'о'):
                return True

        return False

    def _peel_longest_chain(
        self,
        token: str,
        batch_consonant_stems: Optional[Set[str]] = None,
    ) -> Tuple[str, List[str]]:
        """Peels the longest valid Kazakh suffix chain from token, returning (stem, suffixes)."""
        if not token or not isinstance(token, str):
            return "", []
        token_clean = re.sub(r'^[^\w\-]+|[^\w\-]+$', '', token)
        if not token_clean:
            return "", []

        m_mixed = _MIXED_SCRIPT_RE.match(token_clean)
        if m_mixed:
            root = m_mixed.group(1)
            sfx_raw = m_mixed.group(2).lower()
            for _chain, clean_suffixes, variants in _SORTED_SUFFIX_CHAINS:
                if sfx_raw in variants:
                    return root, clean_suffixes
            return root, [RUSSIAN_LAYOUT_SUFFIX_MAP.get(sfx_raw, sfx_raw)]

        if not _CYRILLIC_TOKEN_RE.match(token_clean):
            return token_clean, []

        t_lower = token_clean.lower()
        if (
            len(t_lower) <= self.min_stem_length
            or t_lower in KNOWN_VOWEL_FINAL_LOANS
            or t_lower in STANDALONE_UNINFLECTED_TOKENS
        ):
            return token_clean, []

        for chain, clean_suffixes, affix_variants in _SORTED_SUFFIX_CHAINS:
            for cand_affix in affix_variants:
                if not t_lower.endswith(cand_affix):
                    continue
                stem = token_clean[:-len(cand_affix)]
                if len(stem) < self.min_stem_length:
                    continue
                stem_low = stem.lower()
                if not any(c in ALL_VOWELS for c in stem_low):
                    continue
                if not self._passes_chain_phonotactics(stem_low, chain, cand_affix=cand_affix):
                    continue
                if self._is_disallowed_sy_si_cut(stem_low, chain, batch_consonant_stems):
                    continue
                return stem, list(clean_suffixes)

        return token_clean, []

    def collect_consonant_stems(self, tokens: Iterable[str]) -> Set[str]:
        """Collects 'с'-final stems observed bare or with unambiguous consonant suffixes."""
        stems: Set[str] = set()
        for raw_tok in tokens:
            if not raw_tok or not isinstance(raw_tok, str):
                continue
            tok_clean = re.sub(r'^[^\w\-]+|[^\w\-]+$', '', raw_tok).lower()
            if not tok_clean or not _CYRILLIC_TOKEN_RE.match(tok_clean):
                continue
            if len(tok_clean) >= self.min_stem_length and tok_clean.endswith('с'):
                stems.add(tok_clean)
            for chain, _clean, variants in _SORTED_SUFFIX_CHAINS:
                if chain[0] not in _UNAMBIGUOUS_C_STEM_FIRST_SFX:
                    continue
                for cand_affix in variants:
                    if not tok_clean.endswith(cand_affix):
                        continue
                    stem_low = tok_clean[:-len(cand_affix)]
                    if (
                        len(stem_low) >= self.min_stem_length
                        and stem_low.endswith('с')
                        and any(c in ALL_VOWELS for c in stem_low)
                        and self._passes_chain_phonotactics(stem_low, chain)
                    ):
                        stems.add(stem_low)
                        break
        return stems

    def induce_stem(
        self,
        token: str,
        batch_consonant_stems: Optional[Set[str]] = None,
    ) -> Optional[InductionResult]:
        if not token or not isinstance(token, str):
            return None
        token_clean = re.sub(r'^[^\w\-]+|[^\w\-]+$', '', token)
        if not token_clean:
            return None

        m_mixed = _MIXED_SCRIPT_RE.match(token_clean)
        if m_mixed:
            root, sfx_chain = self._peel_longest_chain(token_clean, batch_consonant_stems=batch_consonant_stems)
            return InductionResult(
                stem=root,
                suffixes=sfx_chain,
                harmony="hard",
                coda="voiced",
                confidence=0.99,
            )

        if not _CYRILLIC_TOKEN_RE.match(token_clean):
            return None

        stem, suffixes = self._peel_longest_chain(token_clean, batch_consonant_stems=batch_consonant_stems)
        if not suffixes:
            return None

        return InductionResult(
            stem=stem,
            suffixes=suffixes,
            harmony=self._determine_harmony(stem),
            coda=self._determine_coda(stem),
            confidence=0.98 if len(stem) >= 4 else 0.85,
        )

    def induce_from_tokens(
        self,
        tokens: Iterable[str],
        min_paradigm_size: int = 2,
    ) -> List[InductionResult]:
        """Induces guarded novel roots with paradigm diversity across a batch of tokens."""
        token_list = list(tokens)
        batch_consonant_stems = self.collect_consonant_stems(token_list)
        paradigm_map = defaultdict(lambda: {"chains": set(), "results": []})

        for token in token_list:
            res = self.induce_stem(token, batch_consonant_stems=batch_consonant_stems)
            if not res:
                continue
            stem_low = res.stem.lower()
            if (
                self.guard.is_reserved_native(stem_low)
                or self.guard.is_inflected_native_variant(stem_low, peeled_suffixes=res.suffixes)
            ):
                continue
            paradigm_map[res.stem]["chains"].add(tuple(res.suffixes))
            paradigm_map[res.stem]["results"].append(res)

        verified = []
        for stem, data in paradigm_map.items():
            if len(data["chains"]) >= min_paradigm_size:
                best_res = data["results"][0]
                verified.append(InductionResult(
                    stem=stem,
                    suffixes=best_res.suffixes,
                    harmony=best_res.harmony,
                    coda=best_res.coda,
                    confidence=0.99,
                ))
        return verified

    def induce_from_corpus(self, texts: List[str], min_paradigm_size: int = 2) -> List[InductionResult]:
        """Induces roots with confirmed paradigm diversity across corpus sentences."""
        tokens: List[str] = []
        for text in texts:
            tokens.extend(_TOKEN_EXTRACT_RE.findall(text))
        return self.induce_from_tokens(tokens, min_paradigm_size=min_paradigm_size)
