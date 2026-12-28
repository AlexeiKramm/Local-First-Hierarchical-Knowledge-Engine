"""Common English and Finnish words that say nothing about a diary entry. Used by the word search only.

The list was written before the first run on the real diary and was not tuned on any result.
"""

from __future__ import annotations

import unicodedata

_ENGLISH = """
a about above after again against all am an and any are as at be because been before being below between both but by can
could did do does doing down during each few for from further had has have having he her here hers herself him himself his
how i if in into is it its itself just me more most my myself no nor not now of off on once only or other our ours ourselves
out over own same she should so some such than that the their theirs them themselves then there these they this those
through to too under until up very was we were what when where which while who whom why will with would you your yours
yourself yourselves also ever
i'm i've i'd i'll it's that's what's who's where's when's how's there's he's she's we're we've they're you're you've don't
didn't doesn't isn't wasn't aren't weren't can't couldn't won't wouldn't shouldn't haven't hasn't hadn't let's
"""

_FINNISH = """
ja tai vai eli että jotta koska kun kuin jos vaikka kuten niin mutta sekä joka jotka jota jonka joita joissa jossa josta
johon mitä mikä mitkä missä mistä mihin milloin miten miksi kuka kenen ketä kuinka millainen millaista mille millä
minä minun minua minut minulla minulle minulta minussa minusta sinä sinun sinua sinut sinulla sinulle
hän hänen häntä hänet hänellä hänelle me meidän meitä meillä meille te teidän teitä teillä he heidän heitä heillä heille
tämä tämän tätä tässä tästä tähän tällä nämä näiden näitä se sen sitä siinä siitä siihen sillä sille ne niiden niitä
niissä niistä tuo tuon tuota nuo
olla on olen olet olemme olette ovat oli olin olit olimme olivat ollut olleet ole olisi olisin
en et ei emme ette eivät enkä eikä myös vain nyt sitten jo kanssa noin koskaan onko oliko olinko olenko
"""


def _fold(word: str) -> str:
    """Drop accents and case the way the search index does, so "minä" and "mina" are the same word.

    Args:
        word: Raw word token.

    Returns:
        Lowercased word with diacritics removed and curly apostrophes normalized.
    """
    plain = unicodedata.normalize("NFKD", word.replace("\u2019", "'"))
    return "".join(char for char in plain if unicodedata.category(char) != "Mn").casefold()


FILLER_WORDS = frozenset(_fold(word) for word in f"{_ENGLISH} {_FINNISH}".split())


def is_filler(word: str) -> bool:
    """Tell whether a word, with any punctuation around it, is a common one.

    Args:
        word: Whitespace-delimited token from a search query.

    Returns:
        True if the token has no alphanumeric characters or its core is a filler word.
    """
    folded = _fold(word)
    letters = [position for position, char in enumerate(folded) if char.isalnum()]
    return not letters or folded[letters[0] : letters[-1] + 1] in FILLER_WORDS
