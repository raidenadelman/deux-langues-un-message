"""Every sample range, threshold, seed and word list in one place.

The word lists were fixed before the test on the 44th Parliament.
Any later change must be labelled "post hoc".
"""

# --- Samples -------------------------------------------------------------------
DEV_PARLIAMENTS = (42, 43)       # used to build the measures and models
HOLDOUT_PARLIAMENTS = (44,)      # opened once, 2026-12-26; any new analysis is post hoc
LIVE_PARLIAMENTS = (45,)         # not analysed; kept for a future test

# --- Who and what is analysed ------------------------------------------------------
BILINGUAL_MIN_WORDS = 1000       # words in EACH language within a Parliament
MIN_WORDS = 20                   # shorter paragraphs are mostly courtesies ("Je remercie mon collègue")

# --- Validation samples (src/validation.py) ------------------------------------------
VALIDATION_SEED = 20261226
N_TUNE_PER_LANGUAGE = 50         # used to improve the word lists
N_TEST_PER_LANGUAGE = 120        # scored once, after the lists are final
N_HUMAN_PER_LANGUAGE = 25        # blind human labels, taken from the test sample
HUMAN_MAX_WORDS = 60

# --- Exploratory work after the holdout (src/explore.py) --------------------------------
EXAMPLE_SEED = 20261229          # set before any example was drawn
EXAMPLE_MIN_WORDS, EXAMPLE_MAX_WORDS = 20, 60   # short enough to print in the write-up

# --- Word lists --------------------------------------------------------------------
# Regular expressions. "EN" runs on the English file's text, "FR" on the French file's.
# DROP patterns are blanked out first, so they can't count as a match.
# Used by src/measures.py; validated in data/validation/.

_PROV_EN = (r"Quebec|Ontario|Alberta|Saskatchewan|Manitoba|British Columbia|New Brunswick|Nova Scotia|"
            r"Prince Edward Island|Newfoundland(?: and Labrador)?")
_PROV_FR = (r"du Québec|de l['’]Ontario|de l['’]Alberta|de la Saskatchewan|du Manitoba|de la Colombie-Britannique|"
            r"du Nouveau-Brunswick|de la Nouvelle-Écosse|de l['’]Île-du-Prince-Édouard|de Terre-Neuve")
_PEOPLE_EN = (r"famil(?:y|ies)|people|taxpayers?|public|workers?|citizens?|consumers?|women|men|youth|seniors?|"
              r"children|households?|voters?|farmers?|students?")
_PEOPLE_FR = (r"familles?|peuple|contribuables?|travailleurs?|travailleuses|citoyens?|citoyennes|consommateurs?|"
              r"femmes|hommes|jeunes|aînés|enfants|ménages|électeurs|agriculteurs|étudiants|population|public")

# Case-sensitive measures (proper nouns).
QUEBEC = {
    "EN": r"\bQuebec(?:k?ers?)?\b|\bQuébécois(?:e|es)?\b",
    # In French, "le/du/au Québec" is the province; "à Québec" or "de Québec" is usually the city.
    "FR": r"\b(?:[Ll]e|[Dd]u|[Aa]u) Québec\b|\b[Qq]uébécois(?:e|es)?\b",
}
QUEBEC_DROP = {
    "EN": r"Bloc Québécois|Quebec City|Quebec-Windsor|between Quebec and",
    "FR": r"Bloc [Qq]uébécois",
}
CANADIANS = {
    "EN": rf"\bCanadians\b|\b(?:every|each|any|average|ordinary|no|fellow) Canadian\b|\bCanadian (?:{_PEOPLE_EN})\b",
    # A capital marks the noun (the people); the adjective is lower case.
    "FR": rf"\bCanadien(?:s|ne|nes)?\b|\b(?:{_PEOPLE_FR}) canadien(?:s|ne|nes)?\b",
}
CANADIANS_DROP = {"EN": r"(?!)", "FR": r"Canadien National|Canadien Pacifique|Canadiens de Montréal"}

# Case-insensitive measures.
PROVINCES = {
    "EN": (rf"\bprovinces\b|\bprovincial(?:ly)?\b|\binterprovincial\b|\bpremiers?\b|\bprovince (?:has|had|must|should|can|will|is|and)\b"
           rf"|\b(?:federal|provincial|exclusive|shared|areas? of) jurisdictions?\b|\bgovernments? of (?:{_PROV_EN})\b"
           rf"|\b(?:{_PROV_EN})(?:'s|’s)? government\b|\bdivision of powers\b"),
    "FR": (rf"\bprovinces\b|\bprovincia(?:l|le|les|ux)\b|\binterprovincia\w+|\b(?:champs?|domaines?|sphères?|partage) de(?:s)? compétences?\b"
           rf"|\bcompétences? (?:exclusive|fédérale|provinciale|partagée|{_PROV_FR}|des provinces)|\bla province (?:a|doit|devrait|peut|est|et)\b"
           rf"|\bgouvernements? (?:{_PROV_FR})\b|\bpremi(?:er|ère)s? ministres? (?:{_PROV_FR}|des provinces)\b"),
}
DOLLARS = {
    "EN": r"\$\s?\d|\bdollars\b|\b\d+ cents\b",
    "FR": r"\d\s?\$|\bdollars\b|\b\d+ cents\b",
}
DOLLARS_DROP = {"EN": r"taxpayers?['’]? dollars|tax dollars", "FR": r"(?!)"}
SPENDING = {
    "EN": (r"\binvest(?:s|ed|ing|ments?)?\b|\bfund(?:s|ed|ing)?\b|\bspen(?:d|ds|ding|t)\b|\bsubsid(?:y|ies|ize|izes|ized|izing)\b"
           r"|\bfinancial (?:support|assistance|aid|help)\b|\bchild benefit\b|\bincome supplement\b|\btransfers?\b|\bgrants?\b"
           r"|\b(?:support|aid|assistance|relief|treatment|infrastructure|caregiver|parental|sickness) (?:programs?|benefits?)\b"
           r"|\$\s?[\d.,]+[- ](?:million|billion)|\b(?:increased|additional|more|new) resources\b"),
    "FR": (r"\binvesti(?:r|t|s|e|es|ssons|ssement|ssements|ssent|ra|rons)?\b|\bfinanc(?:er|é|ée|és|ées|e|ent|ons|ement|ements)\b"
           r"|\bdépens(?:er|é|ée|és|ées|e|es|ent|ons)\b|\bsubvention\w*|\bfonds\b|\b(?:soutien|appui) financier\b|\baide financière\b"
           r"|\ballocation canadienne\b|\bsupplément de revenu\b|\btransferts?\b"
           r"|\bprogrammes? (?:d['’](?:aide|infrastructures?)|de (?:soutien|traitement|secours))\b|\bprestations?\b"
           r"|\b[\d.,]+ (?:millions?|milliards?) (?:de dollars|\$)|\b(?:davantage|plus) de ressources\b|\bressources (?:supplémentaires|additionnelles)\b"),
}
SPENDING_DROP = {
    "EN": r"private(?: sector)? invest\w+|foreign invest\w+|investment (?:bank|funds?|agreement)|pension funds?|fundrais\w+|spen(?:d|t|ding) (?:\w+ ){0,3}(?:time|years?|days?|hours?|weeks?|months?)",
    "FR": r"investissements? (?:privés?|étrangers?)|fonds de (?:pension|placement|investissement)|collecte de fonds|au fond\b",
}
# Counts, amounts and percentages, after removing dates, years, time spans and references.
_NUM_EN = r"two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|sixty|hundred"
_NUM_FR = r"deux|trois|quatre|cinq|six|sept|huit|neuf|dix|onze|douze|quinze|vingt|trente|quarante|cinquante|soixante|cent"
_MONTH_EN = r"January|February|March|April|May|June|July|August|September|October|November|December"
_MONTH_FR = r"janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre"
NUMBER = {
    "EN": rf"\d|\bper ?cent\b|\b(?:{_NUM_EN})\b|\bhalf of\b|\bin half\b|\ba (?:million|billion|dozen)\b",
    "FR": rf"\d|\bpour cent\b|\b(?:{_NUM_FR})\b|\bla moitié\b|\bun (?:million|milliard)\b|\bune (?:dizaine|douzaine|centaine)\b",
}
NUMBER_DROP = {
    "EN": (rf"(?:{_MONTH_EN}) \d+|\b(?:1[6-9]|20)\d\d(?:-\d+)?s?\b|\b[A-Z]{{1,2}}-\d+\w*|\bCOVID-19|\bG-?(?:7|8|20)\b"
           rf"|\b(?:sections?|articles?|paragraphs?|clauses?|chapter|Standing Orders?|subsections?|parts?|No\.|motions?) \d[\d.()]*(?:\w\))?"
           rf"|\b(?:\d+|{_NUM_EN})(?:-| )(?:and a half )?(?:more )?(?:years?|decades?)(?:-old)?\b|\b\d+(?:st|nd|rd|th)\b"
           rf"|\b(?:two|both) official languages\b|\b\d+ (?:years of age|o['’]clock|[ap]\.m\.)|\b9/11\b|\bfifty-fifty\b"),
    "FR": (rf"\b(?:1er|\d+) (?:{_MONTH_FR})|\b(?:1[6-9]|20)\d\d(?:-\d+)?\b|\b[A-Z]{{1,2}}[-‑]\d+\w*|\bCOVID-19|\bG-?(?:7|8|20)\b"
           rf"|\b(?:articles?|paragraphes?|chapitre|alinéas?|parties?|no|motions?|règlement) \d[\d.()]*(?:\w\))?"
           rf"|\b(?:\d+|{_NUM_FR}) (?:prochaines? |dernières? |derniers? )?(?:ans|années|décennies)\b(?: et demi)?|\b\d+(?:e|er|re|ème)\b"
           rf"|\bdeux langues officielles\b|\b\d+ heures\b(?! par)|\bcent pour cent\b|\bdeux côtés\b"),
}

# Tone. Word beginnings; "*" allows any ending. Built as matching pairs across languages.
NEGATIVE = {
    "EN": """fail* refus* wrong* bad badly worse* worst terribl* horribl* awful sham* disgrac* embarrass* scandal* corrupt*
        lie lies lied lying mislead* misled dishonest* hypocri* incompeten* mismanag* wast* cuts slash* crisis crises threat*
        attack* danger* harm* hurt* damag* destr* devastat* disast* catastroph* unfair* unjust* injustice* unacceptabl* unfortunat*
        sad sadly sadness tragic* tragedy suffer* violat* violen* abus* neglect* ignor* abandon* betray* worr* concerned
        problem* lack lacks lacking weak* poor* struggl* delay* den(?:y|ied|ies|ying) reject* block* secre(?:t|cy|tly) hid(?:e|es|ing|den) excus*
        blam* accus* condemn* shock* outrag* disturb* disappoint* frustrat* ang(?:er|ry) fear* afraid never nothing unable
        los(?:e|es|ing|t|s|ses) debt* deficit* unemploy* poverty inequal* racis* harass* kill* punish* burden* undermin* flaw*
        gimmick* rhetoric ridiculous* absurd* nonsense false* bogus cynic* arrogan* irresponsib* reckless* illegal*
        complain* critici* difficult* instead broke broken shortage* serious slap toxic appall* deplor* alarm* unsafe
        incapable insult* chaos mess obsess* dismant* pretend* skyrocket*""",
    "FR": """échec* échou* refus* erreur* mauvais* mal pire* terribl* horribl* affreu* hont* scandal* corrompu* corruption
        ment(?:i|ir|ent|eur|euse) mensong* tromp* malhonnêt* hypocri* incompéten* gaspill* coupes compressions crise* menac*
        attaqu* danger* nui(?:re|t|sent|sible|sibles) dommag* détrui* destruct* dévast* désastr* catastroph* injust* inéquit* inacceptabl*
        malheureusement trist* trag* souffr* viol(?:er|é|ent|ents|ente|entes|ence|ences|ation|ations) abus* néglig* ignor* abandon* trahi* inqui*
        préoccup* problèm* problémat* manqu* faibl* difficil* difficult* retard* ni(?:er|é|ent) rejet* bloqu* secret secrets cach* excus*
        blâm* accus* condamn* choqu* indign* déplor* déçu* déce(?:vant|vante|ption|ptions) frustr* colère peur* crain(?:dre|t|te|tes|s|ns) jamais rien incapabl*
        perd(?:re|u|us|ue|ues|ent|ons|ant)? perte* dette* déficit* chômage pauvreté inégal* racis* harcèl* tu(?:er|é|és|ée|ées) puni* fardeau*
        min(?:er|ent) lacun* improvis* ridicul* absurd* fau(?:x|sse|sses|ssement) cynis* arrogan* irresponsab* illég*
        plaint* pénurie* gifle* grave* gravement pourtant toxique* alarm* insult* chaos pagaille prétend* démant* explos*
        s'attaquer malsain* délaiss* négati(?:f|ve|fs|ves)""",
}
# Negations and "why": in the tuning sample MPs criticised mainly by saying what someone has NOT done.
NEGATION = {
    "EN": "not cannot no nor neither without why none nobody contrary unlike",
    "FR": "pas aucun aucune sans ni pourquoi contraire contrairement non",
}
NEGATIVE_MIN_PER_100 = 3.0       # negative words + negations per 100 words, for the yes/no version of tone

# Parties and leaders, for "who is being criticised". Case-sensitive.
PARTY_WORDS = {
    "Liberal": {"EN": r"\bLiberals?\b|\bTrudeau\b", "FR": r"\b[Ll]ibér(?:al|ale|aux|ales)\b|\bTrudeau\b"},
    "Conservative": {"EN": r"\bConservatives?\b|\bTor(?:y|ies)\b|\bHarper\b|\bScheer\b|\bO['’]Toole\b|\bPoilievre\b",
                     "FR": r"\b[Cc]onservat(?:eur|eurs|rice|rices)\b|\bHarper\b|\bScheer\b|\bO['’]Toole\b|\bPoilievre\b"},
    "NDP": {"EN": r"\bNDP\b|\bNew Democrat(?:s|ic)?\b|\bSingh\b|\bMulcair\b",
            "FR": r"\bNPD\b|\b[Nn]éo-démocrates?\b|\bNouveau Parti démocratique\b|\bSingh\b|\bMulcair\b"},
    "Bloc Québécois": {"EN": r"\bBloc\b", "FR": r"\bBloc\b|\b[Bb]loquistes?\b"},
    "Green": {"EN": r"\bGreen Party\b", "FR": r"\bParti vert\b"},
}
# The government of the day. Opposition MPs' target; for government MPs it is their own side.
GOVERNMENT_PARTY = "Liberal"     # true for all of the 42nd to 45th Parliaments
GOVERNMENT_WORDS = {
    "EN": r"\b(?:the|this|current|federal|their|his) (?:\w+ )?government\b|\b[Pp]rime [Mm]inister\b|\b[Mm]inisters?\b|\bmembers? opposite\b|\bother side\b",
    "FR": r"\b(?:le|ce|du|au|son|leur) (?:\w+ )?gouvernement\b|\bpremier ministre\b|\bministres?\b|\bautre côté\b|\bd['’]en face\b",
}
OPPOSITION_WORDS = {
    "EN": r"\b(?:previous|former|last|Harper) (?:\w+ )?government\b|\b[Oo]pposition\b|\bmembers? opposite\b|\bother side\b",
    "FR": r"\b(?:ancien|précédent) gouvernement\b|\bgouvernement (?:précédent|antérieur|Harper)\b|\b[Oo]pposition\b|\bautre côté\b|\bd['’]en face\b",
}
