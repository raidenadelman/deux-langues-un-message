# Deux langues, un message?
**Do bilingual Canadian MPs say different things in French and in English?**

*30 December 2026*

## The short answer
Yes, in some ways. When the same MP speaks French instead of English in the House of Commons, under the same subject heading, they mention **Quebec more**, mention **Canadians as a people less**, and **criticise their rivals less**.
Whether they talk more about provinces in general is unclear.

![Differences between French and English for the four predictions](outputs/results_44th.png)

I fixed four predictions in advance and tested them once, on a Parliament whose results I had not looked at. **Two were supported, one was inconclusive and one was wrong.**

These are associations. MPs choose when to speak French, so this doesn't show that the language itself changes the message.

## Why ask?
Piroth (2012) argues that MPs serve two separate media markets and often repeat a message in both languages. That study measured how much French is used in Question Period and noted that the *content* of questions had not been coded.
Gallant and Libben (2021) compared the tone of French and English turns, using language as a control and scoring French speech in English translation.
A limited literature search found no study comparing what the same Canadian MP says in each language.

## Data
The House publishes each sitting's official record, Hansard, in English and in French, and marks the language spoken. Every paragraph therefore exists in the speaker's own words and in professional translation.

The dataset covers 1,171 sittings, from December 2015 to November 2026. The deciding test uses the **44th Parliament**: 133,917 paragraphs, 32,594 of them spoken in French, by 109 MPs.
An MP counts as bilingual if they said at least 1,000 words in each language in that Parliament. Paragraphs under 20 words are left out, because many are only courtesies.

The next two charts are background, not results. They cover all MPs from December 2015 to November 2026, not only the 109 in the test.

![French share of each party's words by year, 2015 to 2026](outputs/french_share_by_party_year.png)

Bloc Québécois MPs speak almost only French, so none of them meet the 1,000-word rule in both languages.

![French share of MPs' words by type of business](outputs/french_share_by_order_of_business.png)

French is most common in oral questions: 34% of words, against 25% overall. The model below allows for this by accounting for the type of business.

## Method
- **Each MP is compared with themselves.** The model also compares paragraphs under the same subject heading, and allows for the type of business and the previous speaker's language.
- **Word lists** decide whether a paragraph mentions Quebec, Canadians or provinces, or attacks a rival. Everyone is measured on the English text, so one list judges both languages.
- **Two checks:** the same model on the French text, and a comparison *within single speeches* that use both languages.
- **A blind human check.** I labelled 50 paragraphs for attacks, half French and half English, without seeing the AI's labels. **My labels matched on all 50** (95% interval: 93% to 100%; [scores](outputs/human_check.txt)).
- **The rules came first.** The predictions, word lists, model and decision rules were fixed before any French–English model was run. The predictions were made after seeing yes/no counts in the 240 labelled paragraphs, which come from the earlier Parliaments. The 42nd and 43rd Parliaments were used for development; the 44th was opened once.

## Results
Each number is the change, in percentage points, when the same MP speaks French. So +8.6 means about 9 more paragraphs in every 100. Brackets are 95% intervals.

| In French, MPs… | I predicted | Same MP, same subject | Within one speech | Verdict |
|:--|:--|--:|--:|:--|
| mention Quebec | more | **+8.6** (7.0 to 10.2) | +3.6 (2.1 to 5.1) | Supported |
| mention Canadians | less | **−6.2** (−8.3 to −4.0) | −4.1 (−5.9 to −2.3) | Supported |
| mention provinces | more | **+1.0** (0.4 to 1.7) | −0.8 (−1.6 to 0.1) | Unclear |
| attack a rival | the same | **−6.1** (−7.8 to −4.4) | −3.1 (−4.3 to −1.9) | Wrong: less |

Measuring everyone on the French text instead gives similar results: +8.3, −8.0, +1.0 and −7.5. The four predictions are called H1 to H4 below, in this order.

Before any controls, Quebec appears in 0.8% of English paragraphs and 13.3% of French ones; Canadians in 21.0% and 17.9%; provinces in 4.5% and 6.4%; attacks in 28.6% and 21.5%.

**H1, Quebec.** This is the largest difference. It is less than half the size within a single speech, which suggests that much of it comes from *when* MPs choose French.

**H2, Canadians.** The difference appears in all three versions. It fits the idea that MPs address a different public in each language, but I didn't test the reason.

**H3, provinces.** The main result has the predicted sign and is statistically significant (adjusted p = 0.004). But within single speeches the sign flips, and the rules required it to agree. So the result is unclear.

**H4, attacks.** I predicted that party discipline would produce equal attacks in both languages. It didn't: MPs attacked rivals less in French, in all three versions. Why is an open question.

**Compared with development.** The earlier Parliaments pointed the same way on H1, H2 and H4, with smaller differences: +3.3, −3.1 and −3.8. H3 was close to zero there (−0.03). I haven't investigated why the differences are larger in the 44th.

## Is it just MPs from Quebec?
**No.** This comparison is **exploratory**. The pre-registration listed it as a question to explore, with no verdict, but it was written and run after the main results were known.

The same model was run separately for the two groups. Numbers read the same way as above.

| In French, MPs… | 33 MPs with Quebec ridings | 76 other MPs |
|:--|--:|--:|
| mention Quebec | **+6.5** (4.4 to 8.6) | **+8.7** (6.6 to 10.9) |
| mention Canadians | **−4.0** (−6.6 to −1.4) | **−6.3** (−9.0 to −3.7) |
| mention provinces | **+0.4** (−0.6 to 1.3) | **+1.2** (0.4 to 2.1) |
| attack a rival | **−3.8** (−7.5 to −0.1) | **−7.4** (−9.4 to −5.4) |

MPs from outside Quebec also mention Quebec more, Canadians less and attack less in French. So Quebec MPs alone don't explain the pattern.
The differences look somewhat larger for MPs from elsewhere, but the interval for every gap between the groups includes zero, so this doesn't show that the groups differ.
For Quebec MPs, the results for Canadians and attacks are also uncertain within single speeches: both intervals include zero there.
([Full output](outputs/explore_output.txt))

## What it sounds like
Each example is two neighbouring paragraphs from one speech, one in each language. They were drawn at random **from pairs that show the pattern**, so they illustrate the results and are not evidence for them.

Most neighbouring pairs show no difference. Of 2,049 short pairs, Quebec appears only in the French paragraph in 53 and only in the English one in 27. Canadians appear only in the English paragraph in 297 and only in the French one in 188. An attack is flagged only in the English paragraph in 96 and only in the French one in 56.

**Quebec, only in French.** Steven Guilbeault (Liberal, Quebec), 8 June 2023, "Business of Supply" ([Hansard](https://www.ourcommons.ca/DocumentViewer/en/44-1/house/sitting-209/hansard#Int-12273862)).
> *French:* La semaine dernière, nous avons vu le député de Red Deer—Mountain View se lever à la Chambre et dire à la population que les changements climatiques sont normaux. Agir comme si c'était normal, c'est à la fois irresponsable et irrespectueux envers la population du Québec ou la population canadienne qui lutte pour sa vie dans les incendies qui font rage.
>
> *English:* It has been 271 days since the leader of the Conservative Party was named leader and still no plan to fight pollution, no plan to support the economy of the 21st century and no plan to support Canadians.

**Canadians, only in English.** Gary Anandasangaree (Liberal, Ontario), 20 May 2022, "Justice" ([Hansard](https://www.ourcommons.ca/DocumentViewer/en/44-1/house/sitting-76/hansard#Int-11706328)).
> *French:* Madame la Présidente, je veux être très clair: ceux qui commettront des infractions graves continueront de recevoir des peines sévères.
>
> *English:* Our bill is about getting rid of the failed policies of the Conservative government, which have filled our prisons with low-risk first-time offenders who needed help, not to be put in jail. These failed policies did not deter crime and did not keep us safe. They target vulnerable and racialized Canadians.

**Attack, only in English.** Pierre Poilievre (Conservative, Ontario), 13 June 2024, "Business of Supply" ([Hansard](https://www.ourcommons.ca/DocumentViewer/en/44-1/house/sitting-331/hansard#Int-12822174)).
> *French:* C'est ça le gros bon sens, et nous sommes le seul parti qui est de cet avis. Nous ne voulons pas d'éléphant blanc. Nous voulons réparer le budget et couper dans les taxes et les impôts. C'est ça, le gros bon sens.
>
> *English:* Here we are today with the government again raising taxes and, again, making claims that are demonstrably false when we look at the government's own documents.

The first example also shows a limit of measuring translated text. The MP said "la population", and the official English version says "Canadians".

Every figure comes from code in this repository. See the [full results](outputs/models_holdout.txt). I also tried measures of spending and negative tone, but they were too inaccurate to test ([scores](outputs/validation_scores.csv)).

## What could be wrong
1. **Choice of language.** MPs may switch to French *because* they are turning to Quebec, or to answer a particular person. The controls reduce this problem but can't remove it.
2. **The word lists were identified by AI.** For each measure, the AI (Claude) labelled 100 paragraphs yes or no, then identified the words and phrases that signal a yes and adjusted them on those paragraphs. For attacks, that means a rival's name plus a negative word or a "not". The lists were then frozen and scored on 240 other paragraphs.
   The same AI labelled those 240 too, so the scores are not a fully independent test. This matters most where a label takes judgment.
   - **Attacks** take the most, so that is what I checked. I used short paragraphs (20 to 60 words) and was the only human labeller. I knew the broad finding on attacks, but not the AI's answers. The definition was clarified before I answered: implied criticism counts. Some of the invented examples used to illustrate it resembled paragraphs in the sample.
   - **Provinces** also covers jurisdiction and premiers, which can be phrased in many ways. I haven't checked those labels.
   - **Quebec and Canadians** are close to simple word searches, so they leave little to judge.
3. **Thin evidence on some measures.** The scoring sample had only 6 Quebec paragraphs, all spoken in French, so the Quebec list is untested on English speech that mentions Quebec. On the English text, the provinces list found 7 of 11 cases spoken in French and 4 of 4 in English, which works against H3.
4. **Attack is the least accurate measure.** On the English text, 80% of the paragraphs it flags are right, and it finds 75% of real cases. It found a similar share in speech given in French (77%) and in English (72%), so there is no sign that it simply misses French attacks. Against my 50 labels, 9 of the 10 paragraphs it flagged were right, and it found 9 of the 14 real attacks (5 of 7 in French, 4 of 7 in English). Both samples are small.
5. **Accuracy was measured on the 42nd and 43rd Parliaments**, not the 44th.
6. **I have not checked the language flag against video.** Automated checks found no large-scale problem ([details](outputs/language_checks.txt)).
7. **Hansard is edited**, not strictly word for word, and bilingual MPs aren't a random sample. Of the 109, 75 are Liberals and none sit with the Bloc Québécois, whose MPs speak almost only French.

## What could come next
A larger human check of the attack and provinces labels, a video check of the language flag, and a separately pre-registered test on the current Parliament, whose results I have not looked at. Any change to the measures or models for the 44th would now be labelled "post hoc".

## Sources
- Gallant, J., & Libben, G. (2021). Power and Positivity: Psycholinguistic Perspectives on Word Valence in Canadian Parliament. *Frontiers in Communication*, 6, 770497. https://doi.org/10.3389/fcomm.2021.770497
- Piroth, S. (2012). A Bilingual Legislature? Question Period in Canada's House of Commons. *The Journal of Legislative Studies*, 18(2), 161–183. https://doi.org/10.1080/13572334.2012.673063
- House of Commons of Canada, Debates (Hansard), 42nd to 45th Parliaments. https://www.ourcommons.ca
